"""SpoolWorkflow: platoon trains on MSL's spool (docs: the platoon port design study; C1).

MSL's rollout side (dispatcher, lab scheduler, sandboxes, forwarder) keeps writing the spool; training runs on the
miles-tinker BACKEND (Tinker API server + Megatron trainer + weight push to the lent engines), driven by platoon, the
FRONTEND (trainer client). This workflow is the frontend's way in: each draw (`arun_episode`) claims the next
ready SEGMENT of the lab's credit layer (src/lab_credit: same eligibility, order, advantages, staleness and freezing as
the MILES adapter, src/trainer/spool_rollout.py) and returns it as ONE Tinker datum, built by platoon's own
`trajectory_to_data` (the same prefix-merge rule as MSL's segments, so one segment = one datum). Group = one segment,
so `batch_size: 128` gives MSL's batches of 128 segments; the group's advantage is already final (no platoon credit,
`group_admission: all`).

Datum (platoon.utils.tinker_data_processing.make_datum_from_accumulator), for a segment of calls c_1..c_n with
sequence S = c_n.prompt + c_n.response:
    model_input   = S[:-1]
    target_tokens = S[1:]
    logprobs      = the sampler's logprob on each call's response tokens, 0 elsewhere   (shifted by one)
    advantages    = A on the response tokens, 0 elsewhere                              (shifted by one)
    mask          = 1 on the response tokens (the model's own), 0 on prompts / tool output (shifted by one)
    checkpoint_version = [min weight_version of the segment + VERSION_OFFSET]
The MILES Sample of the same segment (spool_rollout._to_sample) has tokens = S, prompt = c_1.prompt and loss_mask /
rollout_log_probs over S[len(c_1.prompt):]; the datum is that sequence shifted by one with the prompt's mask 0.

Version map: the spool's weight_version is MSL's "steps trained" (base 0; LATEST v = step_{v-1}). platoon/miles-tinker
count pushes: the launch push is policy version 1 and the weights after step k are version k+1. So a datum's
checkpoint_version = weight_version + 1, and platoon's staleness (policy version - datum version) is MSL's
(step - weight_version). A segment without any recorded version is stamped with the current policy version (MSL
never drops it as stale either).

Without platoon / tinker importable (e.g. on the login node), `segment_datum_dict` builds the same datum as plain
lists (a faithful re-implementation of trajectory_to_data for one segment), used for parity off-node.
"""
from __future__ import annotations

import asyncio
import os
from collections import deque

from src.lab_credit import LabConfig, LabCredit
from src.lab_credit.spool import load_consumed, min_version, save_consumed

VERSION_OFFSET = 1


def segment_version(seg: list[dict], cfg: LabConfig, current_version: int, offset: int = VERSION_OFFSET) -> int:
    """The datum's checkpoint_version: the oldest weights its calls sampled (critic warm-up counted as MSL does),
    mapped to platoon's version numbering."""
    v = min_version(seg)
    return current_version if v is None else cfg.eff_version(v) + offset


def segment_datum_dict(seg: list[dict], advantage: float, checkpoint_version: int) -> dict:
    """One segment as the datum platoon's trajectory_to_data builds, in plain lists (no tinker import)."""
    full: list[int] = []
    lps: list[float] = []
    advs: list[float] = []
    mask: list[float] = []
    for c in seg:
        ob = list(c["prompt_token_ids"])
        if full and ob[: len(full)] != full:
            raise ValueError(f"call {c['id']} does not extend its segment")
        delta = ob[len(full):]
        full += delta
        lps += [0.0] * len(delta)
        advs += [0.0] * len(delta)
        mask += [0.0] * len(delta)
        ac = list(c["response_token_ids"])
        full += ac
        lps += [float(x) for x in c["response_logprobs"]]
        advs += [advantage] * len(ac)
        mask += [1.0] * len(ac)
    return {"model_input": full[:-1],
            "loss_fn_inputs": {"target_tokens": full[1:], "logprobs": lps[1:], "advantages": advs[1:],
                               "mask": mask[1:], "checkpoint_version": [checkpoint_version]}}


def segment_datum(seg: list[dict], advantage: float, checkpoint_version: int, task_id: str = "", trajectory_id: str = ""):
    """The tinker.Datum platoon's trajectory_to_data builds for this segment (its calls as TinkerLLMInteractions, one
    trajectory step each). Exactly one datum: the calls extend each other."""
    import tinker
    from tinker_cookbook.completers import TokensWithLogprobs
    from platoon.gateway.core import TinkerLLMInteraction  # platoon's own module name (its rollout-side model proxy)
    from platoon.utils.tinker_data_processing import trajectory_to_data

    steps, interactions = [], {}
    for c in seg:
        steps.append({"misc": {"action_misc": {"completion_id": c["id"]}}})
        interactions[c["id"]] = TinkerLLMInteraction(
            obs=tinker.ModelInput.from_ints(list(c["prompt_token_ids"])),
            action=TokensWithLogprobs(tokens=list(c["response_token_ids"]),
                                      maybe_logprobs=[float(x) for x in c["response_logprobs"]]),
            version=None if c.get("weight_version") is None else c["weight_version"] + VERSION_OFFSET)
    res = trajectory_to_data({"steps": steps}, interactions, task_id, trajectory_id,
                             trajectory_advantage=advantage, checkpoint_version=checkpoint_version)
    if len(res.datums) != 1:
        raise ValueError(f"segment {seg[0]['id']} made {len(res.datums)} datums")
    return res.datums[0]


def datum_to_dict(datum) -> dict:
    """A tinker.Datum as plain lists (parity checks)."""
    li = {k: v.to_torch().tolist() for k, v in datum.loss_fn_inputs.items()}
    return {"model_input": list(datum.model_input.to_ints()), "loss_fn_inputs": li}


class SpoolQueue:
    """The ready segments of one trainer step, in the MILES adapter's batch order (oldest first), claimed one at a
    time. A claim marks the segment consumed (trainer_consumed.json) and freezes its experiment's advantage
    (accum_fixed.json), as the MILES adapter does when it forms a batch. The ready list is taken once per step (when
    the step changes or it runs out), so the claims of one step are the MILES adapter's batch of that step."""

    def __init__(self, lab: LabCredit, persist: bool = True):
        self.lab, self.persist = lab, persist
        self.consumed = load_consumed(lab.cfg.state_file) if persist else set()
        self.step: int | None = None
        self.ready: deque = deque()

    def refresh(self, step: int) -> int:
        self.step = step
        self.ready = deque(u for u in self.lab.eligible(self.consumed, step) if u[0][0]["id"] not in self.consumed)
        return len(self.ready)

    def claim(self, step: int):
        """(segment, advantage) or None if nothing is ready for this step."""
        if step != self.step or not self.ready:
            self.refresh(step)
        if not self.ready:
            return None
        seg, adv = self.ready.popleft()
        self.consumed.add(seg[0]["id"])
        self.lab.fix([(seg, adv)])
        if self.persist:
            save_consumed(self.lab.cfg.state_file, self.consumed)
        return seg, adv


class SpoolOutput(list):
    """A group's output: its datum (a plain list to the trainer), labelled by the MSL task."""
    label: str | None = None
    entry: str | None = None


class SpoolWorkflow:
    """platoon workflow over the spool (environments[].workflow: "src.platoon_spool.workflow:SpoolWorkflow").

    Each draw blocks until a segment is ready for the current policy version, then returns it as one datum. The trainer
    publishes each new version with publish_model_binding; MSL step = version - VERSION_OFFSET."""

    # platoon reads capabilities from class flags (platoon.train.workflow.protocol.capabilities_of): none of
    # GroupRolloutWorkflow's (no entry settings, verdicts, lease, workers, credit): its datums are final.
    takes_stale_filter = True
    stale_filter = "datum"

    def __init__(self, lab: LabCredit | None = None, poll_secs: float | None = None, persist: bool = True,
                 datum_form: str = "tinker", **_):
        self.lab = lab or LabCredit(LabConfig.from_env())
        self.queue = SpoolQueue(self.lab, persist=persist)
        self.poll_secs = float(os.environ.get("SPOOL_POLL_SECS", "30") if poll_secs is None else poll_secs)
        self.version = VERSION_OFFSET   # the launch push
        self.datum_form = datum_form

    @classmethod
    def from_setup(cls, setup) -> "SpoolWorkflow":
        return cls(**dict(getattr(setup, "options", {}) or {}))

    def publish_model_binding(self, sampling_client, version: int, *, policy: str | None = None) -> None:
        self.version = int(version)

    @property
    def step(self) -> int:
        return self.version - VERSION_OFFSET

    def build(self, seg: list[dict], adv: float):
        v = segment_version(seg, self.lab.cfg, self.version)
        trial = self.lab.seg_trial.get(seg[0]["id"], seg[0].get("trial", ""))
        if self.datum_form == "dict":
            return segment_datum_dict(seg, adv, v)
        return segment_datum(seg, adv, v, task_id=self.lab.competition(trial), trajectory_id=trial)

    def claim_datum(self):
        """(segment, advantage, datum) of the next ready segment, or None."""
        got = self.queue.claim(self.step)
        if got is None:
            return None
        seg, adv = got
        return seg, adv, self.build(seg, adv)

    async def arun_episode(self, data: dict):
        while True:
            got = self.claim_datum()
            if got is not None:
                seg, _, datum = got
                out = SpoolOutput([datum])
                out.label = self.lab.competition(self.lab.seg_trial.get(seg[0]["id"], seg[0].get("trial", "")))
                return out
            await asyncio.sleep(self.poll_secs)
