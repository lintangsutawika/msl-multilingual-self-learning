"""SpoolWorkflow: platoon trains on MSL's spool (docs: the platoon port design study; C1).

DEPRECATED (docs/port/README.md "Defaults and opt-outs"): the default path is the experience service
(src/experience/workflow.py ExperienceWorkflow); this stays for EXPERIENCE=0 on TRAINER_BACKEND=platoon (C4 arm A)
and replays, and is removed in a later PR.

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
    checkpoint_version = [the segment's oldest weights, as steps trained (LabConfig.eff_version)]
The MILES Sample of the same segment (spool_rollout._to_sample) has tokens = S, prompt = c_1.prompt and loss_mask /
rollout_log_probs over S[len(c_1.prompt):]; the datum is that sequence shifted by one with the prompt's mask 0.

Version map (checked on the C3 smoke). platoon's policy version counts optimizer steps: 0 at launch (its launch
checkpoint publishes version 0), k after k steps (platoon/train/checkpoints/resume.py, step/publish.py), i.e. MSL's
"steps trained" and the MILES adapter's rollout_id. The spool records the ENGINES' label: under the miles-tinker
backend (disk-delta, --weight-version-offset 0/auto on a fresh stream) the launch push is labelled 1 and the weights
after k steps k + 1, so the recorded version is steps trained + 1; SPOOL_VERSION_SHIFT=-1 (required here, set by
scripts/port/backend.pbs) maps it back (LabConfig.eff_version, which the lab credit's staleness filter uses too). A
datum's checkpoint_version = eff_version(min weight_version), and platoon's staleness (policy version - datum version)
is MSL's (step - steps trained when sampled). A segment without any recorded version is stamped with the current
policy version (MSL never drops it as stale either).

Loss normalization (SPOOL_LOSS_NORM):
    platoon     (default) platoon scales each microbatch's advantages by 1 / its action tokens: a token mean per
                microbatch. Not MSL's reduction.
    experiment  MSL's: miles divides each segment's token sum by its EXPERIMENT's action tokens over the batch
                (rollout_id = experiment, rollout_mask_sums) and the batch by the global batch size G, for the
                policy-gradient term and the KL term alike:
                    weights    = mask / (G * N_e)      (N_e: experiment e's action tokens in the TRAINED batch)
                    advantages = A * weights
                The batch is only known when platoon forms the step (draws run ahead across steps; the stale filter
                and failures drop datums), so the datum carries its experiment as the side channel
                NORM_GROUP_KEY (raw advantages) and platoon computes the weights over the datums the step trains
                (PLATOON_EXPERIMENT_NORM=1, docs/port/platoon-loss-weights.patch, which needs num_microbatches 1:
                the one microbatch is the step's batch; G = the datums it trains). experiment_weights is the same
                rule in plain Python (parity harness, tests).

Without platoon / tinker importable (e.g. on the login node), `segment_datum_dict` builds the same datum as plain
lists (a faithful re-implementation of trajectory_to_data for one segment), used for parity off-node.
"""
from __future__ import annotations

import asyncio
import os
from collections import deque

from src.lab_credit import LabConfig, LabCredit
from src.lab_credit.spool import load_consumed, min_version, save_consumed

VERSION_OFFSET = 0   # platoon policy version = MSL steps trained (the spool's labels are mapped by eff_version)
LOSS_NORMS = ("platoon", "experiment")


def action_tokens(seg: list[dict]) -> int:
    """The segment's trained tokens: the model's own response tokens (MILES Sample loss_mask sum)."""
    return sum(len(c["response_token_ids"]) for c in seg)


def experiment_norms(batch: list[list[dict]], episode_of, divisor: int) -> dict[str, float]:
    """segment first id -> 1 / (G * N_e): MILES' per-rollout token mean (rollout_mask_sums) over one batch, with
    ``divisor`` G the global batch size."""
    totals: dict[str, int] = {}
    for seg in batch:
        e = episode_of(seg)
        totals[e] = totals.get(e, 0) + action_tokens(seg)
    return {seg[0]["id"]: 1.0 / (divisor * max(totals[episode_of(seg)], 1)) for seg in batch}


NORM_GROUP_KEY = "norm_group"   # side channel: the datum's experiment, numbered per workflow (never sent)


def experiment_weights(masks: list, groups: list) -> list[float]:
    """Per datum 1 / (G * N_e): G = len(masks) (the trained batch), N_e = the mask total of the datum's group."""
    tot: dict = {}
    for m, g in zip(masks, groups, strict=True):
        tot[g] = tot.get(g, 0.0) + float(sum(m))
    return [1.0 / (len(masks) * max(tot[g], 1.0)) for g in groups]


def normalize_datum_dict(d: dict, scale: float) -> dict:
    """A dict-form datum with the per-experiment normalization: weights = mask * scale, advantages * scale."""
    li = d["loss_fn_inputs"]
    li["weights"] = [m * scale for m in li["mask"]]
    li["advantages"] = [a * scale for a in li["advantages"]]
    return d


def normalize_datum(datum, scale: float):
    """The same for a tinker.Datum."""
    import tinker

    li = datum.loss_fn_inputs
    mask = li["mask"].to_torch().float()
    li["weights"] = tinker.TensorData.from_torch(mask * scale)
    li["advantages"] = tinker.TensorData.from_torch(li["advantages"].to_torch().float() * scale)
    return datum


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


def segment_data(seg: list[dict], advantage: float, checkpoint_version: int, task_id: str = "", trajectory_id: str = "",
                 version_of=lambda v: v + VERSION_OFFSET):
    """platoon's trajectory_to_data over this segment (its calls as TinkerLLMInteractions, one trajectory step each):
    its TrajectoryDataResult (datums, own_versions, datum_calls). Exactly one datum: the calls extend each other."""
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
            version=None if c.get("weight_version") is None else version_of(c["weight_version"]))
    res = trajectory_to_data({"steps": steps}, interactions, task_id, trajectory_id,
                             trajectory_advantage=advantage, checkpoint_version=checkpoint_version)
    if len(res.datums) != 1:
        raise ValueError(f"segment {seg[0]['id']} made {len(res.datums)} datums")
    return res


def segment_datum(seg: list[dict], advantage: float, checkpoint_version: int, task_id: str = "", trajectory_id: str = "",
                  version_of=lambda v: v + VERSION_OFFSET):
    """The tinker.Datum platoon's trajectory_to_data builds for this segment (segment_data's one datum)."""
    return segment_data(seg, advantage, checkpoint_version, task_id, trajectory_id, version_of).datums[0]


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

    def episode(self, seg: list[dict]) -> str:
        return self.lab.episode_of.get(seg[0]["id"], seg[0]["id"])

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
    publishes each new version with publish_model_binding; MSL step = version - VERSION_OFFSET (= version)."""

    # platoon reads capabilities from class flags (platoon.train.workflow.protocol.capabilities_of): none of
    # GroupRolloutWorkflow's (no entry settings, verdicts, lease, workers, credit): its datums are final.
    takes_stale_filter = True
    stale_filter = "datum"

    def __init__(self, lab: LabCredit | None = None, poll_secs: float | None = None, persist: bool = True,
                 datum_form: str = "tinker", loss_norm: str | None = None, **_):
        if lab is None and os.environ.get("SPOOL_VERSION_SHIFT") in (None, ""):
            # the engines' label convention decides every staleness decision: never guess it
            raise RuntimeError("SpoolWorkflow needs SPOOL_VERSION_SHIFT (-1 under the miles-tinker backend, whose "
                               "engines label the weights after k steps k + 1; 0 for labels = steps trained)")
        self.lab = lab or LabCredit(LabConfig.from_env())
        self.loss_norm = loss_norm or os.environ.get("SPOOL_LOSS_NORM", "platoon")
        if self.loss_norm not in LOSS_NORMS:
            raise ValueError(f"SPOOL_LOSS_NORM={self.loss_norm!r}: expected one of {LOSS_NORMS}")
        if self.loss_norm == "experiment" and os.environ.get("PLATOON_EXPERIMENT_NORM") != "1":
            # an unpatched platoon would normalize per microbatch, ignoring the experiments
            raise RuntimeError("SPOOL_LOSS_NORM=experiment needs platoon with docs/port/platoon-loss-weights.patch "
                               "and PLATOON_EXPERIMENT_NORM=1")
        self.queue = SpoolQueue(self.lab, persist=persist)
        self.poll_secs = float(os.environ.get("SPOOL_POLL_SECS", "30") if poll_secs is None else poll_secs)
        self.version = VERSION_OFFSET   # platoon's launch publish is version 0
        self.datum_form = datum_form
        self.groups: dict[str, int] = {}   # experiment -> NORM_GROUP_KEY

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
            datum = segment_datum_dict(seg, adv, v)
        else:
            datum = segment_datum(seg, adv, v, task_id=self.lab.competition(trial), trajectory_id=trial,
                                  version_of=self.lab.cfg.eff_version)
        if self.loss_norm == "experiment":
            gid = self.groups.setdefault(self.queue.episode(seg), len(self.groups))
            if self.datum_form == "dict":
                datum["loss_fn_inputs"][NORM_GROUP_KEY] = [gid]
            else:
                import tinker
                import torch
                datum.loss_fn_inputs[NORM_GROUP_KEY] = tinker.TensorData.from_torch(torch.tensor([gid], dtype=torch.int64))
        return datum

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


class TrialWorkflow(SpoolWorkflow):
    """SpoolWorkflow over the external lab agent's trial dirs (docs/agents/EXTERNAL_LAB_AGENT.md §10): the lab credit
    layer with source "trials" (src/lab_credit/trials.py TrialScan: the same facts, segments and order as the spool;
    archived records' rewards joined from the trials' grade.json). Datum building, version map and loss
    normalization are SpoolWorkflow's. environments[].workflow: "src.platoon_spool.workflow:TrialWorkflow"."""

    def __init__(self, lab: LabCredit | None = None, **kw):
        if lab is None:
            if os.environ.get("SPOOL_VERSION_SHIFT") in (None, ""):
                raise RuntimeError("TrialWorkflow needs SPOOL_VERSION_SHIFT (see SpoolWorkflow)")
            lab = LabCredit(LabConfig.from_env(), source="trials")
        super().__init__(lab=lab, **kw)
