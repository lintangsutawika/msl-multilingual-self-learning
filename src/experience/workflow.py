"""ExperienceWorkflow: platoon's frontend reading the experience service (docs/agents/EXPERIENCE_AND_CREDIT.md §3.8).

environments[].workflow: "src.experience.workflow:ExperienceWorkflow", with workflow_kwargs:

    experience_url, experience_run, token_file     the service and the run (token file 0600)
    consumer                                        this frontend's claim name (default "platoon")
    version_shift, max_staleness, critic_only_steps the handshake: must equal the run's config (refuses to start)
    max_tokens                                      SPOOL_MAX_TOKENS: longer segments are not rows
    loss_norm                                       platoon | experiment (norm_group = the experience; the
                                                    PLATOON_EXPERIMENT_NORM patch)
    prefetch                                        claims per round trip (claim_many); the rest wait locally
    lease_s, take_wait_s                            lease length (renewed by a heartbeat), long-poll per claim
    shared_payload                                  read token files on the shared filesystem (else via the service)
    kinds                                           experience kinds to train (default: the run's)

One draw = one platoon group = one claimed UNIT (platoon's workflow_config.group_size stays 1: the service gives the
members). A unit is either an ungrouped experience (dispatch.group_size 1, selectors), exactly as before, or a TASK
GROUP's ready members (dispatch.group_size G > 1, src/experience/groups.py): the members are run as the group's
rollouts, each converted alone and stamped with its experience and group ids (the estimator's group baseline reads
them). For each experience the workflow converts its steps with
platoon's own converter (get_train_data_for_trajectory_collection: TITO prefix-merging, so rows = MSL segments; the
segments today's seg_ok drops -- unaligned, over max_tokens, stale at claim -- are excluded steps), and lets
GroupRolloutWorkflow run the rest: the entry's credit estimator (src/credit), the error-token filter, the verdict.

Consumption is tied to platoon's checkpoints. The workflow wraps each entry's estimator (TrackedCredit): settle(group)
adds the experience to a settled set that the estimator's checkpointed state carries; a watcher tails the run's
checkpoints.jsonl and marks the experiences of each durable row consumed. A group that ends untrained (no credit, so no
settle) is added to the set when it returns. A heartbeat renews this consumer's leases; a restarted frontend first marks
the settled set of the checkpoint it resumed from consumed (load_state) and releases its other old claims, so a group is
trained once: those after the last durable checkpoint are trained again only because the resume rolled their update
back.

Pipeline log: <log_path>/experience_pipeline.jsonl, one line per group (claim round trip, staleness of each segment,
dropped rows, rows, action tokens, zero-advantage action tokens), plus experience/* group statistics.
"""
from __future__ import annotations

import asyncio
import collections
import glob
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import tinker
import torch
from tinker_cookbook.completers import TokensWithLogprobs

from platoon.gateway.core import TinkerLLMInteraction
from platoon.train.workers.workload import add_datum_funnel
from platoon.train.workflow.group import GroupRolloutWorkflow
from platoon.train.workflow.output import MemberOutcome
from platoon.utils.rollout_workload import RolloutWorkload
from platoon.utils.tinker_data_processing import get_train_data_for_trajectory_collection
from platoon.utils.trajectory_status import EXCLUDE_FROM_TRAINING_MISC_KEY

from src.lab_credit.spool import aligned, segments, seq_len
from .client import ExperienceClient, manifest_steps
from .outcomes import call_from_step
from .store import eff_version

logger = logging.getLogger(__name__)

NORM_GROUP_KEY = "norm_group"   # src.platoon_spool.workflow's side channel (never sent)
STATE_KEY = "experience"


def settled_in_checkpoints(log_path: str, consumer: str, run: str, seen: dict | None = None) -> list[str]:
    """The experiences that durable platoon checkpoint rows (<log_path>/**/checkpoints.jsonl, each row's credit state)
    record as settled for this consumer and run. seen: file offsets already read (incremental)."""
    seen = {} if seen is None else seen
    out: list[str] = []
    for f in glob.glob(os.path.join(log_path, "**", "checkpoints.jsonl"), recursive=True):
        with open(f, "rb") as fh:
            fh.seek(seen.get(f, 0))
            data = fh.read()
        end = data.rfind(b"\n") + 1
        seen[f] = seen.get(f, 0) + end
        for line in data[:end].splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            credit = row.get("credit") or (row.get("loop_state") or {}).get("credit") or {}  # rows are flat
            for rec in credit.values():
                mine = ((rec or {}).get("state") or {}).get(STATE_KEY) or {}
                if mine.get("consumer") == consumer and mine.get("run") == run:
                    out += list(mine.get("settled") or [])
    return out


def sweep_consumed(client, log_path: str, consumer: str, run: str) -> int:
    """Mark consumed every experience the run's durable checkpoints record as settled (idempotent). The frontend runs
    it after platoon exits: the final checkpoint is written as the run ends, after the watcher's last pass."""
    exps = sorted(set(settled_in_checkpoints(log_path, consumer, run)))
    if exps:
        client.consumed(consumer, exps)
    return len(exps)


class HandshakeError(RuntimeError):
    pass


class TrackedCredit:
    """An entry's estimator, as the workflow hands it to platoon: everything forwarded, plus the settled experiences
    in its checkpointed state (the consumption record)."""

    def __init__(self, inner: Any, workflow: "ExperienceWorkflow"):
        self.inner, self.workflow = inner, workflow
        self.setup = getattr(inner, "setup", None)
        self.needs_agents = bool(getattr(inner, "needs_agents", False))
        self.reads_spans = bool(getattr(inner, "reads_spans", False))
        self.assign_timeout_seconds = getattr(inner, "assign_timeout_seconds", 600.0)

    async def assign(self, group) -> None:
        await self.inner.assign(group)

    def settle(self, group) -> None:
        if callable(getattr(self.inner, "settle", None)):
            self.inner.settle(group)
        self.workflow.settled_add(group.task_id)

    def state(self) -> dict:
        inner = self.inner.state() if callable(getattr(self.inner, "state", None)) else None
        return {"inner": inner, STATE_KEY: {"consumer": self.workflow.consumer, "run": self.workflow.run_id,
                                            "settled": sorted(self.workflow.settled)}}

    def load_state(self, state: dict) -> None:
        if callable(getattr(self.inner, "load_state", None)) and state.get("inner") is not None:
            self.inner.load_state(state["inner"])
        mine = state.get(STATE_KEY) or {}
        if mine.get("consumer") == self.workflow.consumer and mine.get("run") == self.workflow.run_id:
            self.workflow.resumed(mine.get("settled") or [])


class ExperienceWorkflow(GroupRolloutWorkflow):
    def __init__(self, *args, experience_url: str | None = None, experience_run: str | None = None,
                 token_file: str | None = None, consumer: str = "platoon", version_shift: int | None = None,
                 max_staleness: int | None = None, critic_only_steps: int = 0, max_tokens: int = 262144,
                 loss_norm: str = "platoon", prefetch: int = 4, lease_s: float = 1800.0, take_wait_s: float = 30.0,
                 shared_payload: bool = True, kinds: list[str] | None = None, prefer_kinds: list[str] | None = None,
                 client: Any = None,
                 heartbeat: bool = True, **kw):
        super().__init__(*args, **kw)
        if loss_norm not in ("platoon", "experiment"):
            raise ValueError(f"loss_norm {loss_norm!r}: platoon | experiment")
        if loss_norm == "experiment" and os.environ.get("PLATOON_EXPERIMENT_NORM") != "1":
            raise RuntimeError("loss_norm experiment needs the patched platoon and PLATOON_EXPERIMENT_NORM=1")
        if client is None and not experience_url:
            # platoon also builds the phase-"eval" workflow from eval_workflow_kwargs (none here): an inert workflow
            # that never claims (the run has no evaluation phase on this path)
            self.inert, self.client, self.run_id = True, None, None
            self.consumer, self.version = consumer, 0
            self._entry_credit = {}
            return
        self.inert = False
        self.client = client or ExperienceClient.from_options(experience_url, experience_run, token_file)
        self.run_id = experience_run or getattr(self.client, "run", None)
        self.consumer, self.max_tokens, self.loss_norm = consumer, int(max_tokens), loss_norm
        self.prefetch, self.lease_s, self.take_wait_s = max(1, int(prefetch)), float(lease_s), float(take_wait_s)
        self.shared_payload, self.kinds, self.prefer_kinds = shared_payload, kinds, prefer_kinds
        info = self.client.run_info()
        cfg = info["config"]
        for name, mine in (("version_shift", version_shift), ("max_staleness", max_staleness),
                           ("critic_only_steps", critic_only_steps)):
            if mine is None:
                raise HandshakeError(f"ExperienceWorkflow needs {name} (the run's: {cfg.get(name)!r})")
            if cfg.get(name) != mine:
                raise HandshakeError(f"handshake: {name} is {mine!r} here and {cfg.get(name)!r} in the service's run "
                                     f"{self.run_id}: readiness and the stale filter would disagree")
        self.version_shift, self.max_staleness, self.critic_only = int(version_shift), int(max_staleness), critic_only_steps
        self.version = 0
        self.settled: set[str] = set()
        self._consumed_sent: set[str] = set()
        self._resumed: set[str] | None = None
        self._released = False
        self._queue: collections.deque = collections.deque()
        self._taken: dict[str, dict] = {}
        self._take_lock: asyncio.Lock | None = None
        self._lock_loop = None
        self.groups: dict[str, int] = {}
        self._unit_exps: dict[str, list[str]] = {}   # a task group unit's id -> its member experiences
        self._entry_credit: dict = {}
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._heartbeat = heartbeat
        self._pipeline_log = None

    # ---- the estimators, wrapped -----------------------------------------------------------------------------------
    @property
    def entry_credit(self):  # noqa: D401 - platoon sets it after construction (protocol._built_by_keywords)
        return self._entry_credit

    @entry_credit.setter
    def entry_credit(self, value) -> None:
        self._entry_credit = {k: (v if isinstance(v, TrackedCredit) else TrackedCredit(v, self))
                              for k, v in dict(value or {}).items()}

    def settled_add(self, exp: str) -> None:
        """An experience, or a task group unit (all its member experiences), is settled."""
        self.settled |= set(self._unit_exps.get(exp) or [exp])

    def resumed(self, settled: list[str]) -> None:
        """load_state of a resumed checkpoint: its settled experiences are durable (trained, or kept to be trained)."""
        self.settled |= set(settled)
        self._resumed = set(settled)
        self._send_consumed(settled)

    def _send_consumed(self, exps) -> None:
        new = sorted(set(exps) - self._consumed_sent)
        if new:
            self.client.consumed(self.consumer, new)
            self._consumed_sent |= set(new)

    # ---- background: heartbeat and the checkpoint watcher ----------------------------------------------------------
    def _start_threads(self) -> None:
        if self._threads or not self._heartbeat:
            return

        def beat():
            while not self._stop.wait(max(5.0, self.lease_s / 3)):
                try:
                    self.client.renew(self.consumer, self.lease_s)
                except Exception as e:  # noqa: BLE001
                    logger.warning("experience: lease renewal failed: %s", e)

        def watch():
            seen: dict[str, int] = {}
            while not self._stop.wait(20.0):
                try:
                    self.scan_checkpoints(seen)
                except Exception as e:  # noqa: BLE001
                    logger.warning("experience: checkpoint watch failed: %s", e)

        for fn in (beat, watch):
            t = threading.Thread(target=fn, name=f"experience-{fn.__name__}", daemon=True)
            t.start()
            self._threads.append(t)

    def scan_checkpoints(self, seen: dict[str, int]) -> int:
        """Mark consumed the settled experiences that durable checkpoint rows record (each row's credit state)."""
        if not self.log_path:
            return 0
        before = len(self._consumed_sent)
        self._send_consumed(settled_in_checkpoints(self.log_path, self.consumer, self.run_id, seen))
        return len(self._consumed_sent) - before

    # ---- versions -------------------------------------------------------------------------------------------------
    def publish_model_binding(self, sampling_client, version: int, *, policy: str | None = None) -> None:
        super().publish_model_binding(sampling_client, version, policy=policy)
        if policy is None and not self.inert:
            self.version = int(version)
            try:
                self.client.set_version(self.version)
            except Exception as e:  # noqa: BLE001 - the take carries the version too
                logger.warning("experience: could not report policy version %s: %s", version, e)

    # ---- draws ----------------------------------------------------------------------------------------------------
    async def _claim(self) -> dict:
        """The next claimed experience: from the local prefetch queue, else claim_many (one round trip)."""
        loop = asyncio.get_running_loop()
        if self._take_lock is None or self._lock_loop is not loop:
            self._take_lock, self._lock_loop = asyncio.Lock(), loop
        async with self._take_lock:
            if not self._released:
                # a fresh frontend: its old claims are no group in flight any more (the resumed checkpoint's settled
                # experiences were marked consumed in load_state, which runs before the first draw)
                await asyncio.to_thread(self.client.release, self.consumer, sorted(self._resumed or ()))
                self._released = True
                self._start_threads()
            while not self._queue:
                t0 = time.monotonic()
                got = await asyncio.to_thread(self.client.take, self.consumer, self.prefetch, self.version,
                                              self.kinds, self.take_wait_s, None, None, False, self.lease_s,
                                              self.prefer_kinds)
                rtt = time.monotonic() - t0
                for m in got:
                    m["_claim_rtt"] = rtt
                    m["_claim_batch"] = len(got)
                    self._queue.append(m)
            return self._queue.popleft()

    async def arun_episode(self, data: dict):
        if self.inert:
            raise RuntimeError("ExperienceWorkflow without a service (the eval phase's): it claims nothing")
        m = await self._claim()
        exp = m["exp"]   # a group unit's manifest has exp = its unit id
        self._taken[exp] = m
        if m.get("kind") == "group":
            self._unit_exps[exp] = [x["exp"] for x in m["members"]]
        self.last_exp = exp
        try:
            out = await super().arun_episode({**data, "task_id": exp, "experience_task": m.get("task")})
        finally:
            self._taken.pop(exp, None)
        if getattr(out, "credit", None) is None:  # no settle will come: it is done once a checkpoint records it
            self.settled_add(exp)
        self._log_group(m, out)
        return out

    async def _run_group_rollouts(self, data: dict) -> list:
        """A task group unit: its members, one rollout each (claims, converted concurrently); an ungrouped experience:
        platoon's own path (group_size 1), as before."""
        m = self._taken.get(data["task_id"]) or {}
        if m.get("kind") != "group":
            return await super()._run_group_rollouts(data)
        return list(await asyncio.gather(*(self.arun_episode_single(data, i) for i in range(len(m["members"])))))

    def build_result(self, m: dict, steps: list[dict]):
        """(TrajectoryCollectionResult, info) of one claimed experience: its kept segments as platoon's converter
        merges them (one row per MSL segment), each call an interaction with its engine version as steps trained."""
        exp = m["exp"]
        calls = sorted((call_from_step(s, exp) for s in steps), key=lambda c: c.get("ts") or 0)
        segs = segments(calls)
        keep_ids, staleness, dropped = set(), [], {"unaligned": 0, "too_long": 0, "stale": 0}
        for seg in segs:
            vs = [c["weight_version"] for c in seg if c.get("weight_version") is not None]
            st = None if not vs else self.version - eff_version(min(vs), self.version_shift, self.critic_only)
            staleness.append(st)
            if not aligned(seg):
                dropped["unaligned"] += 1
            elif seq_len(seg) > self.max_tokens:
                dropped["too_long"] += 1
            elif st is not None and st > self.max_staleness:
                dropped["stale"] += 1
            else:
                keep_ids.update(c["id"] for c in seg)
        traj_steps, interactions = [], {}
        for c in calls:
            misc: dict = {"action_misc": {"completion_id": c["id"]}}
            if c["id"] not in keep_ids:
                misc[EXCLUDE_FROM_TRAINING_MISC_KEY] = True
            else:
                v = c.get("weight_version")
                interactions[c["id"]] = TinkerLLMInteraction(
                    obs=tinker.ModelInput.from_ints(list(c["prompt_token_ids"])),
                    action=TokensWithLogprobs(tokens=list(c["response_token_ids"]),
                                              maybe_logprobs=[float(x) for x in c["response_logprobs"]]),
                    version=None if v is None else eff_version(v, self.version_shift, self.critic_only))
            traj_steps.append({"misc": misc})
        reward = (m.get("outcome") or {}).get("reward")
        collection = {"trajectories": {exp: {"steps": traj_steps, "reward": 0.0 if reward is None else float(reward)}}}
        result = get_train_data_for_trajectory_collection(
            trajectory_collection=collection, interactions=interactions, task_id=exp, checkpoint_version=self.version,
            filter_errors=False, reward_processor=lambda traj: (traj["reward"], {}))
        kept = [seg for seg in segs if seg[0]["id"] in keep_ids]
        got = [tuple(c[0] for c in calls_) for calls_ in result.datum_calls]
        want = [tuple(c["id"] for c in seg) for seg in kept]
        if got != want:  # a merge across an excluded segment: never train a row MSL would not
            raise RuntimeError(f"{exp}: converter rows {len(got)} != kept segments {len(want)}")
        if self.loss_norm == "experiment":
            gid = self.groups.setdefault(exp, len(self.groups))
            for d in result.datums:
                d.loss_fn_inputs[NORM_GROUP_KEY] = tinker.TensorData.from_torch(torch.tensor([gid], dtype=torch.int64))
        info = {"segments": len(segs), "rows": len(result.datums), "dropped": dropped, "staleness": staleness,
                "calls": len(calls)}
        result.experience_id = exp                    # the estimator's member -> experience map
        result.experience_group = m.get("_group")     # None: an ungrouped experience
        return result, info

    async def arun_episode_single(self, data: dict, rollout_number: int = 0) -> MemberOutcome:
        m = self._taken[data["task_id"]]
        if m.get("kind") == "group":   # member rollout_number of the unit
            m = {**m["members"][rollout_number], "_group": m["group"], "_claim_rtt": m.get("_claim_rtt", 0.0)}
            self._taken[data["task_id"]]["members"][rollout_number] = m
        try:
            steps = await asyncio.to_thread(manifest_steps, self.client, m, self.shared_payload)
            result, info = await asyncio.to_thread(self.build_result, m, steps)
        except Exception as exc:  # noqa: BLE001 - one experience, never the run
            logger.exception("experience %s: conversion failed: %s", m["exp"], exc)
            return MemberOutcome(result=None, workload=RolloutWorkload(), observed=False, disposition="conversion_failed")
        m["_info"] = info
        n_in = sum(len(s.get("prompt_token_ids") or []) for s in steps)
        n_out = sum(len(s.get("completion_token_ids") or []) for s in steps)
        workload = add_datum_funnel(RolloutWorkload(environment_steps=len(steps), model_calls=len(steps),
                                                    input_tokens=n_in, output_tokens=n_out, trajectories=1), result)
        stats = self._group_stats()
        n_seg = max(1, info["segments"])
        stats.scalar(**{"experience/claim_rtt_s": m.get("_claim_rtt", 0.0),
                        "experience/rows": float(info["rows"]),
                        "experience/stale_dropped_frac": info["dropped"]["stale"] / n_seg,
                        "experience/staleness_mean": (lambda v: sum(v) / len(v) if v else 0.0)(
                            [s for s in info["staleness"] if s is not None])})
        return MemberOutcome(result=result, workload=workload, observed=True, disposition="completed",
                             outcome_status="scored", success_reward=(m.get("outcome") or {}).get("reward"))

    # ---- the pipeline log -----------------------------------------------------------------------------------------
    def _log_group(self, m: dict, out) -> None:
        if m.get("kind") == "group":
            return self._log_unit(m, out)
        act = zero = 0
        for d in list(out or []):
            mask = d.loss_fn_inputs["mask"].to_torch() > 0
            adv = d.loss_fn_inputs["advantages"].to_torch()
            act += int(mask.sum())
            zero += int((adv[mask] == 0).sum())
        info = m.get("_info") or {}
        rec = {"at": time.time(), "exp": m["exp"], "task": m.get("task"), "kind": m.get("kind"),
               "policy_version": self.version, "claim_rtt_s": m.get("_claim_rtt"), "claim_batch": m.get("_claim_batch"),
               "ready_at": m.get("ready_at"), "finished_at": (m.get("outcome") or {}).get("finished_at"),
               "taken_at": m.get("taken_at"), "reward": (m.get("outcome") or {}).get("reward"),
               "rows_out": len(list(out or [])), "action_tokens": act,
               "zero_adv_tokens": zero, "verdict": getattr(out, "verdict", None), **{k: info.get(k) for k in
                                                                                    ("segments", "rows", "dropped",
                                                                                     "staleness", "calls")}}
        try:
            if self._pipeline_log is None and self.log_path:
                Path(self.log_path).mkdir(parents=True, exist_ok=True)
                self._pipeline_log = open(Path(self.log_path) / "experience_pipeline.jsonl", "a")
            if self._pipeline_log is not None:
                self._pipeline_log.write(json.dumps(rec) + "\n")
                self._pipeline_log.flush()
        except OSError as e:
            logger.warning("experience: pipeline log: %s", e)
        if act:
            try:
                self._group_stats().scalar(**{"experience/zero_adv_token_frac": zero / act})
            except Exception:  # noqa: BLE001 - outside a group (tests)
                pass

    def _log_unit(self, m: dict, out) -> None:
        """A task group unit's pipeline line: the group's facts (fill time, size at close, start-time spread, each
        member's wave / slot / state) and each member's conversion."""
        act = zero = 0
        for d in list(out or []):
            mask = d.loss_fn_inputs["mask"].to_torch() > 0
            adv = d.loss_fn_inputs["advantages"].to_torch()
            act += int(mask.sum())
            zero += int((adv[mask] == 0).sum())
        g = m.get("group_info") or {}
        mem = [{"exp": x["exp"], **{k: (x.get("_info") or {}).get(k) for k in ("segments", "rows", "dropped", "calls")},
                "reward": (x.get("outcome") or {}).get("reward"), "finished_at": (x.get("outcome") or {}).get("finished_at"),
                **{k: (x.get("group") or {}).get(k) for k in ("wave", "slot", "visit")}} for x in m["members"]]
        rec = {"at": time.time(), "unit": m["exp"], "group": m.get("group"), "task": m.get("task"), "kind": "group",
               "policy_version": self.version, "claim_rtt_s": m.get("_claim_rtt"), "claim_batch": m.get("_claim_batch"),
               "taken_at": m.get("taken_at"), "members": mem, "group_size": g.get("size"),
               "group_kept": g.get("kept"), "group_fill_s": g.get("fill_s"), "group_reason": g.get("reason"),
               "group_start_spread_s": g.get("start_spread_s"),
               "group_stragglers": sum(1 for x in g.get("members") or [] if x.get("state") in ("straggler", "cancelled")),
               "rows_out": len(list(out or [])), "action_tokens": act, "zero_adv_tokens": zero,
               "verdict": getattr(out, "verdict", None)}
        try:
            if self._pipeline_log is None and self.log_path:
                Path(self.log_path).mkdir(parents=True, exist_ok=True)
                self._pipeline_log = open(Path(self.log_path) / "experience_pipeline.jsonl", "a")
            if self._pipeline_log is not None:
                self._pipeline_log.write(json.dumps(rec) + "\n")
                self._pipeline_log.flush()
        except OSError as e:
            logger.warning("experience: pipeline log: %s", e)
        try:
            st = {"experience/group/unit_members": float(len(mem))}
            if g.get("fill_s") is not None:
                st["experience/group/fill_s"] = float(g["fill_s"])
            if g.get("kept") is not None:
                st["experience/group/size_at_close"] = float(g["kept"])
            if g.get("start_spread_s") is not None:
                st["experience/group/start_spread_s"] = float(g["start_spread_s"])
            st["experience/group/stragglers"] = float(rec["group_stragglers"])
            if act:
                st["experience/zero_adv_token_frac"] = zero / act
            self._group_stats().scalar(**st)
        except Exception:  # noqa: BLE001 - outside a group (tests)
            pass

    def close(self) -> None:
        self._stop.set()
