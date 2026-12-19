"""PeerSource: what the lab credit estimator (src/lab_credit/estimator.py) reads of the other experiments of a task.

ONE interface for the estimator and every source (reconciled from port/experience and port/labcredit-est: the three
calls of the design doc plus the extras the estimator needs, marked below):

    peers(task, version_window, exclude_experiment) -> [Peer(exp_id, version, reward, status, finished)]
        the task's experiments FINISHED as of the source's clock (now()), other than exclude_experiment, whose version
        t (the task record's size when the experiment started: the lab's "version", docs/accum/DESIGN.md §3) lies in
        version_window = (lo, hi) inclusive (None: any t). Ordered by experiment id: the baseline is a float sum, and
        today's engine sums the peers in that order, so the same order gives bit-equal advantages. reward = R(e)
        under the estimator's reward rule (the source is built with it: noval_r, reward_split, validate, auto-submit
        factor, frontier bonus); status "scored" for a peer-eligible experiment (only those are returned today).
        `finished` (epoch seconds) is an EXTRA 5th field: the fallback baseline takes the last fallback_n finished.
    frontier(task, as_of_version, k=None) -> rewards of the task record holding as_of_version records (an
        experiment's snapshot), best first; the top k, or all with k None (frontier_ref randk samples from all).
    credited(experiment_id) -> bool: whether some consumer already froze an advantage for it (audit only here).
  EXTRAS:
    now() -> float                    the clock peers() answers as of (the take time: today's SPOOL_NOW)
    experiment(exp_id) -> dict|None   its own facts: {exp_id, task, kind ("experiment"|"selector"), status ("scored",
                                      "pending" = not finished as of now(), "invalid"), reason, t, finished, reward,
                                      scored (a valid submission, not the no-submission value), auto}
    selection(exp_id) -> dict|None    a selector's {task, t, candidates (ids, best validation first), r_test {id: R},
                                      nominee}; None if it is not creditable (skipped by the runner, no grades, ...)
    credit_log(record) (optional)     the estimator's audit record of each credited group

ServicePeerSource (below) is the experience service's: the facts the Harbor plugin stored, R(e) by the same accum_raw ->
experiment_reward under the estimator's rule; factory src.lab_credit.peers:service_source.

LabRunSource is the run-files-backed source: today's LabCredit facts (lab_index, trial dirs, grades, private.json,
selections) over SpoolScan or TrialScan, i.e. exactly the experiments, rewards and snapshots today's engine sees. It
serves the parity replay (scripts/port/parity_est.py) and any run without the experience service.
"""
from __future__ import annotations

import os
import time
from dataclasses import replace
from typing import NamedTuple, Protocol, runtime_checkable

from . import credit as C
from .config import LabConfig


class Peer(NamedTuple):
    exp_id: str
    version: int        # t: the record size at the experiment's start
    reward: float       # R under the estimator's reward rule
    status: str         # "scored"
    finished: float     # epoch seconds (EXTRA: the fallback's order)


@runtime_checkable
class PeerSource(Protocol):
    def now(self) -> float: ...

    def experiment(self, exp_id: str) -> dict | None: ...

    def peers(self, task: str, version_window: tuple[int, int] | None, exclude_experiment: str | None) -> list[Peer]: ...

    def frontier(self, task: str, as_of_version: int, k: int | None = None) -> list[float]: ...

    def selection(self, exp_id: str) -> dict | None: ...

    def credited(self, experiment_id: str) -> bool: ...


class LabRunSource:
    """PeerSource over a rollout run's files, through a LabCredit (whose LabConfig carries the reward rule).

    clock: None = live (SPOOL_NOW or time.time(), the view re-read at most every refresh_s); set_clock(t) pins it (the
    replay's poll time). The view (experiments finished by now, their R, the snapshot index) is rebuilt when the clock
    moves."""

    def __init__(self, lab, clock: float | None = None, refresh_s: float = 30.0):
        self.lab = lab
        self.cfg: LabConfig = lab.cfg
        self._clock = clock
        self.refresh_s = refresh_s
        self._view_at: float | None = None
        self._built: float = 0.0
        self.log: list[dict] = []
        self.frontier_conflicts: set[tuple[str, int]] = set()

    # --- clock ---------------------------------------------------------------------------------------------------
    def set_clock(self, now: float | None) -> None:
        self._clock = now

    def now(self) -> float:
        if self._clock is not None:
            return float(self._clock)
        return float(os.environ.get("SPOOL_NOW") or time.time())

    def _view(self):
        now = self.now()
        stale = self._view_at != now if self._clock is not None else time.time() - self._built >= self.refresh_s
        if self._view_at is None or stale:
            exps = self.lab.experiments()      # every finished-on-disk experiment, in trial order (facts cached)
            self.by_trial = {e["trial"]: e for e in exps}
            self.R = {e["trial"]: C.experiment_reward(e, self.cfg) for e in exps}
            self.done: dict[str, list[dict]] = {}
            for e in exps:
                if e["finished"] <= now:
                    self.done.setdefault(e["task"], []).append(e)
            self.snap: dict[tuple[str, int], list[float]] = {}
            for e in exps:  # a snapshot is a fact of the record, not of time
                key, s = (e["task"], e["t"]), sorted(e["snap_r"], reverse=True)
                if key in self.snap and self.snap[key] != s:
                    self.frontier_conflicts.add(key)
                self.snap.setdefault(key, s)
            self._view_at, self._built = now, time.time()
        return now

    # --- PeerSource ----------------------------------------------------------------------------------------------
    def experiment(self, exp_id: str) -> dict | None:
        now = self._view()
        lab = self.lab
        if (self.cfg.sel_dir / f"{exp_id}.json").exists():
            raw = lab.selector_facts(exp_id) if lab.wanted(exp_id) else {"skip": "excluded"}
            if raw is None:
                return None
            ok = "skip" not in raw
            return {"exp_id": exp_id, "task": raw.get("task", lab.competition(exp_id)), "kind": "selector",
                    "status": "scored" if ok else "invalid", "reason": raw.get("skip", ""), "t": raw.get("t")}
        raw = lab.raw.get(exp_id)
        if raw is None:
            return None  # unknown, excluded, or not finished on disk
        if "skip" in raw:
            return {"exp_id": exp_id, "task": lab.competition(exp_id), "kind": "experiment", "status": "invalid",
                    "reason": raw["skip"]}
        e = self.by_trial[exp_id]
        return {"exp_id": exp_id, "task": e["task"], "kind": "experiment",
                "status": "scored" if e["finished"] <= now else "pending", "reason": e["why"], "t": e["t"],
                "finished": e["finished"], "reward": self.R[exp_id], "scored": e["test"] is not None,
                "auto": bool(e.get("auto"))}

    def peers(self, task: str, version_window: tuple[int, int] | None, exclude_experiment: str | None) -> list[Peer]:
        self._view()
        lo, hi = version_window if version_window is not None else (None, None)
        return [Peer(e["trial"], e["t"], self.R[e["trial"]], "scored", e["finished"])
                for e in self.done.get(task, [])
                if e["trial"] != exclude_experiment and (lo is None or lo <= e["t"] <= hi)]

    def frontier(self, task: str, as_of_version: int, k: int | None = None) -> list[float]:
        self._view()
        s = self.snap.get((task, as_of_version), [])
        return list(s if k is None else s[:k])

    def selection(self, exp_id: str) -> dict | None:
        raw = self.lab.selector_facts(exp_id)
        if raw is None or "skip" in raw:
            return None
        return {"task": raw["task"], "t": raw["t"], "candidates": [c["id"] for c in raw["cands"]],
                "r_test": {c["id"]: c["r_test"] for c in raw["cands"]}, "nominee": raw["nominee"]}

    def credited(self, experiment_id: str) -> bool:
        return experiment_id in self.lab.fixed

    def credit_log(self, record: dict) -> None:
        self.log.append(record)


def run_source(rule: LabConfig, env: dict | None = None, source: str | None = None, refresh_s: float = 30.0,
               **_ignored) -> LabRunSource:
    """credit_options.source's default factory: a LabRunSource over the run named by `env` (the SPOOL_* paths:
    SPOOL_DIR, SPOOL_TRIALS_DIR, SPOOL_TASKS_DIR, SCORE_KEYS_DIR, METRIC_DIRECTIONS, SPOOL_SOURCE, ...; default: this
    process's environment), with the estimator's reward / advantage rule (`rule`) laid over the env's."""
    from .engine import LabCredit

    base = LabConfig.from_env(dict(os.environ if env is None else env), check_reward_split=False)
    cfg = replace(base, **{f: getattr(rule, f) for f in RULE_FIELDS})
    cfg.check()
    return LabRunSource(LabCredit(cfg, source=source), refresh_s=refresh_s)


# The LabConfig fields that decide an advantage (and so belong to the estimator's options, not to the source's paths).
RULE_FIELDS = ("reward_split", "validate", "noval_r", "auto_r_factor", "frontier_bonus", "window", "alpha",
               "frontier_ref", "frontier_k", "normalize", "min_peers", "peer_timeout", "fallback_n", "sel_on",
               "sel_weight", "sel_nonom", "max_staleness")


class ServicePeerSource:
    """PeerSource over the experience service (src/experience): the facts the Harbor plugin stored (the lab dict,
    grade.json, the archive's private entries, a selector's facts), turned into R(e) with today's accum_raw ->
    experiment_reward under the estimator's rule (score keys and metric directions from the source's env), as of
    the source's clock. Peers in experiment-id order (bit-equal baselines). One run (peer_runs: later)."""

    def __init__(self, client, lab, consumer: str = "platoon", clock: float | None = None, refresh_s: float = 30.0):
        self.client, self.lab, self.cfg, self.consumer = client, lab, lab.cfg, consumer
        self._clock, self.refresh_s = clock, refresh_s
        self._tasks: dict[str, tuple] = {}
        self._raw: dict[str, dict | None] = {}

    def set_clock(self, now: float | None) -> None:
        self._clock = now

    def now(self) -> float:
        if self._clock is not None:
            return float(self._clock)
        return float(os.environ.get("SPOOL_NOW") or time.time())

    def _facts(self, v: dict) -> dict | None:
        """accum_raw facts of a scored experiment view (cached: facts never change once finished)."""
        x = v["exp"]
        if x not in self._raw:
            f = (v.get("outcome") or {}).get("facts") or {}
            if "lab" not in f:
                self._raw[x] = None
            else:
                comp = self.lab.competition(x)
                raw = self.lab.accum_raw(comp, f["lab"], f["grade"], f.get("private") or {})
                if raw["missing"]:
                    self._raw[x] = None
                else:
                    raw.update(trial=x, task=comp, t=v["t"], finished=v["outcome"]["finished_at"])
                    self._raw[x] = raw
        return self._raw[x]

    def _view(self, task: str):
        now = self.now()
        got = self._tasks.get(task)
        if got is None or (self._clock is not None and got[1] != now) or \
                (self._clock is None and time.time() - got[0] >= self.refresh_s):
            exps = []
            for v in self.client.experiences(task=task, kind="experiment", status="scored", facts=True):
                raw = self._facts(v)
                if raw is not None:
                    exps.append(raw)
            exps.sort(key=lambda e: e["trial"])
            snap: dict[int, list[float]] = {}
            for e in exps:
                snap.setdefault(e["t"], sorted(e["snap_r"], reverse=True))
            got = self._tasks[task] = (time.time(), now if self._clock is not None else None, exps, snap)
        return now, got[2], got[3]

    def experiment(self, exp_id: str) -> dict | None:
        try:
            v = self.client.experience(exp_id, facts=True)
        except Exception:
            return None
        o = v.get("outcome")
        if o is None:
            return None
        kind = v.get("kind")
        if o["status"] != "scored":
            return {"exp_id": exp_id, "task": v.get("task"), "kind": kind, "status": "invalid",
                    "reason": o.get("reason") or o.get("status")}
        if kind == "selector":
            return {"exp_id": exp_id, "task": v.get("task"), "kind": "selector", "status": "scored", "reason": "",
                    "t": v.get("t")}
        raw = self._facts(v)
        if raw is None:
            return {"exp_id": exp_id, "task": v.get("task"), "kind": kind, "status": "invalid",
                    "reason": "no facts or a missing verifier reward"}
        now = self.now()
        return {"exp_id": exp_id, "task": raw["task"], "kind": "experiment",
                "status": "scored" if raw["finished"] <= now else "pending", "reason": raw["why"], "t": raw["t"],
                "finished": raw["finished"], "reward": C.experiment_reward(raw, self.cfg),
                "scored": raw["test"] is not None, "auto": bool(raw.get("auto"))}

    def peers(self, task: str, version_window, exclude_experiment: str | None) -> list:
        now, exps, _ = self._view(task)
        lo, hi = version_window if version_window is not None else (None, None)
        return [Peer(e["trial"], e["t"], C.experiment_reward(e, self.cfg), "scored", e["finished"]) for e in exps
                if e["finished"] <= now and e["trial"] != exclude_experiment and (lo is None or lo <= e["t"] <= hi)]

    def frontier(self, task: str, as_of_version: int, k: int | None = None) -> list[float]:
        _, _, snap = self._view(task)
        s = snap.get(as_of_version, [])
        return list(s if k is None else s[:k])

    def selection(self, exp_id: str) -> dict | None:
        try:
            v = self.client.experience(exp_id, facts=True)
        except Exception:
            return None
        raw = ((v.get("outcome") or {}).get("facts") or {}).get("selector")
        if not raw or "skip" in raw:
            return None
        return {"task": raw["task"], "t": raw["t"], "candidates": [c["id"] for c in raw["cands"]],
                "r_test": {c["id"]: c["r_test"] for c in raw["cands"]}, "nominee": raw["nominee"]}

    def credited(self, experiment_id: str) -> bool:
        return bool(self.client.credited(self.consumer, experiment_id))

    def credit_log(self, record: dict) -> None:
        try:
            self.client.log_credit(self.consumer, record["exp_id"], record)
        except Exception:  # an audit record never fails a group
            pass


def service_source(rule: LabConfig, url: str = "", run: str = "", token_file: str | None = None,
                   consumer: str = "platoon", env: dict | None = None, refresh_s: float = 30.0, client=None,
                   **_ignored) -> ServicePeerSource:
    """credit_options.source = "src.lab_credit.peers:service_source": a ServicePeerSource over the experience
    service's run (url, run, token_file), with the estimator's rule laid over `env` (score keys, metric directions,
    tasks dir, reward backfill: what accum_raw needs)."""
    from .engine import LabCredit

    e = dict(os.environ if env is None else env)
    e["SPOOL_SEG_INDEX"] = "off"
    base = LabConfig.from_env(e, check_reward_split=False)
    cfg = replace(base, **{f: getattr(rule, f) for f in RULE_FIELDS})
    cfg.check()
    if client is None:
        from src.experience.client import ExperienceClient
        client = ExperienceClient.from_options(url, run, token_file)
    return ServicePeerSource(client, LabCredit(cfg, source="trials", log=lambda m: None), consumer,
                             refresh_s=refresh_s)
