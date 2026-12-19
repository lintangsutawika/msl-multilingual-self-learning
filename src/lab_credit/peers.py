"""PeerSource: what the lab credit estimator (src/lab_credit/estimator.py) reads of the other experiments of a task.

The interface (port/experience defines the service-backed one; this file is its stand-in until that branch lands, with
the same three calls and the extras the estimator needs, marked below):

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
