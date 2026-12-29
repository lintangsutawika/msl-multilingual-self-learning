"""PeerSource: the FACTS the lab credit estimator (src/lab_credit/estimator.py) reads of an experiment and the other
experiments of its task. ONE interface, reconciled from port/experience and port/labcredit-est.

The boundary (docs/agents/EXPERIENCE_AND_CREDIT.md §2): a source stores and serves facts, the verifier owns rewards, and
all advantage math -- R(e) under the estimator's reward rule (reward split, noval_r, auto-submit factor, copy guard,
frontier bonus), the peer baseline, the frontier -- lives in the estimator. A source never shapes a reward.

    now() -> float
        the clock peers() answers as of (live: the time; a replay pins it: today's SPOOL_NOW).
    experiment(exp_id) -> dict | None
        {exp_id, task, kind ("experiment" | "selector"), status ("scored"; "pending" = not finished as of now();
        "invalid"), reason, t, finished, facts}; None when unknown (not finished on disk, excluded, unindexed).
    peers(task, version_window, exclude_experiment) -> [Peer(exp_id, version, status, finished, facts)]
        the task's peer-eligible (status "scored") experiments FINISHED as of now(), other than exclude_experiment, whose
        version t (the task record's size when the experiment started) lies in version_window = (lo, hi) inclusive
        (None: any t). ORDERED BY EXPERIMENT ID: the baseline is a float sum, and today's engine sums the peers in that
        order, so the same order gives bit-equal advantages.
    selection(exp_id) -> dict | None
        a selector's facts {task, t, candidates (ids, best validation first), r_test {id: the verifier's test-split
        reward of the candidate's record}, nominee}; None if not creditable (skipped by the runner, no grades, ...).
    credited(experiment_id) -> bool
        whether this consumer already credited it (the credit log).
    group(group_id) -> dict | None  (optional; task groups)
        the group's facts: {grp, task, size, opened_at, closed_at, state, members: [{exp, wave, slot, visit, state
        (running | ended | skipped | straggler | cancelled), kind, status (outcome), finished_at, launched_at}]}; a
        straggler is never a peer, so peers() leaves stragglers out too.
    credit_log(record)  (optional)
        the estimator's audit record of each credited group.

facts (per experiment) = what the agent and the verifier wrote, unshaped: `lab` (the experiment's record dict: its
store with the submitted file's sha256, signed validation line and auto_submitted flag, and its snapshot's archive),
`grade` (the verifier's grade.json: per split score, validity and REWARD as the verifier wrote them), `private` (the
archive records' verifier grades and rewards), and optionally `weight_version` (the oldest engine version it sampled).
The estimator turns them into R(e) and the frontier with today's credit.accum_raw -> experiment_reward
(estimator.RewardShaper), so its advantages are bit-equal to today's engine.

Sources: LabRunSource (a rollout run's files, through LabCredit: the parity replays, any run without the service) and
ServicePeerSource (the experience service: the facts the Harbor plugin stored).
"""
from __future__ import annotations

import os
import time
from dataclasses import replace
from typing import Any, NamedTuple, Protocol, runtime_checkable

from .config import LabConfig


class Peer(NamedTuple):
    exp_id: str
    version: int        # t: the record size at the experiment's start
    status: str         # "scored"
    finished: float     # epoch seconds (the fallback's order)
    facts: dict         # the unshaped facts (module docstring)


@runtime_checkable
class PeerSource(Protocol):
    def now(self) -> float: ...

    def experiment(self, exp_id: str) -> dict | None: ...

    def peers(self, task: str, version_window: tuple[int, int] | None, exclude_experiment: str | None) -> list[Peer]: ...

    def selection(self, exp_id: str) -> dict | None: ...

    def credited(self, experiment_id: str) -> bool: ...


class LabRunSource:
    """PeerSource over a rollout run's files, through a LabCredit (paths; its LabConfig's split decides only which
    experiments are peer-eligible, as today's experiments() skips them).

    clock: None = live (SPOOL_NOW or time.time(), the view re-read at most every refresh_s); set_clock(t) pins it (the
    replay's poll time)."""

    def __init__(self, lab, clock: float | None = None, refresh_s: float = 30.0):
        self.lab = lab
        self.cfg: LabConfig = lab.cfg
        self._clock = clock
        self.refresh_s = refresh_s
        self._view_at: float | None = None
        self._built: float = 0.0
        self.log: list[dict] = []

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
            self.done: dict[str, list[dict]] = {}
            for e in exps:
                if e["finished"] <= now:
                    self.done.setdefault(e["task"], []).append(e)
            self._view_at, self._built = now, time.time()
        return now

    def _facts(self, trial: str) -> dict:
        return dict(self.lab.inputs.get(trial) or {})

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
                "finished": e["finished"], "facts": self._facts(exp_id)}

    def peers(self, task: str, version_window: tuple[int, int] | None, exclude_experiment: str | None) -> list[Peer]:
        self._view()
        lo, hi = version_window if version_window is not None else (None, None)
        return [Peer(e["trial"], e["t"], "scored", e["finished"], self._facts(e["trial"]))
                for e in self.done.get(task, [])
                if e["trial"] != exclude_experiment and (lo is None or lo <= e["t"] <= hi)]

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
    process's environment). The rule's split and validation decide which experiments are peer-eligible (a missing
    verifier reward on the split skips one, as today); no reward is shaped here."""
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
    """PeerSource over the experience service (src/experience): the facts the Harbor plugin stored, as they are. One
    run (peer_runs: later)."""

    def __init__(self, client, consumer: str = "platoon", clock: float | None = None, refresh_s: float = 30.0):
        self.client, self.consumer = client, consumer
        self._clock, self.refresh_s = clock, refresh_s
        self._tasks: dict[str, tuple] = {}

    def set_clock(self, now: float | None) -> None:
        self._clock = now

    def now(self) -> float:
        return float(self._clock) if self._clock is not None else time.time()

    @staticmethod
    def _peer_facts(v: dict) -> dict:
        f = dict((v.get("outcome") or {}).get("facts") or {})
        f.pop("raw", None)  # the plugin's own status computation, not a fact for credit
        return f

    def _view(self, task: str) -> tuple[float, list[dict]]:
        now = self.now()
        got = self._tasks.get(task)
        if got is None or (self._clock is not None and got[1] != now) or \
                (self._clock is None and time.time() - got[0] >= self.refresh_s):
            exps = sorted((v for v in self.client.experiences(task=task, kind="experiment", status="scored",
                                                              facts=True)
                           if (v.get("group") or {}).get("state") not in ("straggler", "cancelled")),
                          key=lambda v: v["exp"])
            got = self._tasks[task] = (time.time(), now if self._clock is not None else None, exps)
        return now, got[2]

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
        fin = o["finished_at"]
        return {"exp_id": exp_id, "task": v.get("task"), "kind": "experiment",
                "status": "scored" if fin <= self.now() else "pending", "reason": o.get("reason") or "",
                "t": v.get("t"), "finished": fin, "facts": self._peer_facts(v)}

    def peers(self, task: str, version_window, exclude_experiment: str | None) -> list[Peer]:
        now, exps = self._view(task)
        lo, hi = version_window if version_window is not None else (None, None)
        return [Peer(v["exp"], v["t"], "scored", v["outcome"]["finished_at"], self._peer_facts(v)) for v in exps
                if v["outcome"]["finished_at"] <= now and v["exp"] != exclude_experiment and v["t"] is not None
                and (lo is None or lo <= v["t"] <= hi)]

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

    def group(self, group_id: str) -> dict | None:
        try:
            return self.client.group(group_id)
        except Exception:
            return None

    def credit_log(self, record: dict) -> None:
        try:
            self.client.log_credit(self.consumer, record["exp_id"], record)
        except Exception:  # an audit record never fails a group
            pass


def service_source(rule: LabConfig, url: str = "", run: str = "", token_file: str | None = None,
                   consumer: str = "platoon", refresh_s: float = 30.0, client: Any = None,
                   **_ignored) -> ServicePeerSource:
    """credit_options.source = "src.lab_credit.peers:service_source": a ServicePeerSource over the experience
    service's run (url, run, token_file)."""
    if client is None:
        from src.experience.client import ExperienceClient
        client = ExperienceClient.from_options(url, run, token_file)
    return ServicePeerSource(client, consumer, refresh_s=refresh_s)
