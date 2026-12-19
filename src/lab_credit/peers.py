"""PeerSource: where the LabCredit platoon estimator reads peers, the frontier and what was credited
(docs/agents/EXPERIENCE_AND_CREDIT.md §4). The estimator never keeps peers in its own state; it asks a PeerSource.

Contract (port/experience <-> port/labcredit-est):

    peers(task, version_window, exclude_experiment, ...) -> list[Peer]
        The peer-eligible experiences of `task` (status scored: finished, graded, no infra failure; stale, unclaimed
        and other runs' experiences included) whose lab VERSION -- the record index t(e), the number of finished
        experiments of the task the experiment's snapshot held -- lies in version_window = (lo, hi) inclusive, minus
        exclude_experiment. `as_of` (unix time) keeps only those finished by then (default: now, or the time the
        consumer claimed exclude_experiment when the source knows it).
    frontier(task, as_of_version, k) -> list[float]
        The top-k rewards (descending) of the task's archived records that an experiment of version as_of_version saw:
        its snapshot's scored records. `experiment` (optional) names the experiment whose own snapshot is meant, which
        is exact (snapshots are per experiment); without it, the records of experiments of version < as_of_version.
    credited(experiment_id) -> bool
        Whether this consumer already credited the experiment (a frozen advantage exists; the credit log).

Peer.reward is the verifier reward the outcome recorded (the run's reward split); Peer.facts holds the raw facts (the
lab dict, grade.json, the archive's private entries: lab_credit.credit.accum_raw's inputs) for an estimator that
recomputes R(e) under its own options (noval_r, auto-submit factor, copy guard, split), which parity needs.

Implementations: ServicePeerSource (the experience service's read API, src/experience/client.py) and, for tests,
any object with these three methods.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class Peer:
    experiment_id: str
    version: int | None          # t(e): the record index of its snapshot
    reward: float | None         # the outcome's verifier reward (None: no submission / not scored on the split)
    status: str                  # the service's outcome status (scored for every peer returned)
    finished_at: float | None = None
    run: str | None = None
    facts: dict[str, Any] = field(default_factory=dict, compare=False, hash=False, repr=False)


@runtime_checkable
class PeerSource(Protocol):
    def peers(self, task: str, version_window: tuple[int, int], exclude_experiment: str | None = None, *,
              as_of: float | None = None) -> list[Peer]: ...

    def frontier(self, task: str, as_of_version: int, k: int = 1, *, experiment: str | None = None,
                 split: str = "test") -> list[float]: ...

    def credited(self, experiment_id: str) -> bool: ...


class ServicePeerSource:
    """PeerSource over the experience service (an ExperienceClient or LocalClient) for one consumer."""

    def __init__(self, client, consumer: str):
        self.client, self.consumer = client, consumer

    def _pool(self, exp: str | None, task: str, as_of: float | None) -> list[dict]:
        if exp is not None:
            got = self.client.peers(exp, consumer=self.consumer, as_of=as_of)
            return got["peers"]
        return [{"exp": v["exp"], "run": v["run"], "t": v["t"], "finished": (v["outcome"] or {}).get("finished_at"),
                 "facts": (v["outcome"] or {}).get("facts") or {}, "reward": (v["outcome"] or {}).get("reward")}
                for v in self.client.experiences(task=task, kind="experiment", status="scored", facts=True)
                if as_of is None or ((v["outcome"] or {}).get("finished_at") or 0) <= as_of]

    def peers(self, task: str, version_window: tuple[int, int], exclude_experiment: str | None = None, *,
              as_of: float | None = None) -> list[Peer]:
        lo, hi = version_window
        out = []
        for p in self._pool(exclude_experiment, task, as_of):
            if p["exp"] == exclude_experiment or p["t"] is None or not lo <= p["t"] <= hi:
                continue
            raw = (p.get("facts") or {}).get("raw") or {}
            reward = p.get("reward", raw.get("r"))
            out.append(Peer(p["exp"], p["t"], reward, "scored", p.get("finished"), p.get("run"), p.get("facts") or {}))
        return out

    def frontier(self, task: str, as_of_version: int, k: int = 1, *, experiment: str | None = None,
                 split: str = "test") -> list[float]:
        if experiment is not None:
            view = self.client.experience(experiment, facts=True)
            raw = ((view.get("outcome") or {}).get("facts") or {}).get("raw") or {}
            snap: Sequence[float] = raw.get("snap_r") or []
        else:
            snap = [p.reward for p in self.peers(task, (0, as_of_version - 1)) if p.reward is not None]
        return sorted(snap, reverse=True)[:k]

    def credited(self, experiment_id: str) -> bool:
        return bool(self.client.credited(self.consumer, experiment_id))
