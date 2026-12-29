"""Task groups: the readiness rule of a group (docs/agents/EXPERIENCE_AND_CREDIT.md §3.11). Pure functions on facts.

Terms (used everywhere: code, configs, docs, logs):
    episode     one agent trajectory: an experiment, or a selector run
    group       the episodes of ONE task produced together: wave n of the task's G slots (continuous visits)
    group size  G (dispatch.group_size): the slots a task runs while it is active, ceil(G / K) concurrent lab visits of
                K = LAB_PARALLEL parallel experiments each (the deep preset: K = 2)
    batch       B groups per training step (trainer.batch_groups; platoon's train.batch_size counts groups)

Waves. Each slot of a visit keeps starting experiments, one after another, until the visit's lab budget ends (the
preset's run time / steps budget, as in the lab), each reading the task's shared lab record as today; group n is the
n-th experiment of each of the task's G slots (a wave). Slots are not synchronized: groups overlap in time, with no
barrier between waves.

The rule (facts only: it counts finished episodes and reads clocks; credit is the estimator's):
    1. A group CLOSES once m = group_min_finished of its G experiments have finished trainable (scored outcome, steps
       captured without a gap), or once every member has ended (none can finish any more), or at opened_at +
       group_max_s (the hard cap), whichever comes first.
    2. At close it is KEPT if it holds at least min(2, m) trainable finished members (for the cap: "close with what
       finished, provided at least 2 did"), else it is DROPPED (never handed out).
    3. From the close on, the members still running get straggler_grace_s; any still running then is a STRAGGLER: the
       dispatcher cancels its trial (sandbox freed), retracts any record it wrote into the task's lab record, and its
       slot moves on to its next wave. A straggler is never trained, never a peer.
    4. A kept group is READY, as ONE claim of all its trainable finished members, at close + grace, or earlier once
       every member has ended (B groups per step then hold about B x G episodes).
    5. A slot that reaches wave n only after group n has closed skips it, and a slot whose visit's lab budget has ended
       skips the waves it will never run (a SKIPPED member counts as ended).

Members are experiments. Selector runs (one per visit, as today) are not group members: each is claimed on its own,
with its own advantage rule (docs §3.11 "Selectors").
"""
from __future__ import annotations

from dataclasses import dataclass, field

MEMBER_STATES = ("running", "ended", "skipped", "straggler", "cancelled")
TERMINAL = ("ended", "skipped", "straggler", "cancelled")   # a member that can never finish (any more)
GROUP_STATES = ("open", "closed", "dropped")


@dataclass(frozen=True)
class GroupRule:
    size: int = 4                    # G
    min_finished: int = 3            # m
    straggler_grace_s: float = 1800.0
    max_s: float = 10800.0

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError(f"group size {self.size}: >= 1")
        if not 1 <= self.min_finished <= self.size:
            raise ValueError(f"group_min_finished {self.min_finished}: in [1, group size {self.size}]")
        if self.straggler_grace_s < 0 or self.max_s <= 0:
            raise ValueError("straggler_grace_s >= 0 and group_max_s > 0")

    @property
    def min_keep(self) -> int:
        """The fewest trainable finished members a closed group keeps (else it is dropped)."""
        return min(2, self.min_finished)

    @classmethod
    def of(cls, opts: dict | None) -> "GroupRule":
        o = opts or {}
        return cls(size=int(o.get("size", 4)), min_finished=int(o.get("min_finished", 3)),
                   straggler_grace_s=float(o.get("straggler_grace_s", 1800.0)), max_s=float(o.get("max_s", 10800.0)))

    def as_dict(self) -> dict:
        return {"size": self.size, "min_finished": self.min_finished, "straggler_grace_s": self.straggler_grace_s,
                "max_s": self.max_s}


@dataclass
class Member:
    exp: str
    state: str = "running"              # MEMBER_STATES (the dispatcher's and the rule's)
    finished_at: float | None = None    # the outcome's finished_at (any status)
    trainable: bool = False             # scored outcome, steps ended, no capture gap, n_steps > 0
    ended_at: float | None = None       # the dispatcher saw its trial exit (no outcome may ever come)
    launched_at: float | None = None


@dataclass
class Verdict:
    state: str                          # open | closed | dropped
    closed_at: float | None = None
    reason: str | None = None           # min_finished | all_ended | max_s
    deadline: float | None = None       # closed_at + grace: the running members are stragglers from then on
    ready_at: float | None = None       # a kept group's hand-out time: min(deadline, when every member has ended)
    stragglers: list[str] = field(default_factory=list)   # members to cancel now
    kept: int = 0                       # trainable finished members at close


def _done_at(m: Member) -> float | None:
    if m.state in ("straggler", "cancelled"):
        return None
    if m.finished_at is not None:
        return m.finished_at
    if m.state in ("ended", "skipped"):
        return m.ended_at if m.ended_at is not None else 0.0
    return None


def evaluate(rule: GroupRule, opened_at: float, members: list[Member], now: float) -> Verdict:
    """The group's state at `now` from its members' facts. Deterministic: the close time is computed from the facts
    (the m-th trainable finish, the last member's end, or the cap), not from when this runs."""
    alive = [m for m in members if m.state not in ("straggler", "cancelled")]
    fin = sorted(m.finished_at for m in alive if m.trainable and m.finished_at is not None)
    cands: list[tuple[float, str]] = []
    if len(fin) >= rule.min_finished:
        cands.append((fin[rule.min_finished - 1], "min_finished"))
    done = [_done_at(m) for m in members]
    if len(members) >= rule.size and all(d is not None for d in done) and \
            any(m.state not in ("straggler", "cancelled") for m in members):
        cands.append((max(done), "all_ended"))
    cands.append((opened_at + rule.max_s, "max_s"))
    t_close, reason = min(cands)
    if t_close > now:
        return Verdict("open")
    kept = sum(1 for t in fin if t <= t_close)
    state = "closed" if kept >= rule.min_keep else "dropped"
    deadline = t_close + rule.straggler_grace_s
    ready_at = None
    if state == "closed":
        ready_at = deadline
        if len(members) >= rule.size and all(d is not None for d in done):
            ready_at = min(deadline, max(t_close, max(done)))
    stragglers = []
    if now >= deadline:  # running past the deadline (an outcome stamped after it counts as running then)
        stragglers = [m.exp for m in members if m.state == "running" and m.ended_at is None
                      and (m.finished_at is None or m.finished_at > deadline)]
    return Verdict(state, t_close, reason, deadline, ready_at=ready_at, stragglers=stragglers, kept=kept)
