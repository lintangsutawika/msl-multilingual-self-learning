"""Task groups on the dispatcher (dispatch.group_size G > 1; docs/agents/EXPERIENCE_AND_CREDIT.md §3.11).

Continuous visits with position-based waves:
  - an active task runs G SLOTS: ceil(G / K) concurrent lab visits of K = LAB_PARALLEL parallel experiments each (the
    deep preset: K = 2), all sharing the task's lab record (appends are locked);
  - a visit runs for its lab budget, as the lab does (the preset's run time / steps budget: LAB_TOTAL_SECONDS,
    LAB_TOTAL_STEPS, with the selector's share reserved; src/rollout/lab_runner.py continuous_cfg): each of its slots
    keeps starting experiments, one after another, while lab_runner.plan_next allows a new one (enough time and steps
    left), each with at most the preset's experiment budget cut to what is left, each reading the shared record;
  - GROUP n = the n-th experiment of each of the task's G slots (a WAVE): groups overlap in time, with no barrier
    between waves. The group's id is registered with the experience service when its first member starts, and every
    member joins it with its wave / slot / visit indices;
  - the service closes groups (m of G finished, all ended, or the hard cap) and names the stragglers; the dispatcher
    cancels each straggler's trial (SIGTERM: Harbor stops the sandbox), retracts any record it wrote into the task's
    record, acknowledges the cancel, and the slot moves on to its next wave. A slot reaching a wave whose group is no
    longer open skips it, and a slot whose visit's budget has ended skips every later wave (registered as skipped
    members, so a group never waits for an experiment that will not come);
  - once a visit's slots have all ended, its selector runs (one per visit, as today: claimed on its own, with its own
    rule); once all of the task's visits have ended, the next task takes its place.

GroupScheduler is pure bookkeeping (tests); ServiceLink is the dispatcher's small HTTP client (stdlib only: the
dispatcher's venv need not have httpx).
"""
from __future__ import annotations

import json
import math
import random
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


def lab_budget(env: dict) -> dict:
    """A visit's lab budget from the LAB_* settings (the preset filled in): lab_runner.continuous_cfg."""
    from src.agents.lab_presets import preset_env
    from src.rollout import lab_runner

    lab_runner.env_overlay(preset_env(env, None if env.get("LAB_PRESET") else "deep"))
    try:
        return lab_runner.continuous_cfg()
    finally:
        lab_runner.env_overlay(None)


def plan_next(now, t_end, running, used_steps, reserved_steps, cfg):
    from src.rollout.lab_runner import plan_next as _plan   # the lab's own rule

    return _plan(now, t_end, running, used_steps, reserved_steps, cfg)


@dataclass
class Slot:
    task: str
    index: int          # 0 .. G-1 within the task's visits
    visit: int          # index // K
    wave: int = 0       # the wave this slot's next experiment belongs to (0-based)
    trial: str | None = None
    done: bool = False  # its visit's budget has ended
    trials: list[str] = field(default_factory=list)


@dataclass
class Visit:
    index: int
    t_end: float
    slots: list[Slot]
    used: int = 0                                           # steps used by its ended experiments
    reserved: dict[str, int] = field(default_factory=dict)  # running experiment -> its step budget
    retired: bool = False

    def running(self) -> int:
        return sum(s.trial is not None for s in self.slots)


@dataclass
class Active:
    task: str
    epoch: str          # this activation's id part
    visits: list[Visit]

    @property
    def slots(self) -> list[Slot]:
        return [s for v in self.visits for s in v.slots]


class GroupScheduler:
    def __init__(self, tasks, inflight: int, group_size: int, visit_parallel: int, budget: dict, rng=random,
                 gpu_tasks=(), gpu_frac=None, clock=None):
        if group_size < 2:
            raise ValueError("GroupScheduler is for group_size >= 2 (G = 1 keeps the LabScheduler)")
        self.tasks, self.G, self.K, self.budget, self.rng = list(tasks), group_size, max(1, visit_parallel), budget, rng
        self.V = math.ceil(self.G / self.K)
        self.n_active = max(1, min(len(self.tasks), inflight // self.G))
        self.active: dict[str, Active] = {}
        self.order: list[str] = []
        self.gpu_tasks = {t for t in gpu_tasks if t in set(self.tasks)} if gpu_frac is not None else set()
        self.gpu_target = round(gpu_frac * self.n_active) if self.gpu_tasks else 0
        self.orders: dict[bool, list[str]] = {True: [], False: []}
        self.visits = {True: 0, False: 0}
        self.retired_visits: list[tuple[str, int, list[str]]] = []   # (task, visit, its trials): selectors
        self.by_trial: dict[str, tuple[Slot, Visit]] = {}
        self.members: dict[str, set[int]] = {}      # group id -> slots that started or skipped it
        self.skips: list[tuple[str, Slot, int]] = []  # (group, slot, wave) to register as skipped
        self.n = 0
        self.clock = clock or (lambda: datetime.now().strftime("%m%d%H%M%S"))

    # ---- the active set (as the LabScheduler's: shuffled passes, GPU-pool oversampling) ----------------------------
    def _next_of(self, gpu: bool | None):
        kind = [t for t in self.tasks if gpu is None or (t in self.gpu_tasks) == gpu]
        order = self.orders[bool(gpu)] if gpu is not None else self.order
        for _ in range(2 * len(kind) + 1):
            if not order:
                if not kind:
                    return None
                order[:] = self.rng.sample(kind, len(kind))
            t = order.pop(0)
            if t not in self.active:
                return t
        return None

    def fill(self, now: float) -> list[str]:
        """Activate tasks up to n_active, each with its visits' budget clocks started now."""
        new = []
        while len(self.active) < self.n_active:
            if self.gpu_tasks:
                want = sum(t in self.gpu_tasks for t in self.active) < self.gpu_target
                t = self._next_of(want)
                t = t if t is not None else self._next_of(not want)
            else:
                t = self._next_of(None)
            if t is None:
                break
            self.n += 1
            slots = [Slot(t, i, i // self.K) for i in range(self.G)]
            visits = [Visit(v, now + float(self.budget["total_seconds"]), [s for s in slots if s.visit == v])
                      for v in range(self.V)]
            self.active[t] = Active(t, f"{self.clock()}v{self.n}", visits)
            self.visits[t in self.gpu_tasks] += 1
            new.append(t)
        return new

    def group_id(self, s: Slot) -> str:
        return f"{s.task}__{self.active[s.task].epoch}w{s.wave}"

    def free_slots(self, now: float, ok=None) -> list[tuple[Slot, tuple[int, float]]]:
        """(slot, (max_iter, max_seconds)) of the slots that may start their next experiment now: lab_runner.plan_next
        over the slot's visit (ok(task) -> False: its pool is full). A free slot whose visit has no time left, or no
        steps left and nothing running, is done (its later waves are skipped)."""
        self.fill(now)
        out = []
        for a in list(self.active.values()):
            if ok is not None and not ok(a.task):
                continue
            for v in a.visits:
                cfg = {**self.budget, "parallel": len(v.slots)}
                for s in v.slots:
                    if s.trial is not None or s.done:
                        continue
                    plan = plan_next(now, v.t_end, v.running(), v.used, sum(v.reserved.values()), cfg)
                    if plan is not None:
                        out.append((s, plan))
                    elif v.t_end - now < cfg["min_start_seconds"] or not v.running():
                        self._done(a, s)
            self._retire(a)
        return sorted(out, key=lambda sp: (sp[0].wave, sp[0].task, sp[0].index))

    def _done(self, a: Active, s: Slot) -> None:
        s.done = True
        prefix = f"{a.task}__{a.epoch}w"
        for gid in self.members:   # its later waves' registered groups: it will never run them
            if gid.startswith(prefix) and int(gid[len(prefix):]) >= s.wave and s.index not in self.members[gid]:
                self.members[gid].add(s.index)
                self.skips.append((gid, s, int(gid[len(prefix):])))

    def _retire(self, a: Active) -> None:
        for v in a.visits:
            if not v.retired and all(s.done and s.trial is None for s in v.slots):
                v.retired = True
                self.retired_visits.append((a.task, v.index, [t for s in v.slots for t in s.trials]))
        if all(v.retired for v in a.visits):
            del self.active[a.task]

    def skip(self, s: Slot) -> str:
        """The slot's next wave's group is no longer open: the slot moves on. Returns the skipped group's id."""
        gid = self.group_id(s)
        self.members.setdefault(gid, set()).add(s.index)
        s.wave += 1
        return gid

    def start(self, s: Slot, trial: str, plan: tuple[int, float]) -> dict:
        """The slot starts `trial` as its current wave's member with the experiment budget `plan`. Returns the member's
        {group, wave, slot, visit, exp_max_iter, exp_max_seconds}."""
        a = self.active[s.task]
        v = a.visits[s.visit]
        gid = self.group_id(s)
        if gid not in self.members:   # a new group: the slots already done will never run it
            self.members[gid] = set()
            for o in a.slots:
                if o.done and o.index != s.index:
                    self.members[gid].add(o.index)
                    self.skips.append((gid, o, s.wave))
        self.members[gid].add(s.index)
        s.trial = trial
        s.trials.append(trial)
        v.reserved[trial] = int(plan[0])
        self.by_trial[trial] = (s, v)
        return {"group": gid, "wave": s.wave, "slot": s.index, "visit": s.visit, "exp_max_iter": int(plan[0]),
                "exp_max_seconds": int(plan[1])}

    def ended(self, trial: str, calls: int = 0) -> Slot | None:
        """The trial ended (finished, failed, or cancelled as a straggler): its steps count against its visit's budget
        (as the lab counts them), and its slot moves on to its next wave."""
        got = self.by_trial.pop(trial, None)
        if got is None:
            return None
        s, v = got
        res = v.reserved.pop(trial, 0)
        v.used += calls if calls else min(res, 1)
        s.trial = None
        s.wave += 1
        return s

    def pop_skips(self) -> list[tuple[str, Slot, int]]:
        out, self.skips = self.skips, []
        return out

    def pop_retired(self) -> list[tuple[str, list[str]]]:
        """(task, trials of an ended visit): one selector each (dispatch.SelectorQueue)."""
        out = [(t, trials) for t, _v, trials in self.retired_visits]
        self.retired_visits = []
        return out

    def is_member(self, trial: str) -> bool:
        return trial in self.by_trial


class ServiceLink:
    """The dispatcher's calls to the experience service (stdlib urllib; retries; never raises to the main loop: a
    failure is returned as None and logged by the caller)."""

    def __init__(self, url: str, run: str, token_file: str, timeout: float = 30.0, retries: int = 3):
        self.url, self.run, self.timeout, self.retries = url.rstrip("/"), run, timeout, retries
        self._token = Path(token_file).expanduser().read_text().strip()

    def _call(self, method: str, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body).encode()
        err = None
        for i in range(self.retries):
            req = urllib.request.Request(self.url + path, data=data, method=method,
                                         headers={"Authorization": f"Bearer {self._token}",
                                                  "Content-Type": "application/json"})
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # cluster-internal: no proxy
                with opener.open(req, timeout=self.timeout) as r:
                    return json.loads(r.read() or b"null")
            except Exception as e:  # noqa: BLE001
                err = e
                code = getattr(e, "code", None)
                if code is not None and 400 <= code < 500:
                    break
                time.sleep(min(10.0, 1.0 * 2 ** i))
        raise RuntimeError(f"{method} {path}: {err}")

    def register_group(self, grp: str, task: str, size: int, opened_at: float, meta: dict):
        return self._call("POST", f"/v1/runs/{self.run}/groups",
                          {"grp": grp, "task": task, "size": size, "opened_at": opened_at, "meta": meta})

    def add_member(self, grp: str, exp: str, wave: int, slot: int, visit: int, launched_at: float,
                   state: str = "running"):
        return self._call("POST", f"/v1/runs/{self.run}/groups/{grp}/members",
                          {"exp": exp, "wave": wave, "slot": slot, "visit": visit, "launched_at": launched_at,
                           "state": state})

    def member_ended(self, exp: str, at: float, exit_code: int | None):
        return self._call("POST", f"/v1/runs/{self.run}/members/{exp}/ended", {"at": at, "exit": exit_code})

    def member_cancelled(self, exp: str, at: float):
        return self._call("POST", f"/v1/runs/{self.run}/members/{exp}/cancelled", {"at": at})

    def n_steps(self, exp: str) -> int:
        """The model calls an experiment made (its visit's step budget counts them, as the lab does)."""
        return int((self._call("GET", f"/v1/runs/{self.run}/experiences/{exp}?facts=0") or {}).get("n_steps") or 0)

    def group_actions(self) -> dict:
        return self._call("GET", f"/v1/runs/{self.run}/group_actions")


def retract_records(records_root: Path, task: str, trial: str, log=print) -> list[str]:
    """A cancelled straggler's records leave the task's lab record (src/agents/record_store.py RecordStore.retract)."""
    from src.agents.record_store import RecordStore

    try:
        gone = RecordStore(records_root).retract(task, trial)
    except Exception as e:  # noqa: BLE001 - never the dispatcher
        log(f"{trial}: record retraction FAILED: {type(e).__name__}: {e}")
        return []
    if gone:
        log(f"{trial}: straggler: retracted its record(s) {gone} from {task}'s lab record")
    return gone
