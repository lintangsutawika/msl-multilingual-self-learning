"""Task groups on the dispatcher (dispatch.group_size G > 1; docs/agents/EXPERIENCE_AND_CREDIT.md §3.11).

Continuous visits with position-based waves:
  - an active task runs G SLOTS: ceil(G / K) concurrent lab visits of K parallel experiments each (K = the lab preset's
    parallelism, deep: 2), all sharing the task's lab record store (appends are locked);
  - each slot runs its experiments one after another: when one ends, the slot starts its next at once (it reads the
    shared record, as today). Slots are not synchronized;
  - GROUP n of the task's visit = the n-th experiment of each of its G slots (a WAVE): groups overlap in time, with
    no barrier between waves. The group's id is registered with the experience service when its first member starts,
    and every member joins it with its wave / slot / visit indices;
  - the service closes groups (m of G finished, all ended, or the hard cap) and names the stragglers; the dispatcher
    cancels each straggler's trial (SIGTERM: Harbor stops the sandbox), retracts any record it wrote into the task's
    record store, acknowledges the cancel, and the slot moves on to its next wave. A slot reaching a wave whose group
    is no longer open skips it (registered as a skipped member);
  - after waves_per_visit waves a slot is done; once all of a visit's slots are done, its selector runs (one per visit,
    as today: its own single-member unit); once all of the task's slots are done, the next task takes its place.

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


@dataclass
class Slot:
    task: str
    index: int          # 0 .. G-1 within the task's visit set
    visit: int          # index // K
    wave: int = 0       # the next wave this slot runs (0-based)
    trial: str | None = None
    done: bool = False
    trials: list[str] = field(default_factory=list)


@dataclass
class Active:
    task: str
    epoch: str          # the visit set's id part (unique per activation)
    slots: list[Slot]
    visits_done: set = field(default_factory=set)


class GroupScheduler:
    def __init__(self, tasks, inflight: int, group_size: int, visit_parallel: int, waves: int, rng=random,
                 gpu_tasks=(), gpu_frac=None, clock=None):
        if group_size < 2:
            raise ValueError("GroupScheduler is for group_size >= 2 (G = 1 keeps the LabScheduler)")
        self.tasks, self.G, self.K, self.waves, self.rng = list(tasks), group_size, max(1, visit_parallel), waves, rng
        self.V = math.ceil(self.G / self.K)
        self.n_active = max(1, min(len(self.tasks), inflight // self.G))
        self.active: dict[str, Active] = {}
        self.order: list[str] = []
        self.gpu_tasks = {t for t in gpu_tasks if t in set(self.tasks)} if gpu_frac is not None else set()
        self.gpu_target = round(gpu_frac * self.n_active) if self.gpu_tasks else 0
        self.orders: dict[bool, list[str]] = {True: [], False: []}
        self.visits = {True: 0, False: 0}
        self.retired_visits: list[tuple[str, int, list[str]]] = []   # (task, visit, its trials): selectors
        self.by_trial: dict[str, Slot] = {}
        self.n = 0
        self.clock = clock or (lambda: datetime.now().strftime("%m%d%H%M%S"))

    # ---- the active set (as the LabScheduler's: shuffled passes, GPU-pool oversampling) ----------------------------
    def _next_of(self, gpu: bool | None):
        kind = [t for t in self.tasks if gpu is None or (t in self.gpu_tasks) == gpu]
        key = bool(gpu)
        orders = self.orders if gpu is not None else {False: self.order}
        for _ in range(2 * len(kind) + 1):
            if not orders[key]:
                if not kind:
                    return None
                orders[key][:] = self.rng.sample(kind, len(kind))
            t = orders[key].pop(0)
            if t not in self.active:
                return t
        return None

    def fill(self) -> list[str]:
        """Activate tasks up to n_active. Returns the newly active tasks."""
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
            self.active[t] = Active(t, f"{self.clock()}v{self.n}",
                                    [Slot(t, i, i // self.K) for i in range(self.G)])
            self.visits[t in self.gpu_tasks] += 1
            new.append(t)
        return new

    def group_id(self, s: Slot) -> str:
        return f"{s.task}__{self.active[s.task].epoch}w{s.wave}"

    def free_slots(self, ok=None) -> list[Slot]:
        """Slots that may start their next experiment now (ok(task) -> False: its pool is full)."""
        self.fill()
        out = []
        for a in self.active.values():
            if ok is not None and not ok(a.task):
                continue
            out += [s for s in a.slots if s.trial is None and not s.done]
        # the least advanced waves first: the oldest open groups fill before new ones open
        return sorted(out, key=lambda s: (s.wave, s.task, s.index))

    def skip(self, s: Slot) -> str:
        """The slot's next wave's group is no longer open: the slot moves on. Returns the skipped group's id."""
        gid = self.group_id(s)
        self._advance(s)
        return gid

    def start(self, s: Slot, trial: str) -> dict:
        """The slot starts `trial` as its current wave's member. Returns the member's {group, wave, slot, visit}."""
        s.trial = trial
        s.trials.append(trial)
        self.by_trial[trial] = s
        return {"group": self.group_id(s), "wave": s.wave, "slot": s.index, "visit": s.visit}

    def ended(self, trial: str) -> Slot | None:
        """The trial ended (finished, failed, or cancelled as a straggler): its slot moves on to its next wave."""
        s = self.by_trial.pop(trial, None)
        if s is None:
            return None
        s.trial = None
        self._advance(s)
        return s

    def _advance(self, s: Slot) -> None:
        s.wave += 1
        if s.wave >= self.waves:
            s.done = True
        a = self.active.get(s.task)
        if a is None:
            return
        for v in range(self.V):
            vs = [x for x in a.slots if x.visit == v]
            if v not in a.visits_done and all(x.done and x.trial is None for x in vs):
                a.visits_done.add(v)
                self.retired_visits.append((s.task, v, [t for x in vs for t in x.trials]))
        if all(x.done and x.trial is None for x in a.slots):
            del self.active[s.task]

    def pop_retired(self) -> list[tuple[str, list[str]]]:
        """(task, trials of a finished visit): one selector each (dispatch.SelectorQueue)."""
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
