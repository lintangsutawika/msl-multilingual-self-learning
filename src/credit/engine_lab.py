"""credit: src.credit.engine_lab:EngineLabCredit -- today's lab credit (src/lab_credit engine over the run's trial dirs)
as a platoon estimator, for the experience path until the PeerSource-based LabCredit estimator (port/labcredit-est)
lands. Same advantages as TrialWorkflow's claims: the experiment's A from LabCredit.eligible() at assign time (frozen
at the first credit, as fix() did at the first claim), a selector's A_sel.

credit_options: lab_env (a JSON of the trainer's SPOOL_* / LAB_* settings; SPOOL_SOURCE trials), state_dir (scratch for
the engine's scan index; never the run dir). The service's lab_peers ready policy hands out only decided experiments;
an experiment the engine has not decided (or whose segments are all stale) is credited 0 and counted
(credit/engine/undecided)."""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class EngineLabOptions:
    lab_env: str
    state_dir: str = "/tmp/engine-lab-credit"
    cache_s: float = 20.0


class EngineLabCredit:
    needs_agents = False
    options_schema = EngineLabOptions
    assign_timeout_seconds = 900.0

    def __init__(self, setup: Any = None, options: EngineLabOptions | dict | None = None):
        from src.lab_credit import LabConfig, LabCredit

        o = options if isinstance(options, EngineLabOptions) else EngineLabOptions(**(options or {}))
        self.setup, self.options = setup, o
        env = json.loads(Path(o.lab_env).read_text())
        Path(o.state_dir).mkdir(parents=True, exist_ok=True)
        env.update(SPOOL_STATE=f"{o.state_dir}/consumed.json", SPOOL_LAB_FIXED=f"{o.state_dir}/fixed.json",
                   SPOOL_SEG_INDEX=f"{o.state_dir}/seg_index.jsonl", SPOOL_SOURCE=env.get("SPOOL_SOURCE", "trials"))
        self.lab = LabCredit(LabConfig.from_env(env), log=lambda m: print(f"[engine-lab] {m}", flush=True))
        self.lab.fixed = {}
        self._cache: tuple[float, int, dict] | None = None
        self._lock = asyncio.Lock()

    def _table(self, step: int) -> dict[str, float]:
        now = time.time()
        if self._cache and self._cache[1] == step and now - self._cache[0] < self.options.cache_s:
            return self._cache[2]
        table: dict[str, float] = {}
        for seg, a in self.lab.eligible(set(), step, now=now):
            table.setdefault(self.lab.seg_trial.get(seg[0]["id"], ""), a)
        self._cache = (now, step, table)
        return table

    async def assign(self, group) -> None:
        exp = group.task_id
        step = max(group.versions.values()) if group.versions else 0
        if exp in self.lab.fixed:
            a = self.lab.fixed[exp][0]
        else:
            a = None
            for i in range(7):  # the dispatcher writes lab_index just after the trial: wait for it briefly
                async with self._lock:
                    if i:
                        self._cache = None
                    table = await asyncio.to_thread(self._table, step)
                a = table.get(exp)
                if a is not None:
                    break
                await asyncio.sleep(10)
        if a is None:
            group.stats.scalar(**{"credit/engine/undecided": 1.0})
            a = 0.0
        else:
            group.stats.scalar(**{"credit/engine/undecided": 0.0, "credit/engine/A": float(a)})
        self._pending = getattr(self, "_pending", {})
        self._pending[exp] = a
        for sample in group.samples():
            sample.set_advantage(float(a))

    def settle(self, group) -> None:
        a = getattr(self, "_pending", {}).pop(group.task_id, None)
        if a is not None and group.task_id not in self.lab.fixed:
            self.lab.fixed[group.task_id] = (a, "engine", [])

    def state(self) -> dict:
        return {"fixed": {k: list(v) for k, v in self.lab.fixed.items()}}

    def load_state(self, state: dict) -> None:
        self.lab.fixed = {k: tuple(v) for k, v in (state.get("fixed") or {}).items()}
