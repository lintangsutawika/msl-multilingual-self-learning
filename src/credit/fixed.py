"""credit: src.credit.fixed:FixedCredit -- each experience's rows get a given advantage (E0's byte-equality replays:
"the same advantages" as the reference path; smokes). Options: advantages (exp -> A) or advantages_file (JSON of that),
default (A of an experience not listed; None: the group fails loudly)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class FixedOptions:
    advantages: dict[str, float] = field(default_factory=dict)
    advantages_file: str | None = None
    default: float | None = None


class FixedCredit:
    needs_agents = False
    options_schema = FixedOptions
    assign_timeout_seconds = 60.0

    def __init__(self, setup: Any = None, options: FixedOptions | dict | None = None):
        o = options if isinstance(options, FixedOptions) else FixedOptions(**(options or {}))
        self.setup, self.options = setup, o
        self.table = dict(o.advantages)
        if o.advantages_file:
            self.table.update(json.loads(Path(o.advantages_file).read_text()))

    async def assign(self, group) -> None:
        members = list(getattr(group, "members", None) or [])
        if members and any(getattr(getattr(m, "result", None), "experience_group", None) for m in members):
            for m in members:   # a task group unit: each member's experience its own advantage
                exp = getattr(m.result, "experience_id", None) or group.task_id
                a = self.table.get(exp, self.options.default)
                if a is None:
                    raise KeyError(f"no advantage for {exp}")
                for sample in m.samples:
                    sample.set_advantage(float(a))
            return
        a = self.table.get(group.task_id, self.options.default)
        if a is None:
            raise KeyError(f"no advantage for {group.task_id}")
        for sample in group.samples():
            sample.set_advantage(float(a))
