"""platoon's required environment components for SpoolWorkflow, which needs none of them: the draws are claims on the
spool's ready segments (src/platoon_spool/workflow.py), not tasks platoon runs."""
from __future__ import annotations


def rows(config, split, n: int = 1_000_000, **_):
    """Placeholder task ids: one per draw (platoon cycles them; the workflow ignores them)."""
    return [f"spool-{i}" for i in range(int(n))]


def task(task_id: str):
    from platoon.task import Task
    return Task(goal="msl spool segment", id=task_id)


async def rollout(task, config):
    raise RuntimeError("SpoolWorkflow builds its datums from the spool; platoon never runs a rollout for it")
