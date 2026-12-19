"""A minimal platoon credit harness: one experience's segments -> platoon's CreditGroup -> an estimator's assign /
settle, through platoon's own runtime (credit.runtime.assign_credit, the timeout and error rules a run applies).

Rows are built by platoon's converter (trajectory_to_data, via src.platoon_spool.workflow.segment_data: one segment =
one datum), loaded with the converter's trajectory reward 0, as ExperienceWorkflow will hand them over; the member is
platoon's own (credit/crediting.py member_rollout). Used by the parity replay (scripts/port/parity_est.py) and tests.
"""
from __future__ import annotations

from .config import LabConfig
from .spool import aligned, segments, seq_len


class StatsRecorder:
    """The group's stats sink (platoon's DeferredStats shape: scalar(**kw))."""

    def __init__(self):
        self.calls: list[dict] = []

    def scalar(self, **kw) -> None:
        self.calls.append({k: float(v) for k, v in kw.items()})


def trainable_segments(calls: list[dict], cfg: LabConfig) -> list[list[dict]]:
    """An experience's rows as the workflow keeps them: aligned segments of at most SPOOL_MAX_TOKENS (staleness is
    platoon's per-datum filter, after credit)."""
    return [s for s in segments(calls) if aligned(s) and seq_len(s) <= cfg.max_tokens]


def collection_result(segs: list[list[dict]], cfg: LabConfig, current_version: int, task: str = "",
                      exp_id: str = "", reward: float = 0.0):
    """platoon's TrajectoryCollectionResult of these segments (datums, own_versions, datum_calls in segment order)."""
    from platoon.utils.tinker_data_processing import TrajectoryCollectionResult
    from src.platoon_spool.workflow import segment_data, segment_version

    datums, own, calls = [], [], []
    for seg in segs:
        r = segment_data(seg, reward, segment_version(seg, cfg, current_version), task_id=task, trajectory_id=exp_id,
                         version_of=cfg.eff_version)
        datums += r.datums
        own += r.own_versions
        calls += r.datum_calls
    return TrajectoryCollectionResult(datums=datums, task_reward=reward, trajectory_stats=[], root_rewards_dict={},
                                      own_versions=tuple(own), datum_calls=tuple(calls))


def credit_group(exp_id: str, label: str | None, result, entry: str = "lab", stats=None):
    """The CreditGroup platoon's GroupRolloutWorkflow builds for a one-member group (crediting._credit_group's shape):
    task_id = the experience id, label = its task."""
    from platoon.train.credit.api import CreditGroup
    from platoon.train.policy.spec import MAIN
    from platoon.train.workflow.crediting import member_rollout

    return CreditGroup(task_id=exp_id, label=label, entry=entry, settings=None,
                       members=[member_rollout(0, result, MAIN, tagged=False)], policies={}, versions={},
                       stats=stats if stats is not None else StatsRecorder())


async def credit(estimator, group, settle: bool = True):
    """assign through platoon's runtime (its timeout and error rules), then settle as the run files the group.
    Returns the Credit, or the ScoringFailed that failed the group alone."""
    from platoon.train.credit.api import ScoringFailed
    from platoon.train.credit.runtime import assign_credit

    try:
        c = await assign_credit(estimator, group)
    except ScoringFailed as exc:
        return exc
    if settle and callable(getattr(estimator, "settle", None)):
        estimator.settle(group)
    return c
