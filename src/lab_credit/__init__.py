"""lab_credit: MSL's trainer-side credit layer for the accumulating lab (SPOOL_REWARD=lab_accum), without miles or
platoon imports.

    config.LabConfig     settings (from the SPOOL_* environment)
    spool                spool records -> segments; the cached incremental scan (SpoolScan); consumed state
    rewards              the task verifier's rewards (grade.json / private.json); backfill for replays of old runs
    credit               pure functions: experiment facts + copy guard, peer / frontier / alpha / normalization,
                         selector advantage
    engine.LabCredit     eligibility over a run's files (peers / timeout, staleness, freezing in accum_fixed.json),
                         log lines and batch metrics

Rewards are owned by the task (its verifier writes them, src/rollout/accum_verifier/grade_experiments.py); this
package computes advantages only. Adapters: src/trainer/spool_rollout.py (MILES Samples) and
src/platoon_spool/workflow.py (platoon / Tinker datums).
"""
from .config import LabConfig
from .engine import LabCredit

__all__ = ["LabConfig", "LabCredit"]
