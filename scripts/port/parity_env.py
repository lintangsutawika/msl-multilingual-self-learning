"""The trainer environment of the offline parity replays (parity_spool.py: today's paths; parity_est.py: the platoon
credit estimator), so both read the run with the same settings. accum1 = as run (scripts/port/run_accum.sh,
2026-12-12); labsel = the labsel / accum2 settings (scripts/port/run_labsel.sh: alpha 0.5, topk 5, normalized,
window = max_staleness 6, selector on)."""
import os
from pathlib import Path

TASKS = "/groups/gai51740/aci18914wh/msl/data/mle-dojo-harbor-tasks-v2-nokaggle-accum/tasks"
DIRECTIONS = "/groups/gai51740/aci18914wh/msl/base/metric_directions_dojo_v2.json"
SATURATED = "/groups/gai51740/aci18914wh/msl/base/saturated_tasks_dojo_accum.json"


def parity_env(config: str, run: Path, tmp: Path, tasks: str = TASKS, directions: str = DIRECTIONS,
               saturated: str = SATURATED, new: bool = True) -> dict:
    env = dict(SPOOL_DIR=str(run / "spool"), SPOOL_TRIALS_DIR=str(run / "trials"), SPOOL_REWARD="lab_accum",
               SPOOL_STATE=f"{tmp}/consumed.json", SPOOL_OWN_SCORES=f"{tmp}/own_scores.json", SPOOL_TASKS_DIR=tasks,
               SCORE_KEYS_DIR=tasks, METRIC_DIRECTIONS=directions, SPOOL_SATURATED=f"@{saturated}",
               SPOOL_LAB_FIXED=f"{tmp}/fixed.json", SPOOL_SEG_INDEX=f"{tmp}/seg_index.jsonl",
               SPOOL_MAX_STALENESS="6", SPOOL_LAB_MIN_PEERS="2", SPOOL_LAB_PEER_TIMEOUT="10800",
               SPOOL_LAB_FRONTIER_BONUS="0", SPOOL_LAB_NOVAL_R="-0.1", LAB_VALIDATE="on",
               SPOOL_LAB_REWARD_SPLIT="val", SPOOL_LAB_ADV_CENTER="none", SPOOL_LAB_NOVELTY_LAMBDA="0",
               SPOOL_LAB_AUTO_SUBMIT_R_FACTOR="1.0")
    if config == "accum1":
        env.update(SPOOL_LAB_WINDOW="4", SPOOL_LAB_ALPHA="0")
    elif config == "labsel":
        env.update(SPOOL_LAB_WINDOW="", SPOOL_LAB_ALPHA="0.5", SPOOL_LAB_FRONTIER_REF="topk", SPOOL_LAB_FRONTIER_K="5",
                   SPOOL_LAB_NORMALIZE="1", SPOOL_LAB_SELECTOR="1", SPOOL_SEL_WEIGHT="1", SPOOL_SEL_NONOM_A="-0.1")
    else:
        raise ValueError(config)
    if new:
        env["SPOOL_REWARD_BACKFILL"] = "verifier"
    return env


def apply_env(env: dict) -> None:
    """Replace this process's SPOOL_* / LAB_* settings by env's."""
    for k in list(os.environ):
        if k.startswith(("SPOOL_", "LAB_")):
            del os.environ[k]
    os.environ.update(env)
