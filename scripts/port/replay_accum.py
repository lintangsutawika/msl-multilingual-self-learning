"""Offline replay of SPOOL_REWARD=lab_accum on a rollout run's finished rounds (no trainer, nothing written there).

    python scripts/port/replay_accum.py <rollout run dir> [SPOOL_INCLUDE prefixes, comma-separated] [--json out.json]

Prints the spool's per-experiment line (task, t, R, test score or reason, case, peers' t, advantage) and a summary.
SPOOL_NOW=<unix time> replays as of that time (peer timeout); SPOOL_INCLUDE subsets keep memory small on big runs.
Rewards are the task verifier's (grade.json); runs graded before the verifier wrote them (accum1, labsel smokes) are
replayed with SPOOL_REWARD_BACKFILL=verifier (default here): the verifier's own mapping from the stored raw scores.
"""
import contextlib, importlib, io, json, os, re, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
G = "/groups/gai51740/aci18914wh/msl"
run = Path(sys.argv[1])
inc = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else ""
tmp = tempfile.mkdtemp()
T = os.environ.get("TASKS", f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle-accum/tasks")
os.environ.update(SPOOL_DIR=str(run / "spool"), SPOOL_TRIALS_DIR=str(run / "trials"), SPOOL_REWARD="lab_accum",
                  SPOOL_STATE=f"{tmp}/consumed.json", SPOOL_TASKS_DIR=T, SCORE_KEYS_DIR=T, SPOOL_INCLUDE=inc,
                  METRIC_DIRECTIONS=os.environ.get("METRIC_DIRECTIONS", f"{G}/base/metric_directions_dojo_v2.json"),
                  SPOOL_REWARD_BACKFILL=os.environ.get("SPOOL_REWARD_BACKFILL", "verifier"),
                  SPOOL_SEG_INDEX=os.environ.get("SPOOL_SEG_INDEX", f"{tmp}/seg_index.jsonl"),
                  SPOOL_LAB_FIXED=f"{tmp}/fixed.json")
sys.path.insert(0, str(REPO))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    sr = importlib.import_module("src.trainer.spool_rollout")
    out = sr._lab_accum_eligible(set(), 0)
lines = [l for l in buf.getvalue().splitlines() if "accum " in l]
print("\n".join(lines))
exps = [l for l in lines if "accum exp " in l]
print(f"\n{len(exps)} trainable experiment(s), {len(lines) - len(exps)} skipped; {len(out)} training segments, "
      f"advantage sum {sum(a for _, a in out):+.4f}, mean {sum(a for _, a in out) / max(1, len(out)):+.4f}")
if "--json" in sys.argv:
    json.dump({"lines": lines, "segments": len(out)}, open(sys.argv[sys.argv.index("--json") + 1], "w"))
