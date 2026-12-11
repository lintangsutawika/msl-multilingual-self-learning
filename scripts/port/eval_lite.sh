#!/bin/bash
# MLE-bench Lite eval in the protocol of MLExpert (arXiv 2610.22344, Table 1): single agent per task, one H200 GPU +
# 20 CPUs + 220 GB RAM per run, 12 h, at most 3,000 agent steps, 3 runs per task, the final /workspace/predictions.csv
# graded on MLE-bench's hidden test answers (medals). Our single-agent OpenHands harness stands in for their
# (unreleased) ReAct tree-of-solutions agent. Own 1-node SGLang pool + own GPU sandbox fleet (rt_HF hosts, 8 one-GPU
# sandboxes each) + one rt_HC client job (scripts/port/eval_full_job.sh) that starts both, runs every trial and stops
# pool and fleet at the end (or 20 min before the walltime).
#
#   scripts/port/eval_lite.sh <eval name> <hf checkpoint dir | base> <weight version int> [runs per task, default 3]
#   e.g. scripts/port/eval_lite.sh lite-9b-base base 0
#        POOL_TEMPLATE=configs/pool/msl-pool-q36-eval.json scripts/port/eval_lite.sh lite-q36-base base 0
#
# Tasks: the low tier of /groups/.../msl/data/mlebench-tasks-lab (20 of Lite's 22 competitions), as a variant tree
# built by scripts/port/make_lite_tasks.py (MLE-bench's full prepared/public data, 12 h / 20 CPUs / 220 GB in
# task.toml, single-agent instruction with the limits, CUDA PyTorch in the image).
# Knobs (defaults):
#   LITE_VALIDATE=0      1 = keep the `validate` oracle (valsplit data, host grader, validate workflow in the
#                        instruction); 0 = MLExpert: no oracle, the agent validates on its own split
#   AGENT_HOURS=12       agent wall-clock budget (task.toml [agent] timeout_sec); MAX_ITERATIONS=3000 agent steps
#   LITE_AUTO_CONTINUE=1 when the agent ends its conversation early, tell it the time/steps left and continue it (same
#                        conversation; steps count across continuations); LITE_MAX_CONTINUES=50, LITE_MIN_REMAINING_S=600
#   CMD_MINUTES=30       TERMINAL_MAX_TIMEOUT / 60: longest a single command blocks (the instruction says so)
#   GPU_STACK=torch      torch = CUDA PyTorch baked into the task image (needs its prepared image: see below); none
#   IN_FLIGHT            runs at once (default all: tasks x runs); HOSTS = ceil(IN_FLIGHT / 8) rt_HF sandbox hosts
#   EVAL_TASKS=a,b       a subset of the Lite tasks;  POOL_TEMPLATE (default the 9B eval pool), FLEET_TEMPLATE
#   EVAL_WALLTIME        default: ceil(runs / in flight) x (agent hours + 1.5 h) + 1.5 h (pool start, grading, stop)
#   LLM_TIMEOUT          per-call agent timeout; default the pool template's msl.llm_timeout (else 60 s)
# Prepared image (once per variant, CPU job): python scripts/hpcsb/build_prepared.py --tasks-dir <variant dir>
# Output: /groups/gai51740/aci18914wh/msl/runs/<eval name>/trials; score: python3 ~/wbq/lab/litescore.py <eval name>
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 3 ] || { sed -n '2,29p' "$0"; exit 2; }
NAME=$1; CKPT=$2; VER=$3; RUNS=${4:-3}
export PATH=/opt/pbs/bin:$PATH
umask 022
[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad eval name $NAME"; exit 2; }
if [ "$CKPT" != base ]; then [ -f "$CKPT/config.json" ] || { echo "no HF checkpoint at $CKPT"; exit 2; }; fi
if qstat -u "$USER" -f 2>/dev/null | grep -q "Job_Name = evl-$NAME\$"; then echo "an eval job evl-$NAME is already queued/running"; exit 1; fi
RUN_DIR=/groups/gai51740/aci18914wh/msl/runs/$NAME
[ -d "$RUN_DIR/trials" ] && { echo "$RUN_DIR/trials exists: pick a new eval name"; exit 1; }

VAL=${LITE_VALIDATE:-0}; HOURS=${AGENT_HOURS:-12}; STEPS=${MAX_ITERATIONS:-3000}; CMDMIN=${CMD_MINUTES:-30}
TV=$(python3 scripts/port/make_lite_tasks.py --validate "$([ "$VAL" = 1 ] && echo on || echo off)" --agent-hours "$HOURS" \
     --max-steps "$STEPS" --cmd-minutes "$CMDMIN" --gpu-stack "${GPU_STACK:-torch}")
TASKS=$(python3 - "$TV/variant.json" "${EVAL_TASKS:-}" <<'PY'
import json, sys
ts = json.load(open(sys.argv[1]))["tasks"]; only = [t for t in sys.argv[2].split(",") if t]
bad = [t for t in only if t not in ts]
if bad: sys.exit(f"not Lite tasks: {bad}")
print(",".join(t for t in ts if not only or t in only))
PY
)
# The prepared image must exist: a trial would otherwise replay the PyTorch install (minutes, GBs) on every start.
MAIN_CHECKOUT="$(cd "$(git rev-parse --git-common-dir)/.." && pwd)"
VPY=${MSL_VENV:-$([ -x .venv/bin/python ] && echo "$PWD/.venv" || echo "$MAIN_CHECKOUT/.venv")}/bin/python
"$VPY" - "$TV" <<'PY' || { echo "build the prepared image first: qsub -P gai51740 -q R9920261300 -v RTYPE=rt_HC,TV=$TV -l select=1 -l walltime=02:00:00 scripts/port/build_lite_image.sh"; exit 1; }
import sys
from pathlib import Path
sys.path.insert(0, ".")
from src.sandbox.hpc_sandbox_env import DockerfileInfo, prepared_signature
tv = Path(sys.argv[1]); prep = Path("/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared")
sigs = {prepared_signature(DockerfileInfo(d / "environment/Dockerfile").steps, DockerfileInfo(d / "environment/Dockerfile").image)[0]
        for d in tv.iterdir() if (d / "environment/Dockerfile").is_file()}
missing = [s for s in sigs if not (prep / f"{s}.sif").is_file()]
print(f"prepared image(s) {sorted(sigs)}: {'MISSING ' + str(missing) if missing else 'ok'}")
sys.exit(1 if missing else 0)
PY
NT=$(( $(tr -cd , <<< "$TASKS" | wc -c) + 1 ))
TOTAL=$(( NT * RUNS ))
INFLIGHT=${IN_FLIGHT:-$TOTAL}; [ "$INFLIGHT" -gt "$TOTAL" ] && INFLIGHT=$TOTAL
SLOTS=8; HOSTS=${HOSTS:-$(( (INFLIGHT + SLOTS - 1) / SLOTS ))}
AGENT_S=$(python3 -c "print(int(float('$HOURS') * 3600))")
WAVES=$(( (TOTAL + INFLIGHT - 1) / INFLIGHT ))
# a trial = sandbox start + agent (AGENT_S) + verifier (<= 1 h, usually minutes): kill it 1.5 h after the agent budget
TRIAL_TO=$(( AGENT_S + 5400 ))
if [ -z "${EVAL_WALLTIME:-}" ]; then
  W=$(( WAVES * TRIAL_TO + 5400 )); EVAL_WALLTIME=$(printf '%02d:%02d:00' $(( W / 3600 )) $(( W % 3600 / 60 )))
fi
WALL=$EVAL_WALLTIME

mkdir -p "$RUN_DIR/spec" logs
SPEC=$RUN_DIR/spec
python3 - "${POOL_TEMPLATE:-configs/pool/msl-pool-9b-eval.json}" "${FLEET_TEMPLATE:-configs/sandboxhost/msl-fleet-lite-gpu.json}" \
    "$SPEC" "$NAME" "$WALL" "$HOSTS" "$SLOTS" <<'PY'
import json, sys
pt, ft, out, name, wall, hosts, slots = sys.argv[1:]
p = json.load(open(pt))
p["pool_id"] = f"msl-pool-lite-{name}"
p["spec"]["launcher"].update(walltime=wall, name_prefix="mslplite")
p["_comment"] = f"generated by scripts/port/eval_lite.sh for eval {name} from {pt}"
f = json.load(open(ft))
f.update(fleet_id=f"sbh-lite-{name}", hosts=int(hosts), slots_per_host=int(slots))
f["launcher"].update(walltime=wall, name_prefix="mslsbhlite")
f["_comment"] = f"generated by scripts/port/eval_lite.sh for eval {name} from {ft} (umask 022)"
json.dump(p, open(f"{out}/pool.json", "w"), indent=1)
json.dump(f, open(f"{out}/fleet.json", "w"), indent=1)
PY
chmod 644 "$SPEC/pool.json" "$SPEC/fleet.json"
tr , "\\n" <<< "$TASKS" > "$SPEC/tasks.txt"   # the scorer counts a task without a trial for a run as 0
echo "$RUNS" > "$SPEC/runs"
LLM_TO=${LLM_TIMEOUT:-$(python3 -c 'import json,sys; print((json.load(open(sys.argv[1])).get("msl") or {}).get("llm_timeout", 0))' "$SPEC/pool.json")}
[ "$CKPT" = base ] && CKPT_LOG="base ($(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["policy"]["path"])' "$SPEC/pool.json"))" || CKPT_LOG=$CKPT
cat > "$SPEC/protocol.txt" <<EOF
eval $NAME: $CKPT_LOG as v$VER; tasks $TV ($NT tasks) x $RUNS runs; validate oracle $([ "$VAL" = 1 ] && echo ON || echo OFF)
agent: src.rollout.openhands_agent:LiteOpenHandsSDK, MAX_ITERATIONS $STEPS, agent timeout ${AGENT_S}s, trial kill ${TRIAL_TO}s,
  auto-continue ${LITE_AUTO_CONTINUE:-1} (max ${LITE_MAX_CONTINUES:-50}, min remaining ${LITE_MIN_REMAINING_S:-600}s), condenser 120 events, terminal cap $(( CMDMIN * 60 ))s, llm timeout ${LLM_TO}s (0 = 60), max gen tokens 16384
sandboxes: fleet $SPEC/fleet.json ($HOSTS rt_HF hosts x $SLOTS, 1 GPU + 20 CPUs + 220 GB each), $INFLIGHT in flight; walltime $WALL
EOF
cat "$SPEC/protocol.txt"

env SANDBOX=hpcsb DISPATCH_AGENT=src.rollout.openhands_agent:LiteOpenHandsSDK LITE_VALIDATE="$VAL" \
  LITE_AUTO_CONTINUE="${LITE_AUTO_CONTINUE:-1}" LITE_AGENT_SECONDS="$AGENT_S" LITE_MAX_CONTINUES="${LITE_MAX_CONTINUES:-50}" \
  LITE_MIN_REMAINING_S="${LITE_MIN_REMAINING_S:-600}" DISPATCH_AGENT_ENV=LITE_AUTO_CONTINUE,LITE_AGENT_SECONDS,LITE_MAX_CONTINUES,LITE_MIN_REMAINING_S \
  LAB_DIRECTIONS="$TV/metric_directions.json" RUN_NAME="$NAME" DISPATCH_STOP_AFTER_VALIDATES=0 \
  DISPATCH_TASKS="$TASKS" DISPATCH_TASKS_DIR="$TV" SCORE_KEYS_DIR="$TV" \
  AGENT_TIMEOUT_MULTIPLIER=1 TRIAL_MAX_SECONDS="$AGENT_S" EPISODE_BUDGET=0 MAX_ITERATIONS="$STEPS" TRIAL_MAX_STEPS="$STEPS" \
  DISPATCH_TRIAL_TIMEOUT="$TRIAL_TO" DISPATCH_ROUNDS="$RUNS" DISPATCH_MAX_CONCURRENT="$INFLIGHT" DISPATCH_LAUNCH_BATCH=16 \
  LLM_TIMEOUT="$LLM_TO" CONDENSER_MAX_EVENTS=120 MAX_GEN_TOKENS=16384 TERMINAL_MAX_TIMEOUT=$(( CMDMIN * 60 )) \
  HPCSB_PLACE_TIMEOUT_S=7200 \
  POOL_SPEC="$SPEC/pool.json" HPCSB_FLEET_SPEC="$SPEC/fleet.json" EVAL_CKPT="$CKPT" EVAL_VER="$VER" EVAL_WALLTIME="$WALL" \
  qsub -N "evl-$NAME" -j oe -o logs/ -P gai51740 -q R9920261300 -V -v RTYPE=rt_HC -l select=1 -l walltime="$WALL" \
  scripts/port/eval_full_job.sh
