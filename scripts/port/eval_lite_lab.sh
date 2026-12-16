#!/bin/bash
# MLE-bench Lite, LAB format (formerly "accum format", eval_lite_accum.sh; the lab we train: src/rollout/lab_runner.py LAB_CONTINUOUS=1), at MLExpert's
# per-task resources: one sandbox per task run with 1 H200 + 20 CPUs + 220 GB for ~12 h holding one continuous lab:
# up to LAB_PARALLEL experiments at a time share the sandbox; each is one fresh conversation that reads the record
# (`experiments list/show/tags`: every experiment finished earlier in this run), may `validate` (cap LAB_VALIDATE_CAP)
# and submits once; whenever one ends the next starts, until LAB_TOTAL_SECONDS or the LAB_TOTAL_STEPS budget (3,000 agent
# steps per run, as MLExpert) runs out. The record starts empty (DISPATCH_LAB_RECORD=0). Final answer: the submitted
# record with the best validation score -> /workspace/predictions.csv, graded on MLE-bench's hidden test answers.
# `validate` is ON (the lab's record needs it): a protocol difference to MLExpert. Own 1-node pool + own GPU fleet
# (rt_HF, 8 one-GPU sandboxes per host) + one rt_HC client (scripts/port/eval_full_job.sh).
#
#   scripts/port/eval_lite_lab.sh <eval name> <hf checkpoint dir | base> <weight version int> [runs per task, default 3]
#   e.g. scripts/port/eval_lite_lab.sh litelab-9b-base base 0
#        POOL_TEMPLATE=configs/pool/msl-pool-q36-eval.json IN_FLIGHT=32 scripts/port/eval_lite_lab.sh litelab-q36-base base 0
#
# Knobs (defaults, = accum training unless noted): LAB_PARALLEL=4, LAB_EXP_MAX_SECONDS=3600, LAB_EXP_MAX_ITER=200,
# LAB_TOTAL_SECONDS=41400 (11.5 h of experiments + final selection within 12 h), LAB_TOTAL_STEPS=3000,
# LAB_VALIDATE_CAP=5, LAB_MIN_FIELD_CHARS=20, CMD_MINUTES=30 (eval: GPU training; training uses 10),
# LAB_SELECTOR=1 (labsel, docs/labsel/DESIGN.md: at the end of the run a selector nominates the final answer among the
# top LAB_SEL_TOP_M=5 submitted records, with LAB_SEL_MAX_SECONDS=900 / LAB_SEL_MAX_ITER=25 reserved from the run's
# budgets; the best-validation pick is graded too, grade.json "bestval"; 0 = the old best-by-validation final),
# IN_FLIGHT (default all), HOSTS = ceil(IN_FLIGHT / 8); EVAL_TASKS, POOL_TEMPLATE, FLEET_TEMPLATE, EVAL_WALLTIME, LLM_TIMEOUT.
# Score: python3 ~/wbq/lab/litescore.py <eval name>   (LAB_SELECTOR=1: one row for the selector's final answer, one for
# the best-validation pick, "[bestval]")
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 3 ] || { sed -n '2,20p' "$0"; exit 2; }
NAME=$1; CKPT=$2; VER=$3; RUNS=${4:-3}
export PATH=/opt/pbs/bin:$PATH
umask 022
[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad eval name $NAME"; exit 2; }
if [ "$CKPT" != base ]; then [ -f "$CKPT/config.json" ] || { echo "no HF checkpoint at $CKPT"; exit 2; }; fi
if qstat -u "$USER" -f 2>/dev/null | grep -q "Job_Name = evlb-$NAME\$"; then echo "an eval job evlb-$NAME is already queued/running"; exit 1; fi
RUN_DIR=/groups/gai51740/aci18914wh/msl/runs/$NAME
[ -d "$RUN_DIR/trials" ] && { echo "$RUN_DIR/trials exists: pick a new eval name"; exit 1; }

PAR=${LAB_PARALLEL:-4}; EXP_S=${LAB_EXP_MAX_SECONDS:-3600}; ITER=${LAB_EXP_MAX_ITER:-200}; CMDMIN=${CMD_MINUTES:-30}
TOTAL_S=${LAB_TOTAL_SECONDS:-41400}; STEPS=${LAB_TOTAL_STEPS:-3000}; VCAP=${LAB_VALIDATE_CAP:-5}
SEL=${LAB_SELECTOR:-1}; SEL_S=${LAB_SEL_MAX_SECONDS:-900}; SEL_IT=${LAB_SEL_MAX_ITER:-25}; SEL_M=${LAB_SEL_TOP_M:-5}
TV=$(python3 scripts/port/make_lite_tasks.py --lab-format --parallel "$PAR" --max-steps "$ITER" --cmd-minutes "$CMDMIN" --gpu-stack "${GPU_STACK:-torch}" \
     $([ "$SEL" = 1 ] && echo --selector))
TASKS=$(python3 - "$TV/variant.json" "${EVAL_TASKS:-}" <<'PY'
import json, sys
ts = json.load(open(sys.argv[1]))["tasks"]; only = [t for t in sys.argv[2].split(",") if t]
bad = [t for t in only if t not in ts]
if bad: sys.exit(f"not Lite tasks: {bad}")
print(",".join(t for t in ts if not only or t in only))
PY
)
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
TASK_S=$(python3 -c "import json,sys,tomllib; print(int(tomllib.load(open(sys.argv[1]+'/$(cut -d, -f1 <<< "$TASKS")/task.toml','rb'))['agent']['timeout_sec']))" "$TV" 2>/dev/null || echo 43200)
# harbor agent timeout = the continuous lab + a command cap overrun + 30 min for setup / final selection
AGENT_S=$(( TOTAL_S + CMDMIN * 60 + 1800 ))
MULT=$(python3 -c "print(round($AGENT_S / $TASK_S, 4))")
WAVES=$(( (TOTAL + INFLIGHT - 1) / INFLIGHT ))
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
p["pool_id"] = f"msl-pool-litelab-{name}"
p["spec"]["launcher"].update(walltime=wall, name_prefix="mslplb")
p["_comment"] = f"generated by scripts/port/eval_lite_lab.sh for eval {name} from {pt}"
f = json.load(open(ft))
f.update(fleet_id=f"sbh-litelab-{name}", hosts=int(hosts), slots_per_host=int(slots))
f["launcher"].update(walltime=wall, name_prefix="mslsbhlb")
f["_comment"] = f"generated by scripts/port/eval_lite_lab.sh for eval {name} from {ft} (umask 022)"
json.dump(p, open(f"{out}/pool.json", "w"), indent=1)
json.dump(f, open(f"{out}/fleet.json", "w"), indent=1)
PY
chmod 644 "$SPEC/pool.json" "$SPEC/fleet.json"
tr , "\\n" <<< "$TASKS" > "$SPEC/tasks.txt"
echo "$RUNS" > "$SPEC/runs"
LLM_TO=${LLM_TIMEOUT:-$(python3 -c 'import json,sys; print((json.load(open(sys.argv[1])).get("msl") or {}).get("llm_timeout", 0))' "$SPEC/pool.json")}
[ "$CKPT" = base ] && CKPT_LOG="base ($(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["policy"]["path"])' "$SPEC/pool.json"))" || CKPT_LOG=$CKPT
cat > "$SPEC/protocol.txt" <<EOT
eval $NAME (lab format): $CKPT_LOG as v$VER; tasks $TV ($NT tasks) x $RUNS runs; validate ON (cap $VCAP), record starts empty
continuous lab: up to $PAR experiments at once sharing the sandbox (1 GPU), ${EXP_S}s / $ITER steps per experiment, ${TOTAL_S}s and
  $STEPS steps per run; final = $([ "$SEL" = 1 ] && echo "the selector's nominee among the top $SEL_M submitted records (${SEL_S}s / $SEL_IT steps reserved from the run's budgets; fallback and grade.json bestval = best by validation score)" || echo "best submitted record by validation score"); harbor agent timeout ${AGENT_S}s (x$MULT), trial kill ${TRIAL_TO}s
  terminal cap $(( CMDMIN * 60 ))s, llm timeout ${LLM_TO}s (0 = 60), condenser 120, 16-char dirs, $(( 20 / PAR )) threads per experiment, ${LAB_NUDGES:-2} not-submitted nudges per experiment
sandboxes: fleet $SPEC/fleet.json ($HOSTS rt_HF hosts x $SLOTS, 1 GPU + 20 CPUs + 220 GB each), $INFLIGHT in flight; walltime $WALL
EOT
cat "$SPEC/protocol.txt"

env SANDBOX=hpcsb DISPATCH_LAB=1 DISPATCH_LAB_RECORD=0 DISPATCH_LAB_SCHED=0 LAB_FINAL=best \
  DISPATCH_ENV_BUILD_MULT="${DISPATCH_ENV_BUILD_MULT:-12}" LAB_CONTINUOUS=1 LAB_SELECTOR="$SEL" LAB_SEL_MAX_SECONDS="$SEL_S" LAB_SEL_MAX_ITER="$SEL_IT" LAB_SEL_TOP_M="$SEL_M" LAB_SEL_NUDGES="${LAB_SEL_NUDGES:-2}" LAB_NUDGES="${LAB_NUDGES:-2}" LAB_PARALLEL="$PAR" LAB_TOTAL_SECONDS="$TOTAL_S" LAB_TOTAL_STEPS="$STEPS" LAB_THREADS=$(( 20 / PAR )) \
  LAB_EXP_MAX_ITER="$ITER" LAB_EXP_MAX_SECONDS="$EXP_S" LAB_MEMORY_MB=225280 LAB_VALIDATE=on LAB_VALIDATE_CAP="$VCAP" \
  LAB_MIN_FIELD_CHARS="${LAB_MIN_FIELD_CHARS:-20}" LAB_DIR_CODE_LEN="${LAB_DIR_CODE_LEN:-16}" \
  LAB_DIRECTIONS="$TV/metric_directions.json" RUN_NAME="$NAME" DISPATCH_STOP_AFTER_VALIDATES=0 \
  DISPATCH_TASKS="$TASKS" DISPATCH_TASKS_DIR="$TV" SCORE_KEYS_DIR="$TV" \
  AGENT_TIMEOUT_MULTIPLIER="$MULT" TRIAL_MAX_SECONDS="$AGENT_S" EPISODE_BUDGET=0 MAX_ITERATIONS="$STEPS" TRIAL_MAX_STEPS=0 \
  DISPATCH_TRIAL_TIMEOUT="$TRIAL_TO" DISPATCH_ROUNDS="$RUNS" DISPATCH_MAX_CONCURRENT="$INFLIGHT" DISPATCH_LAUNCH_BATCH=16 \
  LLM_TIMEOUT="$LLM_TO" CONDENSER_MAX_EVENTS=120 MAX_GEN_TOKENS=16384 TERMINAL_MAX_TIMEOUT=$(( CMDMIN * 60 )) \
  HPCSB_PLACE_TIMEOUT_S=7200 \
  POOL_SPEC="$SPEC/pool.json" HPCSB_FLEET_SPEC="$SPEC/fleet.json" EVAL_CKPT="$CKPT" EVAL_VER="$VER" EVAL_WALLTIME="$WALL" \
  qsub -N "evlb-$NAME" -j oe -o logs/ -P gai51740 -q R9920261300 -V -v RTYPE=rt_HC -l select=1 -l walltime="$WALL" \
  scripts/port/eval_full_job.sh
