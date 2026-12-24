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
# Lab format v2 (docs/labsel/LAB_V2.md): LAB_PRESET=wide (default; = v1 budgets: 4 parallel, 60 min / 200 steps per
# experiment, 5 threads) | deep (2 parallel, 150 min / 500 steps, 10 threads, GPU share text for 2 experiments); any
# LAB_PARALLEL / LAB_EXP_MAX_SECONDS / LAB_EXP_MAX_ITER / LAB_THREADS set explicitly wins over the preset.
# LAB_AUTO_SUBMIT=1 (best validated file submitted for an experiment that did not submit), LAB_TIME_WARN_SECONDS=600,
# LAB_EXP_GRACE_SECONDS=300 (watchdog), LAB_ISOLATE=1 (PID namespace per experiment), LAB_KEEP_MAX_MB=2000,
# LAB_SEL_TOP_M=8, LAB_SEL_MAX_ITER=40, LAB_SEL_TAGSETS=0, LAB_TEST_KILLALL (testing: e.g. exp02).
# Agent (docs/port/README.md "Defaults and opt-outs"): DISPATCH_AGENT_KIND=external (default: the external Harbor LabAgent,
# src/agents/lab_openhands_agent.py, mode lab, from MSL_EXT_VENV) with token capture off (DISPATCH_EXT_TOKENS=off) and no
# forwarder spool (CAPTURE=0); DISPATCH_EXT_TOKENS=on / CAPTURE=1 when asked for. DISPATCH_AGENT_KIND=installed: the
# in-sandbox lab runner (the old default; CAPTURE then defaults to 1 as before).
# DRY_RUN=1: print the resolved settings and exit (no task variant, no spec files, no qsub).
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
# shellcheck source=scripts/port/lab_eval_agent.sh
. scripts/port/lab_eval_agent.sh   # AGENT_KIND, EXT_TOKENS, CAPTURE (+ checks)

case "${LAB_PRESET:-wide}" in
  wide) P_PAR=4; P_EXP_S=3600; P_ITER=200 ;;
  deep) P_PAR=2; P_EXP_S=9000; P_ITER=500 ;;
  *) echo "LAB_PRESET must be wide or deep"; exit 2 ;;
esac
PAR=${LAB_PARALLEL:-$P_PAR}; EXP_S=${LAB_EXP_MAX_SECONDS:-$P_EXP_S}; ITER=${LAB_EXP_MAX_ITER:-$P_ITER}; CMDMIN=${CMD_MINUTES:-30}
THREADS=${LAB_THREADS:-$(( 20 / PAR ))}
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "eval_lite_lab dry-run: eval $NAME, ckpt $CKPT v$VER, $RUNS runs per task"
  lab_eval_agent_print
  echo "  preset ${LAB_PRESET:-wide}: parallel $PAR, ${EXP_S}s / $ITER steps per experiment, $THREADS threads"
  echo "  POOL_TEMPLATE=${POOL_TEMPLATE:-configs/pool/msl-pool-9b-eval.json} FLEET_TEMPLATE=${FLEET_TEMPLATE:-configs/sandboxhost/msl-fleet-lite-gpu.json}"
  echo "  EVAL_WALLTIME=${EVAL_WALLTIME:-(computed from the waves)} IN_FLIGHT=${IN_FLIGHT:-all}"
  exit 0
fi
TOTAL_S=${LAB_TOTAL_SECONDS:-41400}; STEPS=${LAB_TOTAL_STEPS:-3000}; VCAP=${LAB_VALIDATE_CAP:-5}
SEL=${LAB_SELECTOR:-1}; SEL_S=${LAB_SEL_MAX_SECONDS:-900}; SEL_IT=${LAB_SEL_MAX_ITER:-40}; SEL_M=${LAB_SEL_TOP_M:-8}
AUTO=${LAB_AUTO_SUBMIT:-1}; WARN_S=${LAB_TIME_WARN_SECONDS:-600}; GRACE_S=${LAB_EXP_GRACE_SECONDS:-300}; ISO=${LAB_ISOLATE:-1}; KEEP_MB=${LAB_KEEP_MAX_MB:-2000}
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
  terminal cap $(( CMDMIN * 60 ))s, llm timeout ${LLM_TO}s (0 = 60), condenser 120, 16-char dirs, $THREADS threads per experiment, ${LAB_NUDGES:-2} not-submitted nudges per experiment
  v2 (preset ${LAB_PRESET:-wide}): auto-submit $AUTO, time warning ${WARN_S}s, watchdog grace ${GRACE_S}s, isolation $ISO, keep cap ${KEEP_MB} MB${LAB_TEST_KILLALL:+, TEST broad kill in $LAB_TEST_KILLALL}
sandboxes: fleet $SPEC/fleet.json ($HOSTS rt_HF hosts x $SLOTS, 1 GPU + 20 CPUs + 220 GB each), $INFLIGHT in flight; walltime $WALL
agent: $(lab_eval_agent_line)
EOT
cat "$SPEC/protocol.txt"

env SANDBOX=hpcsb DISPATCH_LAB=1 DISPATCH_LAB_RECORD=0 DISPATCH_LAB_SCHED=0 LAB_FINAL=best \
  DISPATCH_AGENT_KIND="$AGENT_KIND" DISPATCH_EXT_TOKENS="$EXT_TOKENS" CAPTURE="$CAPTURE" \
  DISPATCH_ENV_BUILD_MULT="${DISPATCH_ENV_BUILD_MULT:-12}" LAB_CONTINUOUS=1 LAB_SELECTOR="$SEL" LAB_SEL_MAX_SECONDS="$SEL_S" LAB_SEL_MAX_ITER="$SEL_IT" LAB_SEL_TOP_M="$SEL_M" LAB_SEL_NUDGES="${LAB_SEL_NUDGES:-2}" LAB_NUDGES="${LAB_NUDGES:-2}" LAB_PARALLEL="$PAR" LAB_TOTAL_SECONDS="$TOTAL_S" LAB_TOTAL_STEPS="$STEPS" LAB_THREADS="$THREADS" \
  LAB_AUTO_SUBMIT="$AUTO" LAB_TIME_WARN_SECONDS="$WARN_S" LAB_EXP_GRACE_SECONDS="$GRACE_S" LAB_ISOLATE="$ISO" LAB_KEEP_MAX_MB="$KEEP_MB" \
  LAB_SEL_TAGSETS="${LAB_SEL_TAGSETS:-0}" LAB_TEST_KILLALL="${LAB_TEST_KILLALL:-}" \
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
