#!/bin/bash
# LEGACY (lab3 phase format, K then M experiments per round; renamed from eval_lite_lab.sh on 2026-12-13). The current
# lab-format eval is scripts/port/eval_lite_lab_phase.sh (the continuous accumulating lab + selector). Kept working with its
# own ids so the two never collide: job evlp-<name>, pool msl-pool-litelabphase-<name>, fleet sbh-litelabphase-<name>.
# MLE-bench Lite, LAB (phase) format, at MLExpert's per-task resources (the lab counterpart of scripts/port/eval_lite.sh):
# one sandbox per task run with 1 H200 + 20 CPUs + 220 GB for ~12 h, holding one lab round (src/rollout/lab_runner.py):
# K experiments in parallel (phase 1), then M follow-ups that read the record (phase 2), all sharing the sandbox's GPU;
# each experiment capped at LAB_EXP_MAX_ITER calls (K+M experiments x 375 = 3,000 steps per run). The round's final
# submission is the best re-validated record -> /workspace/predictions.csv (LAB_FINAL=best, as in eval_full.sh), graded
# on MLE-bench's hidden test answers. `validate` is ON (the lab's record needs it): a protocol difference to MLExpert.
# Own 1-node pool + own GPU fleet (rt_HF, 8 one-GPU sandboxes per host) + one rt_HC client (scripts/port/eval_full_job.sh).
#
#   scripts/port/eval_lite_lab_phase.sh <eval name> <hf checkpoint dir | base> <weight version int> [runs per task, default 3]
#   e.g. scripts/port/eval_lite_lab_phase.sh litelabphase-9b-base base 0
#        POOL_TEMPLATE=configs/pool/msl-pool-q36-eval.json scripts/port/eval_lite_lab_phase.sh litelabphase-q36-base base 0
#
# Knobs (defaults): LAB_K=4 LAB_M=4; PHASE_SECONDS=19800 (5.5 h per phase: 2 phases + 30-min command cap + setup and
# final re-validation fit 12 h; harbor's agent timeout is 12.5 h so the final selection is never cut);
# LAB_EXP_MAX_ITER=375; CMD_MINUTES=30; LAB_REQUIRE_HYPOTHESIS=1 LAB_DIR_CODE_LEN=16 (lab3 isolation);
# IN_FLIGHT (default all), HOSTS = ceil(IN_FLIGHT / 8); EVAL_TASKS, POOL_TEMPLATE, FLEET_TEMPLATE, EVAL_WALLTIME, LLM_TIMEOUT.
# Score: python3 ~/wbq/lab/litescore.py <eval name>   (Table 1 columns; ~/wbq/lab/fullscore.py also works: p1 R)
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 3 ] || { sed -n '2,20p' "$0"; exit 2; }
NAME=$1; CKPT=$2; VER=$3; RUNS=${4:-3}
export PATH=/opt/pbs/bin:$PATH
umask 022
[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad eval name $NAME"; exit 2; }
if [ "$CKPT" != base ]; then [ -f "$CKPT/config.json" ] || { echo "no HF checkpoint at $CKPT"; exit 2; }; fi
if qstat -u "$USER" -f 2>/dev/null | grep -q "Job_Name = evlp-$NAME\$"; then echo "an eval job evlp-$NAME is already queued/running"; exit 1; fi
RUN_DIR=/groups/gai51740/aci18914wh/msl/runs/$NAME
[ -d "$RUN_DIR/trials" ] && { echo "$RUN_DIR/trials exists: pick a new eval name"; exit 1; }

K=${LAB_K:-4}; M=${LAB_M:-4}; PHASE=${PHASE_SECONDS:-19800}; ITER=${LAB_EXP_MAX_ITER:-375}; CMDMIN=${CMD_MINUTES:-30}
TV=$(python3 scripts/port/make_lite_tasks.py --lab-phase --max-steps "$ITER" --cmd-minutes "$CMDMIN" --gpu-stack "${GPU_STACK:-torch}")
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
# harbor agent timeout = the two phases + command cap overrun + 30 min for setup / final re-validation
AGENT_S=$(( 2 * (PHASE + CMDMIN * 60) + 1800 ))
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
p["pool_id"] = f"msl-pool-litelabphase-{name}"
p["spec"]["launcher"].update(walltime=wall, name_prefix="mslpll")
p["_comment"] = f"generated by scripts/port/eval_lite_lab_phase.sh for eval {name} from {pt}"
f = json.load(open(ft))
f.update(fleet_id=f"sbh-litelabphase-{name}", hosts=int(hosts), slots_per_host=int(slots))
f["launcher"].update(walltime=wall, name_prefix="mslsbhll")
f["_comment"] = f"generated by scripts/port/eval_lite_lab_phase.sh for eval {name} from {ft} (umask 022)"
json.dump(p, open(f"{out}/pool.json", "w"), indent=1)
json.dump(f, open(f"{out}/fleet.json", "w"), indent=1)
PY
chmod 644 "$SPEC/pool.json" "$SPEC/fleet.json"
tr , "\\n" <<< "$TASKS" > "$SPEC/tasks.txt"
echo "$RUNS" > "$SPEC/runs"
LLM_TO=${LLM_TIMEOUT:-$(python3 -c 'import json,sys; print((json.load(open(sys.argv[1])).get("msl") or {}).get("llm_timeout", 0))' "$SPEC/pool.json")}
[ "$CKPT" = base ] && CKPT_LOG="base ($(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["policy"]["path"])' "$SPEC/pool.json"))" || CKPT_LOG=$CKPT
cat > "$SPEC/protocol.txt" <<EOT
eval $NAME (lab format): $CKPT_LOG as v$VER; tasks $TV ($NT tasks) x $RUNS runs; validate ON (lab record)
lab round: K=$K then M=$M experiments (parallel within a phase, one shared GPU), ${PHASE}s per phase, $ITER calls per experiment
  ($(( (K + M) * ITER )) per run), final = best re-validated record; harbor agent timeout ${AGENT_S}s (x$MULT), trial kill ${TRIAL_TO}s
  terminal cap $(( CMDMIN * 60 ))s, llm timeout ${LLM_TO}s (0 = 60), condenser 120, hypothesis required, 16-char dirs
sandboxes: fleet $SPEC/fleet.json ($HOSTS rt_HF hosts x $SLOTS, 1 GPU + 20 CPUs + 220 GB each), $INFLIGHT in flight; walltime $WALL
EOT
cat "$SPEC/protocol.txt"

env SANDBOX=hpcsb DISPATCH_LAB=1 LAB_FINAL=best LAB_K="$K" LAB_M="$M" \
  LAB_EXP_MAX_ITER="$ITER" LAB_EXP_MAX_SECONDS="$PHASE" LAB_MEMORY_MB=225280 \
  LAB_REQUIRE_HYPOTHESIS="${LAB_REQUIRE_HYPOTHESIS:-1}" LAB_DIR_CODE_LEN="${LAB_DIR_CODE_LEN:-16}" \
  LAB_DIRECTIONS="$TV/metric_directions.json" RUN_NAME="$NAME" DISPATCH_STOP_AFTER_VALIDATES=0 \
  DISPATCH_TASKS="$TASKS" DISPATCH_TASKS_DIR="$TV" SCORE_KEYS_DIR="$TV" \
  AGENT_TIMEOUT_MULTIPLIER="$MULT" TRIAL_MAX_SECONDS="$AGENT_S" EPISODE_BUDGET=0 MAX_ITERATIONS=500 TRIAL_MAX_STEPS=500 \
  DISPATCH_TRIAL_TIMEOUT="$TRIAL_TO" DISPATCH_ROUNDS="$RUNS" DISPATCH_MAX_CONCURRENT="$INFLIGHT" DISPATCH_LAUNCH_BATCH=16 \
  LLM_TIMEOUT="$LLM_TO" CONDENSER_MAX_EVENTS=120 MAX_GEN_TOKENS=16384 TERMINAL_MAX_TIMEOUT=$(( CMDMIN * 60 )) \
  HPCSB_PLACE_TIMEOUT_S=7200 \
  POOL_SPEC="$SPEC/pool.json" HPCSB_FLEET_SPEC="$SPEC/fleet.json" EVAL_CKPT="$CKPT" EVAL_VER="$VER" EVAL_WALLTIME="$WALL" \
  qsub -N "evlp-$NAME" -j oe -o logs/ -P gai51740 -q R9920261300 -V -v RTYPE=rt_HC -l select=1 -l walltime="$WALL" \
  scripts/port/eval_full_job.sh
