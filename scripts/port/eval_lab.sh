#!/bin/bash
# Lab-format eval on the 8 MLE-bench tasks: the model serves lab rounds exactly as in training (K experiments, then M
# follow-ups with the experiments record, template prompt), and each round's FINAL submission is the best-validated
# submission across its experiments (lab_runner.choose_final), copied to /workspace/predictions.csv and graded by the
# task's verifier on the held-out test rows like any MLE-bench run. Scores: the usual terminal rank score
# (~/wbq/summary2.py on runs/<EVAL_NAME>/trials). Uses an already running pool + fleet (scripts/port/pool.sh,
# scripts/sandbox_fleet.sh); one checkpoint at a time, because the pool serves one set of weights.
#
#   scripts/port/eval_lab.sh <eval name> <hf checkpoint dir | base> <weight version int> [rounds per task, default 4]
#   e.g. scripts/port/eval_lab.sh labeval-base base 0 4
#        scripts/port/eval_lab.sh labeval-lab1-s39 /groups/.../runs/trainer-lab1/hf/step_39 40 4
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME=$1; CKPT=$2; VER=$3; ROUNDS=${4:-4}
: "${POOL_SPEC:?POOL_SPEC=<pool.json>}" "${HPCSB_FLEET_SPEC:?HPCSB_FLEET_SPEC=<fleet.json>}"
export PATH=/opt/pbs/bin:$PATH
T=harbor_tasks/mlebench-low-split
TASKS=${EVAL_TASKS:-denoising-dirty-documents,leaf-classification,nomad2018-predict-transparent-conductors,plant-pathology-2020-fgvc7,random-acts-of-pizza,spooky-author-identification,tabular-playground-series-dec-2021,tabular-playground-series-may-2022}
D=${DIRECTIONS:-/groups/gai51740/aci18914wh/msl/base/metric_directions_run14.json}
[ "$CKPT" = base ] && CKPT=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['policy']['path'])" "$POOL_SPEC")
echo "$(date) $NAME: loading $CKPT as v$VER"
POOL_SPEC="$POOL_SPEC" bash scripts/port/pool.sh load "$CKPT" "$VER" --no-stagger
env SANDBOX=hpcsb DISPATCH_LAB=1 LAB_FINAL=best LAB_K="${LAB_K:-4}" LAB_M="${LAB_M:-4}" \
  LAB_EXP_MAX_ITER="${LAB_EXP_MAX_ITER:-100}" LAB_EXP_MAX_SECONDS="${LAB_EXP_MAX_SECONDS:-3600}" LAB_MEMORY_MB="${LAB_MEMORY_MB:-65536}" \
  LAB_DIRECTIONS="$D" RUN_NAME="$NAME" DISPATCH_STOP_AFTER_VALIDATES=0 DISPATCH_TASKS="$TASKS" DISPATCH_TASKS_DIR="$T" SCORE_KEYS_DIR="$T" \
  AGENT_TIMEOUT_MULTIPLIER="${AGENT_TIMEOUT_MULTIPLIER:-2}" TRIAL_MAX_SECONDS="${TRIAL_MAX_SECONDS:-18000}" EPISODE_BUDGET=0 MAX_ITERATIONS=500 TRIAL_MAX_STEPS=500 \
  DISPATCH_TRIAL_TIMEOUT="${DISPATCH_TRIAL_TIMEOUT:-21600}" DISPATCH_ROUNDS="$ROUNDS" DISPATCH_MAX_CONCURRENT="${ROUNDS_IN_FLIGHT:-32}" DISPATCH_LAUNCH_BATCH=16 \
  CONDENSER_MAX_EVENTS=120 MAX_GEN_TOKENS=16384 TERMINAL_MAX_TIMEOUT="${TERMINAL_MAX_TIMEOUT:-600}" \
  POOL_SPEC="$POOL_SPEC" HPCSB_FLEET_SPEC="$HPCSB_FLEET_SPEC" \
  qsub -N "$NAME" -j oe -o logs/ -P gai51740 -q R9920261300 -V -v RTYPE=rt_HC -l select=1 -l walltime=${EVAL_WALLTIME:-12:00:00} scripts/port/rollout_client.sh
