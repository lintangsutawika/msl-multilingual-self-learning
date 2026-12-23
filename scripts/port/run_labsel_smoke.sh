#!/bin/bash
# Smoke of labsel (scripts/port/run_labsel.sh at toy scale; docs/labsel/DESIGN.md): 1 pool node, 1 fleet host x 8
# sandboxes, 2 small tasks, 8 experiments in flight (4 per task), LAB_TASK_QUOTA=3 so tasks retire after 3 experiments
# and a selector trial runs per visit (from the 2nd visit on: it needs >= 2 submitted records), 10-min experiments,
# 10-min selectors, batch 16, 2 training steps, short peer timeout. AUTO_STOP=0 by default: stop with
#   NAME=labsel-smoke1 scripts/port/run_labsel_smoke.sh stop --services
cd "$(dirname "$0")/../.." || exit 1
# Default stack (as run_labsel.sh): the single-key pool (msl-pool-labsel-smoke-plat.json), its node lent to the
# miles-tinker Trainer (1 pool node + 1 Trainer node = 2 rt_HF), the external LabAgent, the experience service and the
# run config configs/runs/labsel-smoke.yaml (3 steps x 8 experiences, as E2). One CPU sandbox fleet (LAB_MIXED=0: the
# mixed-pool smoke is run_labsel_mixed_smoke.sh). Opt-out: TRAINER_KIND=miles (alias TRAINER_BACKEND=miles) (msl-pool-labsel-smoke.json, the
# MILES trainer, 2 steps x batch 16 from the environment below).
export NAME=${NAME:-labsel-smoke1} POOL_SPEC=${POOL_SPEC:-$PWD/configs/pool/msl-pool-labsel-smoke$([ "${TRAINER_KIND:-${TRAINER_BACKEND:-platoon}}" = platoon ] && echo -plat).json}
export HPCSB_FLEET_SPEC=${HPCSB_FLEET_SPEC:-$PWD/configs/sandboxhost/msl-fleet-labsel-smoke.json} LAB_MIXED=${LAB_MIXED:-0}
export RUN_CONFIG=${RUN_CONFIG:-$PWD/configs/runs/labsel-smoke.yaml}
export DISPATCH_TASKS=${DISPATCH_TASKS:-playground-series-s3e12,titanic} LAB_INFLIGHT=${LAB_INFLIGHT:-8} LAB_PER_TASK=${LAB_PER_TASK:-4}
export LAB_TASK_QUOTA=${LAB_TASK_QUOTA:-3} LAB_TASK_GAP=${LAB_TASK_GAP:-30} LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-600} LAB_EXP_MAX_ITER=${LAB_EXP_MAX_ITER:-40}
export LAB_SEL_MAX_SECONDS=${LAB_SEL_MAX_SECONDS:-600} LAB_SEL_MAX_ITER=${LAB_SEL_MAX_ITER:-25}
export SPOOL_LAB_PEER_TIMEOUT=${SPOOL_LAB_PEER_TIMEOUT:-300}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-16} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-16} NUM_ROLLOUT=${NUM_ROLLOUT:-2}
export SAVE_INTERVAL=${SAVE_INTERVAL:-1} WALLTIME=${WALLTIME:-06:00:00} AUTO_STOP=${AUTO_STOP:-0}
export WANDB_EXP_NAME=${WANDB_EXP_NAME:-9b-labsel-smoke}
# The toy task playground-series-s3e12 is on the saturated list: keep it in smokes (DISPATCH_EXCLUDE_SATURATED=0).
export DISPATCH_EXCLUDE_SATURATED=${DISPATCH_EXCLUDE_SATURATED:-0}
exec scripts/port/run_labsel.sh "$@"
