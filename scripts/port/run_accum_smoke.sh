#!/bin/bash
# Smoke of the asynchronous accumulating lab (scripts/port/run_accum.sh at toy scale): 1 pool node, 1 fleet host x 8
# sandboxes, 2 small tasks with 4 experiments in flight each (staggered 225 s), 15-min experiments, batch 16, 2 training
# steps, short peer timeout (300 s) so the fallback path runs. AUTO_STOP=0 by default: stop with
#   NAME=accum-smoke3 scripts/port/run_accum_smoke.sh stop --services
cd "$(dirname "$0")/../.." || exit 1
export NAME=${NAME:-accum-smoke3} POOL_SPEC=$PWD/configs/pool/msl-pool-accum-smoke.json HPCSB_FLEET_SPEC=$PWD/configs/sandboxhost/msl-fleet-accum-smoke.json
export DISPATCH_TASKS=${DISPATCH_TASKS:-playground-series-s3e12,titanic} LAB_INFLIGHT=${LAB_INFLIGHT:-8} LAB_PER_TASK=${LAB_PER_TASK:-4}
export LAB_TASK_QUOTA=${LAB_TASK_QUOTA:-1000} LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-900} LAB_EXP_MAX_ITER=${LAB_EXP_MAX_ITER:-60}
export SPOOL_LAB_PEER_TIMEOUT=${SPOOL_LAB_PEER_TIMEOUT:-300}
[ "${LAB_VALIDATE:-on}" = off ] && export SPOOL_LAB_REWARD_SPLIT=${SPOOL_LAB_REWARD_SPLIT:-test}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-16} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-16} NUM_ROLLOUT=${NUM_ROLLOUT:-2}
export SAVE_INTERVAL=${SAVE_INTERVAL:-1} WALLTIME=${WALLTIME:-06:00:00} AUTO_STOP=${AUTO_STOP:-0}
export WANDB_EXP_NAME=${WANDB_EXP_NAME:-9b-accum-async-smoke}
# The toy task playground-series-s3e12 is on the saturated list: keep it in smokes (DISPATCH_EXCLUDE_SATURATED=0).
export DISPATCH_EXCLUDE_SATURATED=${DISPATCH_EXCLUDE_SATURATED:-0}
exec scripts/port/run_accum.sh "$@"
