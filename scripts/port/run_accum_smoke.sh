#!/bin/bash
# Smoke of the accumulating lab (scripts/port/run_accum.sh at toy scale): 1 pool node, 1 fleet host, 2 small tasks
# with 2 rounds in flight (so tasks repeat, sequentially and concurrently), K=2 x P=2, 15-min experiments, batch 16,
# 2 training steps. Auto-stop stops pool, fleet and client when the trainer ends.
#   scripts/port/run_accum_smoke.sh start | status | stop [--services]
cd "$(dirname "$0")/../.." || exit 1
export NAME=${NAME:-accum-smoke} POOL_SPEC=$PWD/configs/pool/msl-pool-accum-smoke.json HPCSB_FLEET_SPEC=$PWD/configs/sandboxhost/msl-fleet-accum-smoke.json
export DISPATCH_TASKS=${DISPATCH_TASKS:-playground-series-s3e12,titanic} ROUNDS_IN_FLIGHT=${ROUNDS_IN_FLIGHT:-2}
export LAB_K=${LAB_K:-2} LAB_PHASES=${LAB_PHASES:-2} LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-900} LAB_EXP_MAX_ITER=${LAB_EXP_MAX_ITER:-60}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-16} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-16} NUM_ROLLOUT=${NUM_ROLLOUT:-2}
export SAVE_INTERVAL=${SAVE_INTERVAL:-1} WALLTIME=${WALLTIME:-06:00:00} AGENT_TIMEOUT_MULTIPLIER=${AGENT_TIMEOUT_MULTIPLIER:-1}
export WANDB_EXP_NAME=${WANDB_EXP_NAME:-9b-accum-smoke}
exec scripts/port/run_accum.sh "$@"
