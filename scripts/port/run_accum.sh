#!/bin/bash
# 9B accumulating-lab run 1 (docs/accum/DESIGN.md): one record per experiment via `experiments submit`, a persistent
# per-task record (runs/rollout-$NAME/records/<task>), R = test-split percentile of each experiment's submitted file
# (SPOOL_REWARD=lab_accum), leave-one-out advantage within each phase, every phase trained, no batch centring, no
# novelty. Budget as lab3: 60-min experiments, 200 calls, 600 s commands, K=4 x P=2, 40 rounds in flight, 3 inference
# nodes + 1 trainer node + 8 CPU hosts x 5 rounds. Full FT of Qwen3.5-9B, lr 2e-6, batch 128, 100 steps, staleness 6.
#   scripts/port/run_accum.sh start | status | stop [--drain] [--services] | restart-trainer
cd "$(dirname "$0")/../.." || exit 1
export NAME=${NAME:-accum1} POOL_SPEC=${POOL_SPEC:-$PWD/configs/pool/msl-pool-accum1.json} HPCSB_FLEET_SPEC=${HPCSB_FLEET_SPEC:-$PWD/configs/sandboxhost/msl-fleet-accum1.json}
# Task copies whose verifier also grades every experiment's submission on the test split (scripts/port/make_accum_tasks.py).
export TASKS=${TASKS:-/groups/gai51740/aci18914wh/msl/data/mle-dojo-harbor-tasks-v2-nokaggle-accum/tasks}
export ROUNDS_IN_FLIGHT=${ROUNDS_IN_FLIGHT:-40} LAB_K=${LAB_K:-4} LAB_PHASES=${LAB_PHASES:-2}
export LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-3600} LAB_EXP_MAX_ITER=${LAB_EXP_MAX_ITER:-200} TERMINAL_MAX_TIMEOUT=${TERMINAL_MAX_TIMEOUT:-600}
export LAB_MIN_FIELD_CHARS=${LAB_MIN_FIELD_CHARS:-20} LAB_VALIDATE_CAP=${LAB_VALIDATE_CAP:-0} LAB_DIR_CODE_LEN=${LAB_DIR_CODE_LEN:-16}
export LAB_KEEP_MAX_MB=${LAB_KEEP_MAX_MB:-200} LAB_CODE_MAX_MB=${LAB_CODE_MAX_MB:-10} DISPATCH_LAB_RECORD=${DISPATCH_LAB_RECORD:-1}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-128} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-128} SPOOL_MAX_STALENESS=${SPOOL_MAX_STALENESS:-6}
export NUM_ROLLOUT=${NUM_ROLLOUT:-100} SAVE_INTERVAL=${SAVE_INTERVAL:-2} KEEP_HF_EVERY=${KEEP_HF_EVERY:-10} LR=${LR:-2e-6} WALLTIME=${WALLTIME:-72:00:00}
export SPOOL_REWARD=lab_accum SPOOL_LAB_ADV_CENTER=${SPOOL_LAB_ADV_CENTER:-none} SPOOL_LAB_NOVELTY_LAMBDA=${SPOOL_LAB_NOVELTY_LAMBDA:-0}
export SPOOL_LAB_FRONTIER_BONUS=${SPOOL_LAB_FRONTIER_BONUS:-0} SPOOL_LAB_NOVAL_R=${SPOOL_LAB_NOVAL_R:--0.1}
export WANDB_EXP_NAME=${WANDB_EXP_NAME:-9b-accum1-lr2e-6-submit-testreward-loo}  # one W&B run across trainer restarts
exec scripts/port/launch_lab.sh "$@"
