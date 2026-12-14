#!/bin/bash
# 9B lab run 2 on the service stack, with everything learned since lab run 1: soft no-validate penalty (-0.1, spool
# default), lab call cap 200, 600 s command cap, lab_template prompt (time paragraph), option-3 reward, copy guard,
# per-experiment credit, auto-stop. 3 inference nodes (24 engines) + 1 trainer node + 8 CPU hosts x 5 rounds.
#   scripts/port/run_lab2.sh start | status | stop [--drain] [--services]
cd "$(dirname "$0")/../.." || exit 1
export NAME=${NAME:-lab2} POOL_SPEC=$PWD/configs/pool/msl-pool-lab2.json HPCSB_FLEET_SPEC=$PWD/configs/sandboxhost/msl-fleet-lab2.json
export ROUNDS_IN_FLIGHT=${ROUNDS_IN_FLIGHT:-40} LAB_K=${LAB_K:-4} LAB_M=${LAB_M:-4} LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-3600}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-128} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-128} SPOOL_MAX_STALENESS=${SPOOL_MAX_STALENESS:-6}
export NUM_ROLLOUT=${NUM_ROLLOUT:-100} SAVE_INTERVAL=${SAVE_INTERVAL:-2} KEEP_HF_EVERY=${KEEP_HF_EVERY:-10} LR=${LR:-2e-6} WALLTIME=${WALLTIME:-72:00:00}
exec scripts/port/launch_lab.sh "$@"
