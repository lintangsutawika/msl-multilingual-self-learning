#!/bin/bash
# Full lab run 1 on the service stack: 3 inference nodes (24 engines) + 1 trainer node + 8 CPU sandbox hosts.
# 40 rounds in flight (8 hosts x 5), K=M=4, 60 min per experiment, update batch 128, staleness 6 (a round spans ~3 steps).
#   scripts/port/run_lab1.sh start | status | stop [--drain] [--services]
cd "$(dirname "$0")/../.." || exit 1
export NAME=${NAME:-lab1} POOL_SPEC=$PWD/configs/pool/msl-pool-lab1.json HPCSB_FLEET_SPEC=$PWD/configs/sandboxhost/msl-fleet-lab1.json
export ROUNDS_IN_FLIGHT=${ROUNDS_IN_FLIGHT:-40} LAB_K=${LAB_K:-4} LAB_M=${LAB_M:-4} LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-3600}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-128} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-128} SPOOL_MAX_STALENESS=${SPOOL_MAX_STALENESS:-6}
export NUM_ROLLOUT=${NUM_ROLLOUT:-40} SAVE_INTERVAL=${SAVE_INTERVAL:-2} WALLTIME=${WALLTIME:-72:00:00}
exec scripts/port/launch_lab.sh "$@"
