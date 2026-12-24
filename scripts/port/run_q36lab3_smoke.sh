#!/bin/bash
# Smoke test of scripts/port/run_q36lab3.sh: same recipe, 1 pool node + 1 trainer node + 2 CPU hosts x 5,
# 10 rounds in flight, K=M=2, 15-min experiments, update batch 16, 2 steps, every step saved and published.
#   scripts/port/run_q36lab3_smoke.sh start | status | stop [--drain] [--services] | restart-trainer
# The old MILES LoRA path (merged-weight sync; this pool has no --enable-lora engines, so the default stack refuses it).
# The 35B on the default stack: scripts/port/run_labsel35_smoke.sh (LoRA lend pool). Run this one with TRAINER_KIND=miles (alias TRAINER_BACKEND=miles), e.g. TRAINER_KIND=miles scripts/port/run_q36lab3_smoke.sh start
cd "$(dirname "$0")/../.." || exit 1
export NAME=${NAME:-q36-lab3-smoke} POOL_SPEC=${POOL_SPEC:-$PWD/configs/pool/msl-pool-q36-lab3-smoke.json} HPCSB_FLEET_SPEC=${HPCSB_FLEET_SPEC:-$PWD/configs/sandboxhost/msl-fleet-q36-lab3-smoke.json}
export ROUNDS_IN_FLIGHT=${ROUNDS_IN_FLIGHT:-10} LAB_K=${LAB_K:-2} LAB_M=${LAB_M:-2} LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-900}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-16} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-16} NUM_ROLLOUT=${NUM_ROLLOUT:-2} SAVE_INTERVAL=${SAVE_INTERVAL:-1}
export KEEP_CKPT=${KEEP_CKPT:-2} KEEP_HF=${KEEP_HF:-2} WALLTIME=${WALLTIME:-10:00:00} ATTEMPTS=${ATTEMPTS:-1}
export WANDB_EXP_NAME=${WANDB_EXP_NAME:-35b-q36-lab3-smoke}
exec scripts/port/run_q36lab3.sh "$@"
