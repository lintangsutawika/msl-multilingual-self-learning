#!/bin/bash
# Qwen3.6-35B-A3B LoRA lab run on the service stack (docs/port/qwen36.md): 3 inference nodes (24 TP1 engines) + 1 trainer
# node (LoRA r16/a32, lr 1e-5 constant, shared-outer expert LoRAs + patched peft_bridge, TP2 x CP4 x EP8) + 8 CPU sandbox
# hosts. 40 rounds in flight (8 hosts x 5), K=M=4, 60 min per experiment, 600 s command cap, update batch 128,
# staleness 6, 100 steps, publish every 2 steps (merged HF export -> staggered update_weights_from_disk).
#   scripts/port/run_q36.sh start | status | stop [--drain] [--services]
# The old MILES LoRA path (merged-weight sync; this pool has no --enable-lora engines, so the default stack refuses it).
# The 35B on the default stack: scripts/port/run_labsel35_smoke.sh (LoRA lend pool). Run this one with TRAINER_KIND=miles (alias TRAINER_BACKEND=miles), e.g. TRAINER_KIND=miles scripts/port/run_q36.sh start
cd "$(dirname "$0")/../.." || exit 1
M=/groups/gai51740/aci18914wh/msl/base/hf/Qwen3.6-35B-A3B
export NAME=${NAME:-q36-lab1} POOL_SPEC=$PWD/configs/pool/msl-pool-q36-lab1.json HPCSB_FLEET_SPEC=$PWD/configs/sandboxhost/msl-fleet-q36-lab1.json
export ROUNDS_IN_FLIGHT=${ROUNDS_IN_FLIGHT:-40} LAB_K=${LAB_K:-4} LAB_M=${LAB_M:-4} LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-3600}
export LAB_EXP_MAX_ITER=${LAB_EXP_MAX_ITER:-200} TERMINAL_MAX_TIMEOUT=${TERMINAL_MAX_TIMEOUT:-600}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-128} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-128} SPOOL_MAX_STALENESS=${SPOOL_MAX_STALENESS:-6}
export NUM_ROLLOUT=${NUM_ROLLOUT:-100} SAVE_INTERVAL=${SAVE_INTERVAL:-2} KEEP_HF_EVERY=${KEEP_HF_EVERY:-20} WALLTIME=${WALLTIME:-72:00:00}
export LORA_RANK=16 LORA_ALPHA=32 LR=${LR:-1e-5} KL_COEF=0 MEGATRON_MODEL_TYPE=qwen3.6-35B-A3B_lora HF_CHECKPOINT=$M HF_BASE_DIR=$M MODEL=Qwen/Qwen3.6-35B-A3B
export TP_SIZE=2 CP_SIZE=${CP_SIZE:-4} MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-160000} SPOOL_MAX_TOKENS=${SPOOL_MAX_TOKENS:-160000}
export MISMATCH_METRICS=${MISMATCH_METRICS:-1}   # train/lp_abs_diff, train/lp_diff (one extra log-prob forward per step)
exec scripts/port/launch_lab.sh "$@"
