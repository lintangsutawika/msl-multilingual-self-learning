#!/bin/bash
# Qwen3.6-35B-A3B LoRA on the service stack (docs/port/qwen36.md): q36 pool (1 node, 8 TP1 engines) + 1 trainer node
# (LoRA rank 16, TP2 x CP4 x EP8, patched bridge export) + the q36 fleet (4 x 5).
# Smoke defaults: 16 rounds in flight, K=M=2, 10-min phases, batch 16, 3 steps, every step published, and
# SPOOL_MAX_STALENESS=0, so each step trains only on calls of the weights it starts from: train/lp_abs_diff of every
# step is then the pure trainer-vs-sampler gap (the check for the expert-LoRA export).
# Weight sync: merged HF export (MILES --save-hf) + update_weights_from_disk, the existing pool path. A LoRA pool spec
# (configs/pool/msl-pool-q36-lora.json) switches to adapter hot-loading (MILES_SAVE_HF= empty: adapter-only publish).
#   scripts/port/run_q36_smoke.sh start | status | stop [--drain] [--services]
# The old MILES LoRA path (merged-weight sync; this pool has no --enable-lora engines, so the default stack refuses it).
# The 35B on the default stack: scripts/port/run_labsel35_smoke.sh (LoRA lend pool). Run this one with TRAINER_KIND=miles (alias TRAINER_BACKEND=miles), e.g. TRAINER_KIND=miles scripts/port/run_q36_smoke.sh start
cd "$(dirname "$0")/../.." || exit 1
M=/groups/gai51740/aci18914wh/msl/base/hf/Qwen3.6-35B-A3B
export NAME=${NAME:-q36-smoke} POOL_SPEC=${POOL_SPEC:-$PWD/configs/pool/msl-pool-q36.json} HPCSB_FLEET_SPEC=${HPCSB_FLEET_SPEC:-$PWD/configs/sandboxhost/msl-fleet-q36.json}
export ROUNDS_IN_FLIGHT=${ROUNDS_IN_FLIGHT:-16} LAB_K=${LAB_K:-2} LAB_M=${LAB_M:-2} LAB_EXP_MAX_ITER=${LAB_EXP_MAX_ITER:-30} LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-600}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-16} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-16} SPOOL_MAX_STALENESS=${SPOOL_MAX_STALENESS:-0}
export NUM_ROLLOUT=${NUM_ROLLOUT:-3} SAVE_INTERVAL=${SAVE_INTERVAL:-1} KEEP_CKPT=${KEEP_CKPT:-2} KEEP_HF=${KEEP_HF:-2} WALLTIME=${WALLTIME:-12:00:00} ATTEMPTS=${ATTEMPTS:-1}
export LORA_RANK=${LORA_RANK:-16} LORA_ALPHA=${LORA_ALPHA:-32} MEGATRON_MODEL_TYPE=qwen3.6-35B-A3B_lora HF_CHECKPOINT=$M HF_BASE_DIR=$M MODEL=Qwen/Qwen3.6-35B-A3B
export KL_COEF=0 LR=${LR:-1e-5} TP_SIZE=${TP_SIZE:-2} CP_SIZE=${CP_SIZE:-4} MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-160000} SPOOL_MAX_TOKENS=${SPOOL_MAX_TOKENS:-160000} MISMATCH_METRICS=${MISMATCH_METRICS:-1}
export WANDB_MODE=${WANDB_MODE:-disabled}
if python3 -c 'import json,sys; sys.exit(0 if (json.load(open(sys.argv[1])).get("msl") or {}).get("lora") else 1)' "$POOL_SPEC"; then
  export MILES_SAVE_HF=   # adapter only (publisher.py publishes hf/step_N = the PEFT adapter)
fi
exec scripts/port/launch_lab.sh "$@"
