#!/bin/bash
# Qwen3.6-35B-A3B LoRA lab run 3 = the 9B lab3 recipe (scripts/port/run_lab3.sh, branch port/exp-isolation) on the
# 35B LoRA stack of scripts/port/run_q36.sh (branch port/qwen36; docs/port/qwen36.md):
#   lab3: SPOOL_LAB_ADV_CENTER=batch, LAB_REQUIRE_HYPOTHESIS=1, experiment isolation (16-char folder codes),
#         novelty R+0.05*N if R >= phase-1 mean - 0.02, update batch 128, staleness 6, 100 steps, 40 rounds in flight
#         (8 CPU hosts x 5), K=M=4, 60 min per experiment, 600 s command cap, 200 calls per experiment, one W&B run
#         across trainer restarts (<run dir>/wandb_run_id, WANDB_EXP_NAME).
#   35B:  LoRA r16/a32 (shared-outer expert LoRAs, patched peft_bridge), TP2 x CP4 x EP8, KL 0, merged HF export ->
#         update_weights_from_disk, model-card sampling as pool request defaults; LR 5e-6 (q36-lab1 at 1e-5 was too
#         high: phase-1 reward declined, grad_norm ~100). 3 inference nodes (24 TP1 engines) + 1 trainer node.
#   scripts/port/run_q36lab3.sh start | status | stop [--drain] [--services] | restart-trainer
# Smoke: scripts/port/run_q36lab3_smoke.sh (same settings, small pool/fleet/batches).
# The old MILES LoRA path (merged-weight sync; this pool has no --enable-lora engines, so the default stack refuses it).
# The 35B on the default stack: scripts/port/run_labsel35_smoke.sh (LoRA lend pool). Run this one with TRAINER_KIND=miles (alias TRAINER_BACKEND=miles), e.g. TRAINER_KIND=miles scripts/port/run_q36lab3.sh start
cd "$(dirname "$0")/../.." || exit 1
M=/groups/gai51740/aci18914wh/msl/base/hf/Qwen3.6-35B-A3B
export NAME=${NAME:-q36-lab3} POOL_SPEC=${POOL_SPEC:-$PWD/configs/pool/msl-pool-q36-lab3.json} HPCSB_FLEET_SPEC=${HPCSB_FLEET_SPEC:-$PWD/configs/sandboxhost/msl-fleet-q36-lab3.json}
export ROUNDS_IN_FLIGHT=${ROUNDS_IN_FLIGHT:-40} LAB_K=${LAB_K:-4} LAB_M=${LAB_M:-4} LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-3600}
export LAB_EXP_MAX_ITER=${LAB_EXP_MAX_ITER:-200} TERMINAL_MAX_TIMEOUT=${TERMINAL_MAX_TIMEOUT:-600}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-128} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-128} SPOOL_MAX_STALENESS=${SPOOL_MAX_STALENESS:-6}
export NUM_ROLLOUT=${NUM_ROLLOUT:-100} SAVE_INTERVAL=${SAVE_INTERVAL:-2} KEEP_HF_EVERY=${KEEP_HF_EVERY:-20} LR=${LR:-5e-6} WALLTIME=${WALLTIME:-72:00:00}
export SPOOL_LAB_NOVELTY_LAMBDA=${SPOOL_LAB_NOVELTY_LAMBDA:-0.05} SPOOL_LAB_NOVELTY_DELTA=${SPOOL_LAB_NOVELTY_DELTA:-0.02}
export WANDB_EXP_NAME=${WANDB_EXP_NAME:-35b-q36-lab3-lora-lr5e-6-center-hyp-novelty}  # one W&B run across trainer restarts
export LLM_TIMEOUT=${LLM_TIMEOUT:-300}  # agent-side per-call timeout (default 60 s): smoke max call 64 s; under full load longer calls get retried from scratch
export SPOOL_LAB_ADV_CENTER=${SPOOL_LAB_ADV_CENTER:-batch} LAB_REQUIRE_HYPOTHESIS=${LAB_REQUIRE_HYPOTHESIS:-1} LAB_DIR_CODE_LEN=${LAB_DIR_CODE_LEN:-16}
export LORA_RANK=16 LORA_ALPHA=32 KL_COEF=0 MEGATRON_MODEL_TYPE=qwen3.6-35B-A3B_lora HF_CHECKPOINT=$M HF_BASE_DIR=$M MODEL=Qwen/Qwen3.6-35B-A3B
export TP_SIZE=2 CP_SIZE=${CP_SIZE:-4} MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-160000} SPOOL_MAX_TOKENS=${SPOOL_MAX_TOKENS:-160000}
export MISMATCH_METRICS=${MISMATCH_METRICS:-1}   # train/lp_abs_diff, train/lp_diff (one extra log-prob forward per step)
exec scripts/port/launch_lab.sh "$@"
