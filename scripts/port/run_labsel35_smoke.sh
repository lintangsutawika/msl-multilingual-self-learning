#!/bin/bash
# 35B (Qwen3.6-35B-A3B) LoRA labsel smoke on the default stack (docs/port/lora-lending.md): the LoRA lend pool
# (configs/pool/msl-pool-q36-lend.json: 1 rt_HF x 8 TP1 LoRA engines, lent to the trainer engine, which runs the
# miles-tinker msl-lora tree in disk-lora mode, TP2 x EP8, r16/a32) + 1 Trainer node = 2 rt_HF; run config
# configs/runs/labsel-35b-smoke.yaml (3 steps x 8 experiences, lr 1e-5, KL 0). Everything else as run_labsel_smoke.sh.
# The trainer algorithm needs the Qwen3.6 tokenizer in the HF cache (~/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B).
#   NAME=defaults-smoke35 scripts/port/run_labsel35_smoke.sh dry-run | start | up <stage> | status | stop --services
cd "$(dirname "$0")/../.." || exit 1
export NAME=${NAME:-defaults-smoke35} POOL_SPEC=${POOL_SPEC:-$PWD/configs/pool/msl-pool-q36-lend.json}
export RUN_CONFIG=${RUN_CONFIG:-$PWD/configs/runs/labsel-35b-smoke.yaml} WANDB_EXP_NAME=${WANDB_EXP_NAME:-35b-labsel-smoke}
export HPCSB_FLEET_SPEC=${HPCSB_FLEET_SPEC:-$PWD/configs/sandboxhost/msl-fleet-labsel-smoke35.json}   # own fleet: runs beside a 9B smoke
export LLM_TIMEOUT=${LLM_TIMEOUT:-300}   # agent-side per-call timeout for the 35B's long thinking calls (as q36lab3)
exec scripts/port/run_labsel_smoke.sh "$@"
