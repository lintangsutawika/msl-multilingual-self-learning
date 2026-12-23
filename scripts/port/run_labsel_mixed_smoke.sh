#!/bin/bash
# Smoke of labsel with mixed GPU/CPU sandboxes (scripts/port/run_labsel.sh LAB_MIXED=1 at toy scale; docs/labsel/DESIGN.md
# §8): 1 pool node, 1 GPU sandbox host restricted to 2 GPUs x 4 sandboxes (so GPU trials share GPUs), 1 CPU host x 8;
# 2 GPU tasks + 2 CPU tasks, 16 experiments in flight (8 per pool), LAB_TASK_QUOTA=3, 10-min experiments and selectors,
# batch 16, 2 training steps. rt_HF nodes: pool + GPU host + trainer = 3. AUTO_STOP=0 by default: stop with
#   NAME=lsmix-smoke1 scripts/port/run_labsel_mixed_smoke.sh stop --services
# Keep NAME short (<= 13 chars, as labsel-smoke1): the trainer's TMPDIR is runs/trainer-$NAME/tmp-<job>, and a longer
# one makes save_model's multiprocessing socket path exceed AF_UNIX's 108 bytes (labsel-mixed-smoke1 failed so).
cd "$(dirname "$0")/../.." || exit 1
# Default stack: the single-key copy of the pool (lent to the miles-tinker Trainer) and the smoke run config
# (configs/runs/labsel-smoke.yaml); TRAINER_KIND=miles (alias TRAINER_BACKEND): the old path (msl-pool-labsel-mixed-smoke.json, env below).
export NAME=${NAME:-lsmix-smoke1} POOL_SPEC=${POOL_SPEC:-$PWD/configs/pool/msl-pool-labsel-mixed-smoke$([ "${TRAINER_KIND:-${TRAINER_BACKEND:-platoon}}" = platoon ] && echo -plat).json}
export RUN_CONFIG=${RUN_CONFIG:-$PWD/configs/runs/labsel-smoke.yaml}
export LAB_MIXED=1 HPCSB_FLEET_SPEC=${HPCSB_FLEET_SPEC:-$PWD/configs/sandboxhost/msl-fleet-labsel-mixed-smoke-cpu.json}
export HPCSB_FLEET_SPEC_GPU=${HPCSB_FLEET_SPEC_GPU:-$PWD/configs/sandboxhost/msl-fleet-labsel-mixed-smoke-gpu.json}
export DISPATCH_TASKS=${DISPATCH_TASKS:-nlp-getting-started,facial-keypoints-detection,playground-series-s3e12,titanic}
export LAB_INFLIGHT=${LAB_INFLIGHT:-16} LAB_INFLIGHT_GPU=${LAB_INFLIGHT_GPU:-8} LAB_INFLIGHT_CPU=${LAB_INFLIGHT_CPU:-8} LAB_PER_TASK=${LAB_PER_TASK:-4}
export LAB_TASK_QUOTA=${LAB_TASK_QUOTA:-3} LAB_TASK_GAP=${LAB_TASK_GAP:-30} LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-600} LAB_EXP_MAX_ITER=${LAB_EXP_MAX_ITER:-40}
export LAB_SEL_MAX_SECONDS=${LAB_SEL_MAX_SECONDS:-600} LAB_SEL_MAX_ITER=${LAB_SEL_MAX_ITER:-25}
export SPOOL_LAB_PEER_TIMEOUT=${SPOOL_LAB_PEER_TIMEOUT:-300}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-16} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-16} NUM_ROLLOUT=${NUM_ROLLOUT:-2}
export SAVE_INTERVAL=${SAVE_INTERVAL:-1} WALLTIME=${WALLTIME:-06:00:00} AUTO_STOP=${AUTO_STOP:-0}
export WANDB_EXP_NAME=${WANDB_EXP_NAME:-9b-labsel-mixed-smoke}
# The toy task playground-series-s3e12 is on the saturated list: keep it in smokes (DISPATCH_EXCLUDE_SATURATED=0).
export DISPATCH_EXCLUDE_SATURATED=${DISPATCH_EXCLUDE_SATURATED:-0}
exec scripts/port/run_labsel.sh "$@"
