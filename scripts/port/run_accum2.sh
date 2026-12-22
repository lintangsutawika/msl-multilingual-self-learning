#!/bin/bash
# 9B asynchronous accumulating-lab run 1 (docs/accum/DESIGN.md): one experiment per trial/sandbox; each starts from a
# snapshot of its task's record (runs/rollout-$NAME/records/<task>) and its record is merged back as soon as it ends.
# LAB_INFLIGHT experiments in flight, ~LAB_PER_TASK per active task (staggered), tasks rotate (LAB_TASK_QUOTA per visit).
# R = test-split percentile of the submitted file; A = R - mean R of the task's finished experiments within
# window = +-SPOOL_LAB_WINDOW record indices (default: SPOOL_MAX_STALENESS) (>= SPOOL_LAB_MIN_PEERS, else after SPOOL_LAB_PEER_TIMEOUT the task's running mean);
# accum2: A = (1-SPOOL_LAB_ALPHA)*peer/1.1 + SPOOL_LAB_ALPHA*headroom-closed vs R_frontier (SPOOL_LAB_FRONTIER_REF best|randk|topk, K);
# every experiment is trained. Budget per experiment: 60 min, 200 calls, 600 s commands, 2 CPUs / 16 GB.
# 3 inference nodes + 1 trainer node + 10 CPU hosts x 16 sandboxes. Full FT of Qwen3.5-9B, lr 2e-6, batch 128,
# 100 steps, staleness 6.
#   scripts/port/run_accum.sh start | status | stop [--drain] [--services] | restart-trainer
cd "$(dirname "$0")/../.." || exit 1
export NAME=${NAME:-accum2} POOL_SPEC=${POOL_SPEC:-$PWD/configs/pool/msl-pool-accum1.json} HPCSB_FLEET_SPEC=${HPCSB_FLEET_SPEC:-$PWD/configs/sandboxhost/msl-fleet-accum1.json}
# Task copies whose verifier also grades the experiment's submission on the test split (scripts/port/make_accum_tasks.py).
# The verifier also writes each experiment's REWARD per split (task-owned rewards; the trainer skips grades without them).
export TASKS=${TASKS:-/groups/gai51740/aci18914wh/msl/data/mle-dojo-harbor-tasks-v2-nokaggle-accum-reward/tasks}
export SATURATED=${SATURATED:-/groups/gai51740/aci18914wh/msl/base/saturated_tasks_dojo_accum.json}
# Saturated tasks (agents beat the leaderboard's #1: the percentile reward pins at 1, no advantage) are not trained on:
# the dispatcher never schedules them (src/rollout/dispatch.py saturated_tasks).
export DISPATCH_EXCLUDE_SATURATED=${DISPATCH_EXCLUDE_SATURATED:-1}
export LAB_INFLIGHT=${LAB_INFLIGHT:-160} LAB_PER_TASK=${LAB_PER_TASK:-4} LAB_TASK_QUOTA=${LAB_TASK_QUOTA:-8}
export ROUNDS_IN_FLIGHT=$LAB_INFLIGHT DISPATCH_LAUNCH_BATCH=${DISPATCH_LAUNCH_BATCH:-16}
export LAB_CPUS=${LAB_CPUS:-2} LAB_MEMORY_MB=${LAB_MEMORY_MB:-16384}
export LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-3600} LAB_EXP_MAX_ITER=${LAB_EXP_MAX_ITER:-200} TERMINAL_MAX_TIMEOUT=${TERMINAL_MAX_TIMEOUT:-600}
export AGENT_TIMEOUT_MULTIPLIER=${AGENT_TIMEOUT_MULTIPLIER:-1} TRIAL_MAX_SECONDS=${TRIAL_MAX_SECONDS:-9000} DISPATCH_TRIAL_TIMEOUT=${DISPATCH_TRIAL_TIMEOUT:-10800}
export LAB_MIN_FIELD_CHARS=${LAB_MIN_FIELD_CHARS:-20} LAB_VALIDATE_CAP=${LAB_VALIDATE_CAP:-5} LAB_DIR_CODE_LEN=${LAB_DIR_CODE_LEN:-16}
export LAB_KEEP_MAX_MB=${LAB_KEEP_MAX_MB:-200} LAB_CODE_MAX_MB=${LAB_CODE_MAX_MB:-10} DISPATCH_LAB_RECORD=${DISPATCH_LAB_RECORD:-1}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-128} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-128} SPOOL_MAX_STALENESS=${SPOOL_MAX_STALENESS:-6}
export NUM_ROLLOUT=${NUM_ROLLOUT:-100} SAVE_INTERVAL=${SAVE_INTERVAL:-2} KEEP_HF_EVERY=${KEEP_HF_EVERY:-10} LR=${LR:-2e-6} WALLTIME=${WALLTIME:-72:00:00}
export SPOOL_REWARD=lab_accum SPOOL_LAB_ADV_CENTER=${SPOOL_LAB_ADV_CENTER:-none} SPOOL_LAB_NOVELTY_LAMBDA=${SPOOL_LAB_NOVELTY_LAMBDA:-0}
export SPOOL_LAB_WINDOW=${SPOOL_LAB_WINDOW:-} SPOOL_LAB_MIN_PEERS=${SPOOL_LAB_MIN_PEERS:-2} SPOOL_LAB_PEER_TIMEOUT=${SPOOL_LAB_PEER_TIMEOUT:-10800}
export SPOOL_LAB_FRONTIER_BONUS=${SPOOL_LAB_FRONTIER_BONUS:-0} SPOOL_LAB_ALPHA=${SPOOL_LAB_ALPHA:-0.5} SPOOL_LAB_FRONTIER_REF=${SPOOL_LAB_FRONTIER_REF:-topk} SPOOL_LAB_FRONTIER_K=${SPOOL_LAB_FRONTIER_K:-5} SPOOL_LAB_NORMALIZE=${SPOOL_LAB_NORMALIZE:-1} LAB_TASK_GAP=${LAB_TASK_GAP:-120} SPOOL_LAB_NOVAL_R=${SPOOL_LAB_NOVAL_R:--0.1}
# LAB_VALIDATE=off: no validation oracle in the sandbox (agents validate on their own split, report --self-score);
# SPOOL_LAB_REWARD_SPLIT=test|val: R from the submitted file's test-split score or its signed validation score (accum1: val).
# accum1 (user, 2026-12-12): validate on, at most 5 per experiment, reward on the submitted file's VALIDATION score;
# every submission is still graded on the TEST split host-side and logged (overfitting monitor; never shown to agents).
export LAB_VALIDATE=${LAB_VALIDATE:-on} SPOOL_LAB_REWARD_SPLIT=${SPOOL_LAB_REWARD_SPLIT:-val}
if [ "$LAB_VALIDATE" = off ] && [ "$SPOOL_LAB_REWARD_SPLIT" = val ]; then
  echo "run_accum.sh: SPOOL_LAB_REWARD_SPLIT=val needs validation scores, but LAB_VALIDATE=off records none; use test" >&2; exit 2
fi
export WANDB_EXP_NAME=${WANDB_EXP_NAME:-9b-accum2-lr${LR:-2e-6}-valreward-cap5-win${SPOOL_LAB_WINDOW:-$SPOOL_MAX_STALENESS}-a${SPOOL_LAB_ALPHA}-${SPOOL_LAB_FRONTIER_REF}${SPOOL_LAB_FRONTIER_K}-norm}  # one W&B run across trainer restarts
exec scripts/port/launch_lab.sh "$@"
