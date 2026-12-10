#!/bin/bash
# 9B lab run 3 = lab run 2 plus the changes from the lab2 analysis (2026-12-10):
#   LR 5e-6 (lab2's 2e-6 moved the policy very little per step); SPOOL_LAB_ADV_CENTER=batch (remove the common
#   offset, ~77% of lab2's advantage); LAB_REQUIRE_HYPOTHESIS=1 (plain validate gives no score: experiments validate
#   --hypothesis --conclusion); experiment isolation (16-char folder codes, unlistable /workspace, per-experiment
#   TMPDIR/cache, records published only when an experiment finishes) and the generalized copy guard (branch
#   port/exp-isolation); novelty bonus R+0.05*N if R >= phase-1 mean - 0.02 (SPOOL_LAB_NOVELTY_*). Same scale as lab2: 3 inference nodes + 1 trainer + 8 CPU hosts x 5 rounds.
#   scripts/port/run_lab3.sh start | status | stop [--drain] [--services]
cd "$(dirname "$0")/../.." || exit 1
export NAME=${NAME:-lab3} POOL_SPEC=$PWD/configs/pool/msl-pool-lab3.json HPCSB_FLEET_SPEC=$PWD/configs/sandboxhost/msl-fleet-lab3.json
export ROUNDS_IN_FLIGHT=${ROUNDS_IN_FLIGHT:-40} LAB_K=${LAB_K:-4} LAB_M=${LAB_M:-4} LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-3600}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-128} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-128} SPOOL_MAX_STALENESS=${SPOOL_MAX_STALENESS:-6}
export NUM_ROLLOUT=${NUM_ROLLOUT:-100} SAVE_INTERVAL=${SAVE_INTERVAL:-2} KEEP_HF_EVERY=${KEEP_HF_EVERY:-10} LR=${LR:-5e-6} WALLTIME=${WALLTIME:-72:00:00}
export SPOOL_LAB_NOVELTY_LAMBDA=${SPOOL_LAB_NOVELTY_LAMBDA:-0.05} SPOOL_LAB_NOVELTY_DELTA=${SPOOL_LAB_NOVELTY_DELTA:-0.02}
export WANDB_EXP_NAME=${WANDB_EXP_NAME:-9b-lab3-lr5e-6-center-hyp-novelty}  # one W&B run across trainer restarts
export SPOOL_LAB_ADV_CENTER=${SPOOL_LAB_ADV_CENTER:-batch} LAB_REQUIRE_HYPOTHESIS=${LAB_REQUIRE_HYPOTHESIS:-1} LAB_DIR_CODE_LEN=${LAB_DIR_CODE_LEN:-16}
exec scripts/port/launch_lab.sh "$@"
