#!/bin/bash
# E3 / C4 A/B (docs/agents/EXPERIENCE_AND_CREDIT.md §6): 20 Trainer steps of labsel on the same Trainer (miles-tinker,
# trainer algorithm (platoon)), same tasks, seed and credit settings; arms differ only in the data path:
#   A  old:   installed lab agent -> forwarder spool -> SpoolWorkflow (+ src/lab_credit at claim time)
#   B  new (the default stack since defaults/new-stack): external LabAgent -> experience service -> ExperienceWorkflow + credit estimator (EXPERIENCE_CREDIT,
#             default lab = LabCreditEstimator over the service; engine = todays engine as an estimator)
#   scripts/experience/c4_arm.sh A|B start|status|stop [--services]
# Batch: A trains GLOBAL_BATCH_SIZE segments per step (128, labsel's); B trains trainer.batch_experiences of
# configs/runs/c4-B.yaml per step (49 = 128 / 2.6 segments per experiment: both steps see ~128 rows).
# Resources per arm: 1 pool node (8 x TP1 9B engines, lent to the Trainer) + 1 Trainer node = 2 rt_HF; 4 fleet hosts
# (rt_HC, 12 sandboxes each) + 1 client (rt_HC) [+ 1 service (rt_HC), arm B]. Do NOT launch without the user.
set -euo pipefail
ARM="${1:?A|B}"; shift
cd "$(dirname "$0")/../.."
export TRAINER_BACKEND=platoon LAB_MIXED=0 SEED="${SEED:-1219}"
export POOL_SPEC="${POOL_SPEC:-$PWD/configs/pool/msl-pool-c4-$ARM.json}"
export HPCSB_FLEET_SPEC="${HPCSB_FLEET_SPEC:-$PWD/configs/sandboxhost/msl-fleet-c4-$ARM.json}"
export LAB_INFLIGHT="${LAB_INFLIGHT:-48}" LAB_PER_TASK="${LAB_PER_TASK:-4}" LAB_TASK_QUOTA="${LAB_TASK_QUOTA:-8}"
export LAB_EXP_MAX_SECONDS="${LAB_EXP_MAX_SECONDS:-1800}" LAB_SEL_MAX_SECONDS="${LAB_SEL_MAX_SECONDS:-900}"
export NUM_ROLLOUT="${NUM_ROLLOUT:-20}" WALLTIME="${WALLTIME:-24:00:00}" AUTO_STOP="${AUTO_STOP:-1}"
export DISPATCH_TASKS="${DISPATCH_TASKS:-all}" DISPATCH_SHUFFLE=1
if [ "$ARM" = A ]; then
  export NAME="${NAME:-c4-A}" DISPATCH_AGENT_KIND=installed EXPERIENCE=0
  export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}" ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-128}"
else
  # arm B's settings (credit, trainer, experience) are its run config; arm A keeps today's environment
  # (CAPTURE=1: the shadow spool arm B ran with; the default stack has it off)
  export NAME="${NAME:-c4-B}" DISPATCH_AGENT_KIND=external EXPERIENCE=1 RUN_CONFIG="${RUN_CONFIG:-$PWD/configs/runs/c4-B.yaml}" CAPTURE="${CAPTURE:-1}"
fi
export WANDB_EXP_NAME="${WANDB_EXP_NAME:-9b-${NAME}-labsel-20steps}"
exec scripts/port/run_labsel.sh "$@"
