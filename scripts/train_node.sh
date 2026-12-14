#!/bin/bash
# One seed on ONE 8-GPU node (rt_HF): the trainer (scripts/trainer.sh, MILES actor + critic) on GPUs 0-3 and its
# rollout server (scripts/rollout.sh, SGLang DP4 + relay + trial dispatcher) on GPUs 4-7. Both scripts read some
# of the same variable names, so the run names and parallelism are given here under separate names:
#   TRAINER_RUN_NAME  ROLLOUT_RUN_NAME   run dirs (the trainer reads SPOOL_DIR = the rollout's spool)
#   TRAIN_TP / TRAIN_CP                  Megatron tensor / context parallel on the 4 trainer GPUs (default 2 / 2)
# Everything else (SPOOL_*, DISPATCH_*, SEED, ...) passes through the environment to both. The rollout server is
# stopped when the trainer ends.
#   env TRAINER_RUN_NAME=trainer-x ROLLOUT_RUN_NAME=rollout-x SPOOL_DIR=.../rollout-x/spool ... \
#     qsub -N x -j oe -o logs/ -P gai51740 -q R9920261300 -V -v RTYPE=rt_HF -l select=1 -l walltime=48:00:00 scripts/train_node.sh
set -uo pipefail
REPO_ROOT="${REPO_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT"
MSL_STORE="${MSL_STORE:-/groups/gai51740/aci18914wh/msl/runs}"
JOBTAG="${PBS_JOBID:-local-$$}"; JOBTAG="${JOBTAG%%.*}"
log() { echo "[train-node $(date +%H:%M:%S)] $*"; }
: "${TRAINER_RUN_NAME:?}" "${ROLLOUT_RUN_NAME:?}"
env RUN_NAME="$ROLLOUT_RUN_NAME" LATEST_FILE="$MSL_STORE/$TRAINER_RUN_NAME/LATEST" CUDA_VISIBLE_DEVICES=4,5,6,7 \
  DP_SIZE=4 TP_SIZE=1 bash scripts/rollout.sh > "logs/${JOBTAG}-${ROLLOUT_RUN_NAME}.out" 2>&1 &
RPID=$!
trap 'kill -TERM $RPID 2>/dev/null; wait $RPID' EXIT TERM INT
log "rollout $ROLLOUT_RUN_NAME on GPUs 4-7 (pid $RPID, log logs/${JOBTAG}-${ROLLOUT_RUN_NAME}.out)"
sleep 30
log "trainer $TRAINER_RUN_NAME on GPUs 0-3 (TP ${TRAIN_TP:-2}, CP ${TRAIN_CP:-2})"
env RUN_NAME="$TRAINER_RUN_NAME" TRAINER_NUM_GPUS=4 TRAINER_CUDA=0,1,2,3 TRAIN_GPUS=4 \
  TP_SIZE="${TRAIN_TP:-2}" CP_SIZE="${TRAIN_CP:-2}" bash scripts/trainer.sh
rc=$?
log "trainer exited with $rc; stopping the rollout server"
exit $rc
