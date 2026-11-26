#!/bin/bash
# Several training rollout servers on one 8-GPU node (rt_HF), two GPUs each (SGLang DP2): one per seed, each a
# full scripts/rollout.sh with its own run dir, relay, spool, weight watcher (its LATEST_FILE) and trial dispatcher.
# Rollout GPUs are lightly loaded, so up to four seeds share a node instead of one node each.
#
#   env ROLLOUT_SPECS="rollout-a|/path/trainer-a/LATEST|33101|1 rollout-b|/path/trainer-b/LATEST|33102|2" <rollout.sh settings> \
#     qsub -N rollouts -j oe -o logs/ -P gai51740 -q R9920261300 -V -v RTYPE=rt_HF -l select=1 -l walltime=48:00:00 \
#       scripts/serve/rollout_multi.sh
#
# Spec = run name|LATEST file|port|SEED (trial shuffle seed for that server).
# Stop one seed's server (e.g. when its trainer finished): touch <MSL_STORE>/<run name>/STOP. The job ends when all
# servers have stopped. Other scripts/rollout.sh settings (DISPATCH_*, SEED, ...) pass through the environment.
set -uo pipefail
REPO_ROOT="${REPO_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "$0")/../.." && pwd)}}"
cd "$REPO_ROOT"
MSL_STORE="${MSL_STORE:-/groups/gai51740/aci18914wh/msl/runs}"
JOBTAG="${PBS_JOBID:-local-$$}"; JOBTAG="${JOBTAG%%.*}"
log() { echo "[rollout-multi $(date +%H:%M:%S)] $*"; }
read -ra SPECS <<< "${ROLLOUT_SPECS:?ROLLOUT_SPECS is empty}"
[ "${#SPECS[@]}" -le 4 ] || { log "at most 4 servers per node (got ${#SPECS[@]})"; exit 1; }
GPUS=(0,1 2,3 4,5 6,7)
declare -A PID
trap 'for n in "${!PID[@]}"; do kill -TERM "${PID[$n]}" 2>/dev/null || true; done; wait' EXIT TERM INT
for i in "${!SPECS[@]}"; do
  IFS='|' read -r name latest port seed <<< "${SPECS[$i]}"
  rm -f "$MSL_STORE/$name/STOP"
  env RUN_NAME="$name" SEED="${seed:-${SEED:-}}" LATEST_FILE="$latest" PORT="$port" CUDA_VISIBLE_DEVICES="${GPUS[$i]}" RELAY_APP="msl-$name" \
    LOG_DIR="${REPO_ROOT}/logs/rollout-${JOBTAG}-$name" DP_SIZE=2 TP_SIZE=1 \
    bash scripts/rollout.sh > "${REPO_ROOT}/logs/${JOBTAG}-$name.out" 2>&1 &
  PID[$name]=$!
  log "$name on GPUs ${GPUS[$i]}, port $port, weights from $latest (log logs/${JOBTAG}-$name.out)"
  sleep 20
done
while [ "${#PID[@]}" -gt 0 ]; do
  for n in "${!PID[@]}"; do
    if ! kill -0 "${PID[$n]}" 2>/dev/null; then log "$n exited"; unset "PID[$n]"
    elif [ -f "$MSL_STORE/$n/STOP" ]; then log "$n: STOP file; stopping"; kill -TERM "${PID[$n]}"; wait "${PID[$n]}"; unset "PID[$n]"; fi
  done
  sleep 60
done
log "all rollout servers stopped"
