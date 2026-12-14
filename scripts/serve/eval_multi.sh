#!/bin/bash
# Up to four serving-only eval endpoints on one 8-GPU node (rt_HF), two GPUs each (SGLang DP2), each a full
# scripts/rollout.sh with its own relay, run dir and log dir. Evals barely load the GPUs (median 1 running
# request per GPU, KV cache < 15% at 4 GPUs per endpoint), so four checkpoints share a node.
#
#   env EVAL_SPECS="name1|/path/to/hf/step_29|33001 name2|/path/to/hf/step_39|33002" DISPATCH_ROUNDS=8 ... \
#     qsub -N evals -j oe -o logs/ -P gai51740 -q R9920261300 -V -v RTYPE=rt_HF -l select=1 \
#       -l walltime=72:00:00 scripts/serve/eval_multi.sh
#
# Each spec is name|model|port; the model is a local checkpoint dir (must exist) or an HF repo id.
# Other scripts/rollout.sh settings pass through the environment (DISPATCH_TASKS, DISPATCH_ROUNDS, ...).
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "$0")/../.." && pwd)}}"
cd "$REPO_ROOT"
JOBTAG="${PBS_JOBID:-local-$$}"; JOBTAG="${JOBTAG%%.*}"
log() { echo "[eval-multi $(date +%H:%M:%S)] $*"; }
fetch() {
  if [ -d "$1" ]; then echo "$1"; return; fi
  case "$1" in /*) echo "checkpoint $1 does not exist" >&2; return 1;; esac
  uv run -q --no-project --with huggingface_hub python -c \
    "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$1" | tail -1
}
read -ra SPECS <<< "${EVAL_SPECS:?EVAL_SPECS is empty}"
[ "${#SPECS[@]}" -le 4 ] || { log "at most 4 endpoints per node (got ${#SPECS[@]})"; exit 1; }
GPUS=(0,1 2,3 4,5 6,7)
PIDS=()
trap 'for p in "${PIDS[@]}"; do kill -TERM "$p" 2>/dev/null || true; done; wait' EXIT TERM INT
for i in "${!SPECS[@]}"; do
  IFS='|' read -r name model port <<< "${SPECS[$i]}"
  path="$(fetch "$model")"
  env RUN_NAME="$name" PORT="$port" CUDA_VISIBLE_DEVICES="${GPUS[$i]}" MODEL_PATH="$path" RELAY_APP="msl-$name" \
    LOG_DIR="${REPO_ROOT}/logs/rollout-${JOBTAG}-$name" CAPTURE=0 DP_SIZE=2 TP_SIZE=1 MAX_GEN_TOKENS="${MAX_GEN_TOKENS:-0}" \
    bash scripts/rollout.sh > "${REPO_ROOT}/logs/${JOBTAG}-$name.out" 2>&1 &
  PIDS+=($!)
  log "$name on GPUs ${GPUS[$i]}, port $port, model $path (log logs/${JOBTAG}-$name.out)"
  sleep 20   # stagger server start-ups
done
for p in "${PIDS[@]}"; do wait "$p" || log "endpoint pid $p exited with $?"; done
log "all endpoints finished"
