#!/usr/bin/env bash
# Inference-pool smoke test, run INSIDE one rt_HF job (the pool uses the local launcher there, so the pool,
# forwarder, weight watcher and client share the node):
#
#   qsub -I -v RTYPE=rt_HF -q R9920261300 -P gai51740 -l select=1 -l walltime=04:00:00
#   cd ~/msl-port-pool && scripts/port/smoke_pool.sh            # SKIP_START=1 if the pool already runs
#
# 1. pool start (configs/pool/msl-pool-smoke.json: 1 node x 8 TP1 engines, base Qwen3.5-9B = v0)
# 2. forwarder (local mode, POOL_SPEC) + 8 agent-like tool calls (task prompt replayed from a real spool
#    record) -> spool records must have token ids, logprobs, weight_version 0
# 3. traffic loops across a hot swap: weight watcher (POOL_SPEC) sees a LATEST naming a trainer HF export
#    (v$SWAP_VERSION) and swaps the pool; every record must carry the version of its engine, the floor file
#    never runs ahead of an engine; calls started after the swap -> v$SWAP_VERSION
# 4. 8 more calls -> all v$SWAP_VERSION; pool stop (KEEP_POOL=1 keeps it)
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO_ROOT"
export POOL_SPEC="${POOL_SPEC:-${REPO_ROOT}/configs/pool/msl-pool-smoke.json}"
SMOKE="${SMOKE:-/groups/gai51740/aci18914wh/msl/runs/pool-smoke}"
SIF="${SIF:-/home/aci18914wh/mho-model-harness-optimization/miles.sif}"
BASE="/home/aci18914wh/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SWAP_PATH="${SWAP_PATH:-/groups/gai51740/aci18914wh/msl/runs/trainer-lab-s1-with-forecasting/hf/step_17}"
SWAP_VERSION="${SWAP_VERSION:-18}"
REPLAY="${REPLAY:-/groups/gai51740/aci18914wh/msl/runs/rollout-lab-s1-with-forecasting/spool/20-newsgroups-ciphertext-challenge__1126184341r0-p1e1.jsonl}"
PORT="${FWD_PORT:-30410}"
mkdir -p "$SMOKE/spool"; rm -f "$SMOKE"/spool/pool-smoke-*.jsonl "$SMOKE/LATEST"
log() { echo "[smoke $(date +%H:%M:%S)] $*"; }
POOL() { scripts/port/pool.sh "$@"; }
CLIENT() { singularity exec --bind /groups "$SIF" python3 scripts/port/smoke_pool_client.py "$@"; }
PIDS=()
trap 'for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done' EXIT

if [ "${SKIP_START:-0}" != 1 ]; then
  log "1. pool start"; t0=$(date +%s)
  POOL start || { log "pool start failed"; exit 1; }
  log "pool ready after $(( $(date +%s) - t0 ))s"
fi
POOL status; POOL versions

log "2. forwarder (local mode -> pool router)"
umask 077; openssl rand -hex 16 > "$SMOKE/relay_secret"; umask 022
RELAY_SECRET="$(cat "$SMOKE/relay_secret")" LOCAL_PORT="$PORT" CAPTURE_DIR="$SMOKE/spool" MAX_GEN_TOKENS=16384 \
  uv run --no-project --python 3.12 --with websockets --with httpx --with aiohttp python src/relay/node_forwarder.py \
  > "$SMOKE/forwarder.log" 2>&1 &
PIDS+=($!)
for i in $(seq 60); do curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null && break; sleep 2; done
C=(--forwarder "http://127.0.0.1:${PORT}" --secret-file "$SMOKE/relay_secret")
CLIENT send "${C[@]}" --tag base --n 8 --replay "$REPLAY" --tokenizer "$BASE"
CLIENT check --spool "$SMOKE/spool" --tag base --expect-version 0

log "3. hot swap under traffic via the weight watcher"
CLIENT send "${C[@]}" --tag swap --seconds 150 --concurrency 16 > "$SMOKE/swap_send.json" 2>&1 &
SEND_PID=$!
sleep 30
printf '{"version": %s, "path": "%s"}\n' "$SWAP_VERSION" "$SWAP_PATH" > "$SMOKE/LATEST.tmp"; mv "$SMOKE/LATEST.tmp" "$SMOKE/LATEST"
LATEST_FILE="$SMOKE/LATEST" WEIGHT_VERSION_FILE="$SMOKE/weight_version" POLL_SECS=5 \
  uv run --no-project --python 3.12 python src/rollout/weight_watcher.py > "$SMOKE/weight_watcher.log" 2>&1 &
PIDS+=($!)
for i in $(seq 180); do grep -q "pool swapped\|FAILED" "$SMOKE/weight_watcher.log" && break; sleep 2; done
SWAP_DONE=$(date +%s.%N); cat "$SMOKE/weight_watcher.log"
POOL versions
wait "$SEND_PID"; cat "$SMOKE/swap_send.json"
CLIENT check --spool "$SMOKE/spool" --tag swap --after-ts "$SWAP_DONE"

log "4. after the swap"
CLIENT send "${C[@]}" --tag after --n 8
CLIENT check --spool "$SMOKE/spool" --tag after --expect-version "$SWAP_VERSION"
echo "run weight_version file: $(cat "$SMOKE/weight_version")"
POOL status

log "5. single-node mode unchanged (no POOL_SPEC): forwarder -> one engine, version from WEIGHT_VERSION_FILE"
PD="$(python3 -c "import json,sys; c=json.load(open(sys.argv[1])); print(c['state_root'] + '/' + c['pool_id'])" "$POOL_SPEC")"
KEYF="$(dirname "$PD")/.keys/$(basename "$PD")/api_key"
ENG="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['engines'][0]['url'])" "$PD/nodes/0.json")"
echo 7 > "$SMOKE/weight_version_single"
env -u POOL_SPEC RELAY_SECRET="$(cat "$SMOKE/relay_secret")" LOCAL_PORT="$((PORT + 1))" CAPTURE_DIR="$SMOKE/spool" \
  VLLM_LOCAL_URL="$ENG" BACKEND_API_KEY="$(cat "$KEYF")" WEIGHT_VERSION_FILE="$SMOKE/weight_version_single" \
  uv run --no-project --python 3.12 --with websockets --with httpx --with aiohttp python src/relay/node_forwarder.py \
  > "$SMOKE/forwarder_single.log" 2>&1 &
PIDS+=($!)
for i in $(seq 60); do curl -sf "http://127.0.0.1:$((PORT + 1))/health" >/dev/null && break; sleep 2; done
CLIENT send --forwarder "http://127.0.0.1:$((PORT + 1))" --secret-file "$SMOKE/relay_secret" --tag single --n 4
CLIENT check --spool "$SMOKE/spool" --tag single --expect-version 7   # sources must be {null: 4}
if [ "${KEEP_POOL:-0}" != 1 ]; then log "pool stop"; POOL stop; fi
log "done"
