#!/usr/bin/env bash
# Rollout job of the lifelong loop: SGLang + per-job Modal relay + capturing forwarder,
# all inside ONE qsub job (separate jobs cannot reach each other's ports).
#
#   agents (SAIL) --https--> relay /sessions/<trial>/v1 --ws--> node_forwarder --> SGLang :PORT
#                                                                   |
#                                                                   +--> runs/<RUN_NAME>/spool/<trial>.jsonl
#
# The trainer never talks to this job directly: it reads the spool and (later) writes
# checkpoints + LATEST on the shared FS, which the weight watcher here applies.
#
# Submit:
#   qsub -N rollout -j oe -o logs/ -P gai51740 -q R9920261300 -v RTYPE=rt_HF \
#        -l select=1 -l walltime=120:00:00 -V scripts/rollout.sh
# Env:
#   MILES_SIF    miles.sif (MILES sglang fork; default: the shared one)
#   MODEL_PATH   HF checkpoint to serve (default: base Qwen3.5-9B snapshot)
#   MSL_STORE    group-storage root (default /groups/gai51740/aci18914wh/msl/runs)
#   RUN_NAME     run dir under MSL_STORE for keys, endpoint, spool, version (default rollout);
#                must differ per concurrent job (the script refuses a run dir a live job uses)
#   CAPTURE      1 = record every call to the spool (default); 0 = serving-only endpoint
#   RELAY_APP    Modal app name (default msl-rollout-relay-<job>; a fixed name keeps the URL)
#   PORT         local SGLang port (default 30010)
#   TP_SIZE / DP_SIZE / CONTEXT_LENGTH   SGLang parallelism / context (default 1 / 1 / 262144)
#   SGLANG_EXTRA_ARGS  extra SGLang flags (default: --tool-call-parser qwen3_coder)
#   LATEST_FILE        the trainer run's LATEST pointer to hot-swap from (default: none)
#   DISPATCH_TASKS     comma-separated tasks to run as real trials, or "all" (every task in DISPATCH_TASKS_DIR)
#                      (default: none)
#   DISPATCH_MAX_CONCURRENT / MAX_ITERATIONS   dispatcher limits (default 2 / 200)
#   DISPATCH_TRIAL_TIMEOUT   seconds before a trial is killed (default 14400; raise with MAX_ITERATIONS)
#   DISPATCH_ROUNDS    passes over DISPATCH_TASKS (default 1; 0 = forever)
#   DISPATCH_SHUFFLE   1 = shuffle the task order on every pass (default 0)
#   AGENT_TIMEOUT_MULTIPLIER  harbor multiplier on the tasks' agent timeout (default 0 = harbor's 1;
#                      run 14: 3 = 12h on 4h tasks); keep DISPATCH_TRIAL_TIMEOUT above the result
#   TRIAL_MAX_SECONDS  >0: the budget note also shows the wall-clock time left (set = task timeout x multiplier)
#   LLM_TIMEOUT        agent-side timeout of one model call, seconds (default 0 = the agent's 60)
#   DISPATCH_AGENT     harbor agent import path for non-lab trials (default src.rollout.openhands_agent:CondensingOpenHandsSDK)
#   CONDENSER_MAX_EVENTS  agent summarizes older history past this many events (default 120; 0 = off)
#   MAX_GEN_TOKENS     cap on tokens per model call, set by the forwarder (default 16384; 0 = no cap)
#   TERMINAL_MAX_TIMEOUT  cap on how long one agent terminal action may block, seconds (default 1800; 0 = no cap)
#   DISPATCH_TASKS_DIR task dirs of DISPATCH_TASKS (default harbor_tasks/mlebench-low; run 11+: mlebench-low-split)
#   EPISODE_BUDGET     calls per episode shown to the agent after each tool output (default 0 = off;
#                      match the trainer's SPOOL_EPISODE_BUDGET)
# Service mode (docs/port/README.md; scripts/port/rollout_client.sh sets these for a CPU client job):
#   SERVE_LOCAL        1 = start SGLang on this node (default, the behaviour above); 0 = no local model server: the
#                      forwarder sends to POOL_SPEC (multi-node SGLang pool + router) or UPSTREAM_URL
#   POOL_SPEC          pool.json of scripts/port/pool.sh; passed to the forwarder and the weight watcher, which
#                      resolve the router and hot-swap the pool themselves
#   UPSTREAM_URL       OpenAI-compatible server without /v1 (SERVE_LOCAL=0 and no POOL_SPEC), e.g. one remote SGLang
#                      or the smoke-test stub; UPSTREAM_API_KEY_FILE / UPSTREAM_ADMIN_KEY_FILE: its keys (optional;
#                      the admin key enables the weight watcher against it)
#   FWD_INCLUDE_LENT_TO  (TRAINER_BACKEND=platoon) the forwarder also routes to pool engines lent to this run id
#                      (FWD_INCLUDE_UNLENT then defaults to 0), and LATEST_FILE is ignored: no weight watcher
#                      (docs/port/platoon-lend.md)
#   MSL_VENV           python env to run the forwarder/probe/watcher/dispatcher with (default: `uv run` in this repo,
#                      and .venv for the dispatcher); set it to run from a checkout without its own .venv
#   STOP file          touch RUN_DIR/STOP: the dispatcher starts no new trials, lets the running ones finish, and the
#                      job ends (drain); qdel = SIGTERM: running trials get SIGTERM (harbor stops their sandboxes)
set -euo pipefail
export PATH="/opt/pbs/bin:${PATH}"   # batch jobs lack it; the run-dir guard below needs qstat
REPO_ROOT="${REPO_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT"

JOBTAG="${PBS_JOBID:-local-$$}"; JOBTAG="${JOBTAG%%.*}"
RUN_NAME="${RUN_NAME:-rollout}"
# All the rollout job state (keys, endpoint, weight version, spool) on group storage: the spool keeps
# full prompt token ids per call and grows fast; /home has a 2 TiB quota. Secrets are umask 077.
MSL_STORE="${MSL_STORE:-/groups/gai51740/aci18914wh/msl/runs}"
RUN_DIR="${MSL_STORE}/${RUN_NAME}"
SPOOL_DIR="${SPOOL_DIR:-${RUN_DIR}/spool}"
# CAPTURE=0: serving-only endpoint (e.g. for evaluation): nothing is recorded to the spool.
CAPTURE="${CAPTURE:-1}"
if [ "$CAPTURE" = 1 ]; then FWD_CAPTURE_DIR="$SPOOL_DIR"; else FWD_CAPTURE_DIR=""; fi
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs/rollout-${JOBTAG}}"  # override to run two endpoints in one job
PORT="${PORT:-30010}"
MILES_SIF="${MILES_SIF:-/home/aci18914wh/mho-model-harness-optimization/miles.sif}"
MODEL_PATH="${MODEL_PATH:-/home/aci18914wh/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
RELAY_APP="${RELAY_APP:-msl-rollout-relay-${JOBTAG}}"
MAX_GEN_TOKENS="${MAX_GEN_TOKENS:-16384}"
EPISODE_BUDGET="${EPISODE_BUDGET:-0}"
TRIAL_MAX_STEPS="${TRIAL_MAX_STEPS:-0}"   # >0: the budget note also shows the agent steps left (set = MAX_ITERATIONS)
TRIAL_MAX_SECONDS="${TRIAL_MAX_SECONDS:-0}"   # >0: the budget note also shows the time left (set = agent timeout)
SERVE_LOCAL="${SERVE_LOCAL:-1}"
if [ "$SERVE_LOCAL" != 1 ] && [ -z "${POOL_SPEC:-}" ] && [ -z "${UPSTREAM_URL:-}" ]; then
  echo "SERVE_LOCAL=0 needs POOL_SPEC or UPSTREAM_URL" >&2; exit 1
fi
# Python for the helper processes. Default (unchanged): `uv run` in this repo; MSL_VENV=<env> runs them with that env's
# python instead (it must have httpx, aiohttp, websockets), e.g. from a worktree that has no .venv of its own.
if [ -n "${MSL_VENV:-}" ]; then
  PYRUN=("${MSL_VENV}/bin/python"); DISPATCH_PY="${MSL_VENV}/bin/python"
else
  PYRUN=(uv run --with websockets --with httpx --with aiohttp python); DISPATCH_PY=.venv/bin/python
fi
mkdir -p "$RUN_DIR" "$SPOOL_DIR" "$LOG_DIR"
log() { echo "[rollout $(date +%H:%M:%S)] $*"; }
if [ "$SERVE_LOCAL" = 1 ]; then
  log "job=${JOBTAG} run_dir=${RUN_DIR} model=${MODEL_PATH} port=${PORT}"
else
  log "job=${JOBTAG} run_dir=${RUN_DIR} no local model server; upstream: ${POOL_SPEC:+pool ${POOL_SPEC}}${UPSTREAM_URL:-}"
fi

# Refuse to take over a run dir another live job is serving from (keys, endpoint.env and
# weight_version would be overwritten, and its cleanup would delete our endpoint.env).
if [ -f "${RUN_DIR}/endpoint.env" ]; then
  OTHER="$(sed -n 's/^ROLLOUT_JOB=//p' "${RUN_DIR}/endpoint.env")"
  if [ -n "$OTHER" ] && [ "$OTHER" != "$JOBTAG" ] && qstat "${OTHER}.pbs1" >/dev/null 2>&1; then
    log "RUN_DIR ${RUN_DIR} is in use by running job ${OTHER}; set a different RUN_NAME"
    exit 1
  fi
fi

# Served weight version: SGLang always starts from MODEL_PATH (= version 0); the weight
# watcher bumps it after each swap. Reset on every start so a restart never reports a stale version.
# SERVE_LOCAL=0 with a pool: the pool may already serve a later policy; the weight watcher writes its version on start.
echo 0 > "${RUN_DIR}/weight_version"
rm -f "${RUN_DIR}/STOP"

PIDS=()
DISP_PID=""
CLEANED=0
cleanup() {
  [ "$CLEANED" = 1 ] && return; CLEANED=1
  # The dispatcher first, and wait for it: on SIGTERM it passes SIGTERM to every running trial (harbor then stops the
  # trial's sandbox, locally or on a fleet host) and exits after DISPATCH_STOP_GRACE seconds. Killing the forwarder
  # first would fail those trials' last model calls for nothing.
  if [ -n "$DISP_PID" ] && kill -0 "$DISP_PID" 2>/dev/null; then
    kill -TERM "$DISP_PID" 2>/dev/null || true
    for _ in $(seq 1 $(( ${DISPATCH_STOP_GRACE:-60} + 15 ))); do kill -0 "$DISP_PID" 2>/dev/null || break; sleep 1; done
  fi
  for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
  if [ "${SANDBOX:-sail}" = hpcsb ]; then
    log "shutting down (hpc-sandbox mode: no relay app)"
    [ -n "${LOCAL_DIR:-}" ] && rm -rf "$LOCAL_DIR"
    case "${HPC_SANDBOX_SCRATCH:-}" in */msl-hpcsb-*) rm -rf "$HPC_SANDBOX_SCRATCH";; esac
  else
    log "shutting down (stopping relay app ${RELAY_APP})"
    # -y: without a terminal `modal app stop` asks for confirmation and aborts, which
    # left the app (and its pinned container) running.
    uv run modal app stop -y "${RELAY_APP}" >/dev/null 2>&1 || log "could not stop relay app ${RELAY_APP}; stop it by hand"
  fi
  rm -f "${RUN_DIR}/endpoint.env"
}
trap cleanup EXIT
trap 'cleanup; exit 143' TERM INT   # (before: the handler returned and the supervise loop went on until SIGKILL)

# 1. SGLang (MILES fork: has /update_weights_from_disk), bound to localhost only.
# Fresh per-launch keys: api_key gates /v1 (only the forwarder holds it), admin key
# gates /update_weights_from_disk (only the weight watcher in this job reads it).
SGLANG_PID=""
if [ "$SERVE_LOCAL" = 1 ]; then
API_KEY="$(openssl rand -hex 32)"
ADMIN_API_KEY="$(openssl rand -hex 32)"
umask 077
printf '%s' "$API_KEY" > "${RUN_DIR}/sglang_api_key"
printf '%s' "$ADMIN_API_KEY" > "${RUN_DIR}/sglang_admin_api_key"
umask 022
# Qwen3.5 agents need structured tool calls: qwen3_coder parser, and NO reasoning
# parser (it swallows <tool_call> emitted before an omitted </think>; see configs/serve/Qwen).
SGLANG_EXTRA_ARGS="${SGLANG_EXTRA_ARGS:---tool-call-parser qwen3_coder}"
# ~/.cache/huggingface may be a symlink off /home (2026-11-10: moved to /groups for the /home
# quota); the container only sees bound paths, so bind the cache's real location too.
HF_CACHE_REAL="$(readlink -f "${HOME}/.cache/huggingface" 2>/dev/null || true)"
HF_BIND=()
case "$HF_CACHE_REAL" in /home/*|"") ;; *) HF_BIND=(--bind "${HF_CACHE_REAL}:${HF_CACHE_REAL}") ;; esac
singularity exec --nv --writable-tmpfs --bind /home:/home --bind "${MSL_STORE}:${MSL_STORE}" "${HF_BIND[@]}" "$MILES_SIF" \
  python3 /sgl-workspace/sglang/python/sglang/launch_server.py \
  --model-path "$MODEL_PATH" --host 127.0.0.1 --port "$PORT" \
  --tp-size "${TP_SIZE:-1}" --dp-size "${DP_SIZE:-1}" --context-length "${CONTEXT_LENGTH:-262144}" \
  --api-key "$API_KEY" --admin-api-key "$ADMIN_API_KEY" \
  $SGLANG_EXTRA_ARGS > "${LOG_DIR}/sglang.log" 2>&1 &
SGLANG_PID=$!; PIDS+=("$SGLANG_PID")
log "sglang pid=${SGLANG_PID}; waiting for health"
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then break; fi
  kill -0 "$SGLANG_PID" 2>/dev/null || { log "sglang exited during startup"; tail -30 "${LOG_DIR}/sglang.log"; exit 1; }
  sleep 10
done
curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null || { log "sglang not healthy after 30 min"; exit 1; }
log "sglang healthy"
UPSTREAM="http://127.0.0.1:${PORT}"; UPSTREAM_KEY_FILE="${RUN_DIR}/sglang_api_key"; UPSTREAM_ADMIN_FILE="${RUN_DIR}/sglang_admin_api_key"
else
# 1'. No local model server (service mode). The forwarder sends to the pool (POOL_SPEC: the forwarder resolves the
#     router) or to UPSTREAM_URL. Stale keys of an earlier local-serving job in this run dir are removed so nothing
#     mistakes them for live ones.
rm -f "${RUN_DIR}/sglang_api_key" "${RUN_DIR}/sglang_admin_api_key"
API_KEY=""
UPSTREAM_KEY_FILE="${UPSTREAM_API_KEY_FILE:-}"; UPSTREAM_ADMIN_FILE="${UPSTREAM_ADMIN_KEY_FILE:-}"
[ -n "$UPSTREAM_KEY_FILE" ] && API_KEY="$(cat "$UPSTREAM_KEY_FILE")"
if [ -n "${POOL_SPEC:-}" ]; then
  UPSTREAM=""   # TODO(port/pool): the forwarder/watcher resolve the router from POOL_SPEC (scripts/port/pool.sh)
  log "upstream: pool ${POOL_SPEC} (resolved by the forwarder)"
else
  UPSTREAM="${UPSTREAM_URL%/}"
  log "upstream: ${UPSTREAM}; waiting for /health"
  for i in $(seq 1 60); do curl -sf "${UPSTREAM}/health" >/dev/null 2>&1 && break; sleep 10; done
  curl -sf "${UPSTREAM}/health" >/dev/null || { log "upstream ${UPSTREAM} not healthy after 10 min"; exit 1; }
  log "upstream healthy"
fi
fi

# 2. Endpoint for the agents. SANDBOX=hpcsb: trials run in hpc-sandbox pods on this node and reach the forwarder
#    over a Unix socket (pod upstream "llm"); no Modal relay. Otherwise: per-job Modal relay (public /v1 +
#    /sessions/<trial>/v1 only; no admin routes) for SAIL sandboxes.
RELAY_SECRET="$(openssl rand -hex 16)"
export SANDBOX="${SANDBOX:-sail}"
if [ "$SANDBOX" = hpcsb ]; then
  LOCAL_DIR="/dev/shm/msl-${JOBTAG}-${RUN_NAME}"; mkdir -p "$LOCAL_DIR"; chmod 700 "$LOCAL_DIR"
  LOCAL_SOCKET="${LOCAL_DIR}/llm.sock"; AGENT_PORT=39317
  # Host-side TCP port of the forwarder (health check, startup probe): a FREE port, not PORT+200. CPU nodes are
  # shared between jobs, and two clients on one node with the same fixed port (30210) made the second forwarder
  # crash-loop (2026-12-11: 35B smoke + 27B eval on hnode004). Pods use the per-job unix socket either way.
  LOCAL_PORT="${LOCAL_PORT:-$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')}"
  RELAY_URL="http://127.0.0.1:${LOCAL_PORT}"   # host side: health check, startup probe
  AGENT_URL="http://llm:${AGENT_PORT}"         # inside the pods
  HPCSB_UPSTREAMS="llm=${LOCAL_SOCKET}@${AGENT_PORT}"
  # Sandbox scratch (image extraction, per-sandbox writable roots): the job's node-local disk. Not /dev/shm, which is
  # mounted noexec (singularity cannot run a sandbox from it).
  export HPC_SANDBOX_SCRATCH="${HPC_SANDBOX_SCRATCH:-${PBS_LOCALDIR:-/local/${PBS_JOBID:-$JOBTAG}}/msl-hpcsb-${RUN_NAME}}"
  mkdir -p "$HPC_SANDBOX_SCRATCH"
  log "sandbox scratch ${HPC_SANDBOX_SCRATCH}: $(df -h --output=avail,size "$HPC_SANDBOX_SCRATCH" | tail -1 | xargs) (avail/size)"
  # The job environment sets APPTAINER_TMPDIR to the unexpanded string "$PBS_LOCALDIR/apptainer_tmp", so image
  # extraction failed ("could not create temp dir"). Give singularity/apptainer a real temp dir in the scratch.
  export APPTAINER_TMPDIR="$HPC_SANDBOX_SCRATCH/tmp" SINGULARITY_TMPDIR="$HPC_SANDBOX_SCRATCH/tmp"; mkdir -p "$APPTAINER_TMPDIR"
  log "hpc-sandbox mode: forwarder on unix:${LOCAL_SOCKET} (pods: ${AGENT_URL}) and ${RELAY_URL}"
else
  DEPLOY_OUT="$(RELAY_APP_NAME="$RELAY_APP" RELAY_SECRET_NAME="$RELAY_APP" RELAY_SECRET="$RELAY_SECRET" \
    uv run modal deploy src/relay/public_api.py 2>&1)" || { echo "$DEPLOY_OUT"; log "relay deploy failed"; exit 1; }
  RELAY_URL="$(printf '%s' "$DEPLOY_OUT" | grep -oE 'https://[a-zA-Z0-9._-]+\.modal\.run' | head -1)"
  [ -n "$RELAY_URL" ] || { echo "$DEPLOY_OUT"; log "could not parse relay URL"; exit 1; }
  log "relay deployed: ${RELAY_URL}"
  AGENT_URL="$RELAY_URL"; HPCSB_UPSTREAMS=""; LOCAL_SOCKET=""; LOCAL_PORT=""
fi

# 3. Forwarder: relay bridge (or local server) + per-call capture into the shared spool.
start_forwarder() {
  local up=()   # where the forwarder sends: the local SGLang / UPSTREAM_URL, or the pool (POOL_SPEC)
  [ -n "$UPSTREAM" ] && up+=("VLLM_LOCAL_URL=$UPSTREAM")
  [ -n "${POOL_SPEC:-}" ] && up+=("POOL_SPEC=$POOL_SPEC")
  RELAY_WS_URL="$( [ "$SANDBOX" = hpcsb ] || echo "wss://${RELAY_URL#https://}/bridge")" RELAY_SECRET="$RELAY_SECRET" \
    LOCAL_SOCKET="$LOCAL_SOCKET" LOCAL_PORT="$LOCAL_PORT" BACKEND_API_KEY="$API_KEY" \
    UPSTREAM_HEALTH_PATH="$( [ "$SERVE_LOCAL" = 1 ] || echo "${UPSTREAM_HEALTH_PATH-/health}")" \
    FWD_PASS_IDS="${FWD_PASS_IDS:-0}" CAPTURE_DIR="$FWD_CAPTURE_DIR" WEIGHT_VERSION_FILE="${RUN_DIR}/weight_version" MAX_GEN_TOKENS="$MAX_GEN_TOKENS" EPISODE_BUDGET="$EPISODE_BUDGET" TRIAL_MAX_STEPS="$TRIAL_MAX_STEPS" TRIAL_MAX_SECONDS="$TRIAL_MAX_SECONDS" \
    env "${up[@]}" "${PYRUN[@]}" src/relay/node_forwarder.py >> "${LOG_DIR}/forwarder.log" 2>&1 &
  FWD_PID=$!; PIDS+=("$FWD_PID")
}
start_forwarder

# Endpoint for dispatchers/agents (secret: owner-only).
umask 077
cat > "${RUN_DIR}/endpoint.env" <<EOF
RELAY_URL=${RELAY_URL}
RELAY_SECRET=${RELAY_SECRET}
SANDBOX=${SANDBOX}
AGENT_URL=${AGENT_URL}
HPCSB_UPSTREAMS=${HPCSB_UPSTREAMS}
ROLLOUT_JOB=${JOBTAG}
SPOOL_DIR=${SPOOL_DIR}
SERVE_LOCAL=${SERVE_LOCAL}
ROLLOUT_HOST=$(hostname)
EOF
umask 022
log "endpoint -> ${RUN_DIR}/endpoint.env"

# 4. Startup probe: direct SGLang capture fields, then end-to-end through the relay.
sleep 15
# SERVE_LOCAL=0: only the end-to-end part (through the forwarder to the pool / upstream); there is no local server.
"${PYRUN[@]}" src/rollout/probe.py \
  $( [ "$SERVE_LOCAL" = 1 ] && echo --local "http://127.0.0.1:${PORT}" --api-key-file "${RUN_DIR}/sglang_api_key" ) \
  --relay "$RELAY_URL" --relay-secret "$RELAY_SECRET" --spool "$FWD_CAPTURE_DIR" --trial "probe-${JOBTAG}" \
  > "${LOG_DIR}/probe.json" 2> "${LOG_DIR}/probe.err" \
  && log "probe ok -> ${LOG_DIR}/probe.json" || log "PROBE FAILED -> ${LOG_DIR}/probe.err"

# 4b. Weight watcher (optional): LATEST_FILE=<trainer run>/LATEST hot-swaps SGLang to each
#     checkpoint the trainer publishes and bumps weight_version (see src/rollout/weight_watcher.py).
#     POOL_SPEC: the watcher swaps every pool engine instead (pool mode of weight_watcher.py).
start_watcher() {
  local up=()
  [ -n "$UPSTREAM" ] && up+=("SGLANG_URL=$UPSTREAM")
  [ -n "${POOL_SPEC:-}" ] && up+=("POOL_SPEC=$POOL_SPEC")
  LATEST_FILE="$LATEST_FILE" API_KEY_FILE="$UPSTREAM_KEY_FILE" ADMIN_KEY_FILE="$UPSTREAM_ADMIN_FILE" \
    WEIGHT_VERSION_FILE="${RUN_DIR}/weight_version" \
    env "${up[@]}" "${PYRUN[@]}" src/rollout/weight_watcher.py >> "${LOG_DIR}/weight_watcher.log" 2>&1 &
  WATCH_PID=$!; PIDS+=("$WATCH_PID")
}
WATCH_PID=""
if [ -n "${LATEST_FILE:-}" ] && [ -n "${FWD_INCLUDE_LENT_TO:-}" ]; then
  # TRAINER_BACKEND=platoon: the miles-tinker backend pushes weights into the engines lent to this run itself
  # (docs/port/platoon-lend.md); a watcher swapping LATEST into the pool would fight it (and skips lent nodes anyway).
  log "LATEST_FILE ignored: FWD_INCLUDE_LENT_TO=${FWD_INCLUDE_LENT_TO} (the trainer updates the lent engines; no weight watcher)"
elif [ -n "${LATEST_FILE:-}" ]; then
  if [ -z "${POOL_SPEC:-}" ] && { [ -z "$UPSTREAM_ADMIN_FILE" ] || [ -z "$UPSTREAM_KEY_FILE" ]; }; then
    log "LATEST_FILE set but no keys for ${UPSTREAM} (UPSTREAM_API_KEY_FILE + UPSTREAM_ADMIN_KEY_FILE): NOT hot-swapping weights"
  else start_watcher; log "weight watcher on ${LATEST_FILE}"; fi
fi

# 5. Dispatcher (optional): DISPATCH_TASKS=task1,task2 runs real MLE-Bench trials
#    (stock openhands-sdk on SAIL) against this job's relay; logs in RUN_DIR/dispatch_logs.
if [ -n "${DISPATCH_TASKS:-}" ]; then
  "$DISPATCH_PY" src/rollout/dispatch.py --run-dir "$RUN_DIR" --tasks "$DISPATCH_TASKS" --tasks-dir "${DISPATCH_TASKS_DIR:-harbor_tasks/mlebench-low}" \
    --max-concurrent "${DISPATCH_MAX_CONCURRENT:-2}" --max-iterations "${MAX_ITERATIONS:-200}" --trial-timeout "${DISPATCH_TRIAL_TIMEOUT:-14400}" \
    --rounds "${DISPATCH_ROUNDS:-1}" --stop-after-validates "${DISPATCH_STOP_AFTER_VALIDATES:-0}" --condenser-max-events "${CONDENSER_MAX_EVENTS:-120}" --terminal-max-timeout "${TERMINAL_MAX_TIMEOUT:-1800}" \
    --agent-timeout-multiplier "${AGENT_TIMEOUT_MULTIPLIER:-0}" --llm-timeout "${LLM_TIMEOUT:-0}" \
    $( [ -n "${DISPATCH_AGENT:-}" ] && echo --agent "$DISPATCH_AGENT" ) \
    $( [ "${DISPATCH_SHUFFLE:-0}" = 1 ] && echo --shuffle ) $( [ -n "${SEED:-}" ] && echo --seed "$SEED" ) \
    > "${LOG_DIR}/dispatch.log" 2>&1 &
  DISP_PID=$!; PIDS+=("$DISP_PID")
  log "dispatcher started for ${DISPATCH_TASKS}"
fi

# 6. Supervise: restart the forwarder if it dies; end the job if SGLang dies (SERVE_LOCAL=1), or once a drain
#    (RUN_DIR/STOP) has let the dispatcher finish.
log "running"
while true; do
  if [ -n "$SGLANG_PID" ] && ! kill -0 "$SGLANG_PID" 2>/dev/null; then log "sglang exited"; tail -30 "${LOG_DIR}/sglang.log"; exit 1; fi
  if [ -n "$DISP_PID" ] && [ -f "${RUN_DIR}/STOP" ] && ! kill -0 "$DISP_PID" 2>/dev/null; then
    log "drained (RUN_DIR/STOP): dispatcher finished every running trial; ending job"; exit 0
  fi
  # A fixed number of rounds (evals) ends the job once the dispatcher has finished every trial;
  # DISPATCH_ROUNDS=0 (training) keeps serving. Before this, finished evals held their node to walltime.
  if [ -n "$DISP_PID" ] && [ "${DISPATCH_ROUNDS:-1}" != 0 ] && ! kill -0 "$DISP_PID" 2>/dev/null; then
    log "dispatcher finished (DISPATCH_ROUNDS=${DISPATCH_ROUNDS:-1}); ending job"; exit 0
  fi
  if ! kill -0 "$FWD_PID" 2>/dev/null; then
    log "forwarder exited; restarting"
    start_forwarder
  fi
  if [ -n "$WATCH_PID" ] && ! kill -0 "$WATCH_PID" 2>/dev/null; then log "weight watcher exited; restarting"; start_watcher; fi
  sleep 30 & wait $!   # (wait, not a foreground sleep: a SIGTERM runs the cleanup at once)
done
