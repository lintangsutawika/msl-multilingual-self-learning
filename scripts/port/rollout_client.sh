#!/usr/bin/env bash
# Rollout CLIENT job (service mode, docs/port/README.md): every GPU-free part of the rollout job on a CPU node --
# capturing forwarder (spool writer), weight watcher, dispatcher (harbor trials) -- with the model served elsewhere:
#
#   harbor trials (this node) --> sandboxes: fleet hosts (HPCSB_FLEET_SPEC) and/or local pods (HPCSB_LOCAL_SLOTS)
#        |  agent model calls: pod upstream "llm" -> unix socket on THIS node (fleet hosts dial back to it)
#        v
#   node_forwarder (local mode) --> pool router (POOL_SPEC) or UPSTREAM_URL      spool/<trial>.jsonl (group storage)
#   weight_watcher: trainer LATEST -> pool hot swap (POOL_SPEC) -> RUN_DIR/weight_version
#
# It is scripts/rollout.sh with SERVE_LOCAL=0 and client defaults; every rollout.sh knob passes through.
#
#   cd <repo>; env RUN_NAME=rollout-x POOL_SPEC=<pool.json> HPCSB_FLEET_SPEC=<fleet.json> DISPATCH_TASKS=all ... \
#     qsub -N client-x -j oe -o logs/ -P gai51740 -q R9920261300 -V -v RTYPE=rt_HC -l select=1 \
#          -l walltime=72:00:00 scripts/port/rollout_client.sh
#
# Node: rt_HC (32 cores, 320 GB) is enough when the sandboxes run on a fleet: the client itself is one forwarder
# (asyncio), one dispatcher and one `harbor run` process per trial in flight (~0.3 GB RSS, mostly idle; see
# docs/port/README.md for the measured costs). Use an rt_HF node's CPUs only if you also want many local sandboxes.
#
# Client defaults (override any):
#   SERVE_LOCAL=0  SANDBOX=hpcsb  CAPTURE=1 (the launchers pass CAPTURE explicitly: 0 on the default stack, where the
#                                            experience service replaces the spool; 1 on the old path)
#   MSL_VENV / MSL_DOTENV   python env (harbor, httpx, aiohttp) and the .env with the verifier keys; default: this
#                           checkout's .venv / .env, else those of the main checkout when this is a git worktree
#   HPCSB_FLEET_SPEC        fleet.json (sandbox fleet on rt_HC hosts; port/sandbox). Unset: all pods on this node
#   HPCSB_LOCAL_SLOTS       pods on this node besides the fleet (default 0 with a fleet)
#   HPCSB_MAX_STARTING      trials of this job between "start sandbox" and "agent set up" at once. Default: 8 without
#                           a fleet (the node's own pods); with a fleet, hosts x 16 (each host gates its own starts)
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "$0")/../.." && pwd)}}"
cd "$REPO_ROOT"
export REPO_ROOT
log() { echo "[client $(date +%H:%M:%S)] $*"; }

export SERVE_LOCAL="${SERVE_LOCAL:-0}" SANDBOX="${SANDBOX:-hpcsb}" CAPTURE="${CAPTURE:-1}"
if [ "$SERVE_LOCAL" != 0 ]; then log "rollout_client.sh is the SERVE_LOCAL=0 job; use scripts/rollout.sh to serve locally"; exit 1; fi
if [ -z "${POOL_SPEC:-}" ] && [ -z "${UPSTREAM_URL:-}" ]; then log "set POOL_SPEC (pool.json) or UPSTREAM_URL"; exit 1; fi
if [ -n "${POOL_SPEC:-}" ] && [ ! -f "$POOL_SPEC" ]; then log "POOL_SPEC $POOL_SPEC not found"; exit 1; fi

# Python env: a worktree has no .venv/.env of its own; use the main checkout's (read only; nothing here syncs it).
MAIN_CHECKOUT="$(cd "$(git rev-parse --git-common-dir 2>/dev/null || echo .git)/.." 2>/dev/null && pwd || echo "$REPO_ROOT")"
if [ -z "${MSL_VENV:-}" ]; then
  if [ -x .venv/bin/python ]; then MSL_VENV="$REPO_ROOT/.venv"; else MSL_VENV="$MAIN_CHECKOUT/.venv"; fi
fi
if [ -z "${MSL_DOTENV:-}" ]; then
  if [ -f .env ]; then MSL_DOTENV="$REPO_ROOT/.env"; else MSL_DOTENV="$MAIN_CHECKOUT/.env"; fi
fi
export MSL_VENV MSL_DOTENV
"$MSL_VENV/bin/python" -c "import httpx, aiohttp, websockets, harbor" \
  || { log "MSL_VENV=$MSL_VENV lacks httpx/aiohttp/websockets/harbor"; exit 1; }

# Sandboxes: a fleet, or this node's own pods.
if [ -n "${HPCSB_FLEET_SPEC:-}" ]; then
  [ -f "$HPCSB_FLEET_SPEC" ] || { log "HPCSB_FLEET_SPEC $HPCSB_FLEET_SPEC not found"; exit 1; }
  export HPCSB_LOCAL_SLOTS="${HPCSB_LOCAL_SLOTS:-0}"
  read -r FLEET_HOSTS FLEET_SLOTS FLEET_STARTING < <(python3 -c '
import json, sys
s = json.load(open(sys.argv[1]))
print(s.get("hosts", 0), s.get("slots_per_host", 96), (s.get("provider_options") or {}).get("max_starting", 16))' "$HPCSB_FLEET_SPEC")
  MAX_STARTING_GIVEN="${HPCSB_MAX_STARTING:-}"
  export HPCSB_MAX_STARTING="${HPCSB_MAX_STARTING:-$(( FLEET_HOSTS * FLEET_STARTING + HPCSB_LOCAL_SLOTS ))}"
  CAPACITY=$(( FLEET_HOSTS * FLEET_SLOTS + HPCSB_LOCAL_SLOTS ))
  log "fleet ${HPCSB_FLEET_SPEC}: ${FLEET_HOSTS} hosts x ${FLEET_SLOTS} slots + ${HPCSB_LOCAL_SLOTS} local = ${CAPACITY} sandboxes; max starting ${HPCSB_MAX_STARTING}"
  # Mixed pools (docs/labsel/DESIGN.md §8): the GPU fleet's slots and start caps count too (one start gate per node).
  if [ -n "${HPCSB_FLEET_SPEC_GPU:-}" ]; then
    [ -f "$HPCSB_FLEET_SPEC_GPU" ] || { log "HPCSB_FLEET_SPEC_GPU $HPCSB_FLEET_SPEC_GPU not found"; exit 1; }
    read -r G_HOSTS G_SLOTS G_STARTING < <(python3 -c '
import json, sys
s = json.load(open(sys.argv[1]))
print(s.get("hosts", 0), s.get("slots_per_host", 8), (s.get("provider_options") or {}).get("max_starting", 16))' "$HPCSB_FLEET_SPEC_GPU")
    [ -z "$MAX_STARTING_GIVEN" ] && export HPCSB_MAX_STARTING=$(( HPCSB_MAX_STARTING + G_HOSTS * G_STARTING ))
    CAPACITY=$(( CAPACITY + G_HOSTS * G_SLOTS ))
    log "GPU fleet ${HPCSB_FLEET_SPEC_GPU}: ${G_HOSTS} hosts x ${G_SLOTS} slots (${LAB_INFLIGHT_GPU:-?} GPU-task trials in flight); total ${CAPACITY} sandboxes; max starting ${HPCSB_MAX_STARTING}"
  fi
else
  export HPCSB_MAX_STARTING="${HPCSB_MAX_STARTING:-8}"
  CAPACITY="$(nproc)"
  log "no fleet: every sandbox runs on this node ($(nproc) cores, $(free -g | awk '/Mem:/{print $2}') GB)"
fi
if [ "${DISPATCH_MAX_CONCURRENT:-2}" -gt "$CAPACITY" ]; then
  log "WARNING: DISPATCH_MAX_CONCURRENT=${DISPATCH_MAX_CONCURRENT} > sandbox capacity ${CAPACITY}: extra trials wait for slots"
fi

# Hundreds of trials: each `harbor run` child, its log file and every in-flight model call (forwarder socket +
# upstream connection) hold descriptors. Raise the soft limit to the hard one.
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
log "open files limit $(ulimit -n); venv ${MSL_VENV}"
exec bash scripts/rollout.sh
