#!/usr/bin/env bash
# Lab run on the service architecture (docs/port/README.md): sandbox fleet (rt_HC) + SGLang pool (rt_HF, router) +
# trainer (rt_HF, unchanged scripts/trainer.sh) + rollout client (rt_HC, scripts/port/rollout_client.sh).
# Ported from ~/wbq/launch_lab.sh (the lab-s1 config); every value below is an overridable default.
#
#   scripts/port/launch_lab.sh start    # fleet + pool up (idempotent), then qsub trainer + client
#   scripts/port/launch_lab.sh dry-run  # (= start --dry-run) print the resolved settings and checks; no qsub, no writes
#   scripts/port/launch_lab.sh status   # jobs, fleet, pool, dispatcher status line, spool, trainer progress
#   scripts/port/launch_lab.sh stop [--drain] [--services]
#        default: qdel client (SIGTERM: running trials are stopped, sandboxes released) and trainer
#        --drain: no new trials; the client ends once the running rounds finish, then the trainer is stopped
#        --services: also stop the fleet and the pool (they may be shared with evals: off by default)
#
# Only qsub, file writes and HTTP status calls: fine from the login node.
#
# Defaults (docs/port/README.md "Defaults and opt-outs"): the new stack. With no switch set a run is
#   TRAINER_BACKEND=platoon      the Trainer (platoon algorithm + miles-tinker engine) on lent pool nodes
#   DISPATCH_AGENT_KIND=external the external Harbor LabAgent (src/agents/lab_openhands_agent.py, MSL_EXT_VENV)
#   EXPERIENCE=1 + RUN_CONFIG    the experience service; credit, loss norm (experiment), version shift (-1), batch,
#                                steps, lr, KL come from the run config (configs/runs/<name>.yaml; required)
#   CAPTURE=0                    no forwarder spool (CAPTURE=1: the shadow spool, deprecated)
# Opt-out (the old path, unchanged): TRAINER_BACKEND=miles; DISPATCH_AGENT_KIND then defaults to installed, EXPERIENCE to
# 0 and CAPTURE to 1 (each can still be set explicitly, e.g. the C4 arm A mix: platoon + installed + EXPERIENCE=0).
# LoRA (LORA_RANK, a *_lora MEGATRON_MODEL_TYPE, or a pool spec with "msl": {"lora": true} / engine_args enable-lora):
# miles-tinker cannot push LoRA adapters to lent engines, so TRAINER_BACKEND=platoon is refused; set
# TRAINER_BACKEND=miles (never switched silently).
#
# Trainer: TRAINER_KIND (alias TRAINER_BACKEND)=miles (opt-out: scripts/trainer.sh, MILES; the client's weight watcher swaps each
# LATEST into the pool) or platoon (default; docs/port/platoon-lend.md: the pool's LEND_NODES (default: all) are lent to the run
# id BACKEND_RUN_ID (default msl-backend-$NAME) with `pool.sh lend`; a trainer engine (miles-tinker) in external mode trains and
# pushes disk-delta weights into those engines; the client runs NO weight watcher and its forwarder routes to the lent
# engines only (FWD_INCLUDE_LENT_TO). The pool spec needs "msl": {"single_key": true}. The trainer job is
# BACKEND_SCRIPT (default scripts/port/backend.pbs: the Trainer: miles-tinker engine + platoon algorithm + HF exporter, docs/port/platoon-c3.md;
# "none": lend and client only). `stop` returns the lent nodes (unlend: base policy reloaded and verified). A trainer run dir is
# tied to one trainer (<trainer run>/BACKEND): switching trainers on one run is refused.
#
# Required:  POOL_SPEC=<pool.json> (port/pool)   Optional: HPCSB_FLEET_SPEC=<fleet.json> (port/sandbox; unset = the
# client node's own pods, i.e. at most ~ its 32 cores of sandboxes)
# Optional:  HPCSB_FLEET_SPEC_GPU=<fleet.json>: a second, shared-GPU fleet (mixed pools, docs/labsel/DESIGN.md §8); it is
# started, waited for (FLEET_MIN_HOSTS_GPU, default 1), shown and stopped with the CPU fleet. The dispatcher routes the
# LAB_GPU_TASKS there.
#
# Sizing (lab mode; R = DISPATCH_MAX_CONCURRENT rounds in flight, K/M = LAB_K/LAB_M):
#   - Sandboxes: one lab round = ONE sandbox running K (then M) experiments in parallel, each training its own models.
#     Fleet capacity counts sandboxes (slots), so a lab round is far heavier than one slot: budget ~K cores and
#     LAB_MEMORY_MB (64 GB cap) per round. On rt_HC (32 cores, 320 GB) that is ~4-5 lab rounds per host, so
#     hosts >= R / 4 (and keep the fleet's slots_per_host small, ~5, or rounds pile onto one host).
#   - Engines: concurrent model sessions ~ R x K (phase 1) and R x M (phase 2). Agent sessions spend most of their
#     time in tools, so ~8-16 sessions per 9B TP1 engine keep it busy without long queues: engines >= R x K / 8.
#     lab-s1 (rollout.sh): R=8, K=M=4 -> 32 sessions on 8 engines (DP8, one node).
#   - Trainer: an update needs ROLLOUT_BATCH_SIZE (64) phase-2 segments; a round yields ~M x 2.5 segments over
#     ~2 x LAB_EXP_MAX_SECONDS. Steps/hour ~ R x M x 2.5 / (2 x round hours) / 64: R=8 -> ~0.6 steps/h at 1 h phases;
#     R=64 (16 hosts, 32 engines = 4 pool nodes) -> ~5 steps/h, above what one trainer node does at 64 x 160k tokens,
#     so raise R only until the trainer is the bottleneck (watch spool backlog vs trainer progress in `status`).
#     SPOOL_MAX_STALENESS (4) bounds how old a segment may be: with many rounds in flight keep it >= 2 x
#     (round hours x steps/hour).
#   - Client node: one `harbor run` per round in flight (+ the lab's K threads inside the sandbox, not on the client);
#     see README "Measured client limits".
set -euo pipefail
export PATH="/opt/pbs/bin:${PATH}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
S="${MSL_STORE:-/groups/gai51740/aci18914wh/msl/runs}"
T="${TASKS:-/groups/gai51740/aci18914wh/msl/data/mle-dojo-harbor-tasks-v2-nokaggle/tasks}"
D="${DIRECTIONS:-/groups/gai51740/aci18914wh/msl/base/metric_directions_dojo_v2.json}"
NAME="${NAME:-lab-port}"                 # -> runs rollout-$NAME (client) and trainer-$NAME
ROLLOUT_RUN="rollout-${NAME}"; TRAINER_RUN="trainer-${NAME}"
STATE="${S}/${ROLLOUT_RUN}/port-launch.env"   # job ids + specs of this launch (for status/stop)
EXCLUDE="${EXCLUDE:-covid19-global-forecasting-week-2,covid19-global-forecasting-week-3,covid19-global-forecasting-week-4,demand-forecasting-kernels-only,rossmann-store-sales,walmart-recruiting-store-sales-forecasting,bike-sharing-demand,loan-default-prediction,novozymes-enzyme-stability-prediction}"
QUEUE="${QUEUE:-R9920261300}"; PROJECT="${PROJECT:-gai51740}"; WALLTIME="${WALLTIME:-72:00:00}"
log() { echo "[launch_lab $(date +%H:%M:%S)] $*"; }
# --- defaults and opt-outs (see the header) -------------------------------------------------------------------------
# *_FROM records where each value came from ("default" or "set") for dry-run and the refusals.
from_of() { if [ -n "${!1:-}" ]; then echo set; else echo default; fi; }
# TRAINER_KIND (platoon | miles) selects the Trainer; TRAINER_BACKEND is its accepted alias (older scripts, launch states).
# Internally (and in the launch state) the value is kept as TRAINER_BACKEND.
if [ -n "${TRAINER_KIND:-}" ] && [ -n "${TRAINER_BACKEND:-}" ] && [ "$TRAINER_KIND" != "$TRAINER_BACKEND" ]; then
  log "TRAINER_KIND=$TRAINER_KIND and its alias TRAINER_BACKEND=$TRAINER_BACKEND disagree: set one"; exit 2
fi
TRAINER_BACKEND="${TRAINER_KIND:-${TRAINER_BACKEND:-}}"
TRAINER_BACKEND_FROM=$(from_of TRAINER_BACKEND); DISPATCH_AGENT_KIND_FROM=$(from_of DISPATCH_AGENT_KIND)
EXPERIENCE_FROM=$(from_of EXPERIENCE); CAPTURE_FROM=$(from_of CAPTURE)
TRAINER_BACKEND="${TRAINER_BACKEND:-platoon}"
case "$TRAINER_BACKEND" in miles|platoon) ;; *) log "TRAINER_KIND (alias TRAINER_BACKEND) must be miles or platoon (got $TRAINER_BACKEND)"; exit 2 ;; esac
if [ "$TRAINER_BACKEND" = platoon ]; then
  DISPATCH_AGENT_KIND="${DISPATCH_AGENT_KIND:-external}"; EXPERIENCE="${EXPERIENCE:-1}"
else
  DISPATCH_AGENT_KIND="${DISPATCH_AGENT_KIND:-installed}"; EXPERIENCE="${EXPERIENCE:-0}"
fi
case "$DISPATCH_AGENT_KIND" in installed|external) ;; *) log "DISPATCH_AGENT_KIND must be installed or external (got $DISPATCH_AGENT_KIND)"; exit 2 ;; esac
case "$EXPERIENCE" in 0|1) ;; *) log "EXPERIENCE must be 0 or 1 (got $EXPERIENCE)"; exit 2 ;; esac
# The forwarder's spool: the old path trains from it (CAPTURE=1); the experience path never reads it, so it is off there
# unless asked for (CAPTURE=1: the shadow spool, deprecated).
if [ "$EXPERIENCE" = 1 ]; then CAPTURE="${CAPTURE:-0}"; else CAPTURE="${CAPTURE:-1}"; fi
TRAINER_KIND="$TRAINER_BACKEND"
export TRAINER_KIND TRAINER_BACKEND DISPATCH_AGENT_KIND EXPERIENCE CAPTURE
BACKEND_RUN_ID="${BACKEND_RUN_ID:-msl-backend-${NAME}}"
# Longest trainable segment, the same on both trainers (C4 A/B): the trainer engine trains at context parallel 1, so
# 131072 tokens per GPU is its longest datum; the MILES trainer (CP2) could take 160000 (scripts/trainer.sh's own
# default), but launch_lab caps it to the same 131072 so neither run sees segments the other drops.
SPOOL_MAX_TOKENS_DEFAULT=131072

# --- service controllers (other workstreams' interfaces) ----------------------------------------------------------
# Fleet: the harnessforge sandboxhost controller named by the fleet spec ("python", "harnessforge_src").
# TODO(port/sandbox): confirm this is the controller port/sandbox's HPCSB_FLEET_SPEC expects.
# fleet_ctl CMD ... acts on HPCSB_FLEET_SPEC; FLEET_SPEC=<spec> fleet_ctl ... on another fleet (the GPU one).
fleet_ctl() {
  local py src spec="${FLEET_SPEC:-$HPCSB_FLEET_SPEC}"
  py="$(python3 -c 'import json,os,sys; print(os.path.expanduser(json.load(open(sys.argv[1]))["python"]))' "$spec")"
  src="$(python3 -c 'import json,os,sys; print(os.path.expanduser(json.load(open(sys.argv[1]))["harnessforge_src"]))' "$spec")"
  PYTHONPATH="$src" "$py" -m harnessforge.sandboxhost "$1" --spec "$spec" "${@:2}"
}
# wait_fleet <spec> <min ready hosts>: until that many hosts of the fleet are ready (FLEET_WAIT seconds at most).
wait_fleet() {
  local waited=0
  until FLEET_SPEC="$1" fleet_ctl status --json 2>/dev/null | python3 -c '
import json, sys
d = json.load(sys.stdin)
hosts = d.get("hosts", d) if isinstance(d, dict) else d
ready = [h for h in (hosts.values() if isinstance(hosts, dict) else hosts) if isinstance(h, dict) and h.get("status") == "ready"]
sys.exit(0 if len(ready) >= int(sys.argv[1]) else 1)' "$2"; do
    [ "$waited" -ge "${FLEET_WAIT:-1800}" ] && { log "fewer than $2 hosts of fleet $1 ready after ${waited}s"; return 1; }
    sleep 30; waited=$((waited + 30))
  done
  log "fleet $1: >= $2 hosts ready"
}
# Pool: scripts/port/pool.sh {start|status|stop|load} with POOL_SPEC in the environment.
# (pool.sh reads POOL_SPEC from the environment; readiness is `pool.sh wait`.)
pool_ctl() {
  [ -f scripts/port/pool.sh ] || { log "scripts/port/pool.sh missing: merge port/pool first"; return 2; }
  POOL_SPEC="$POOL_SPEC" bash scripts/port/pool.sh "$@"
}

submit_trainer() {
  TRAINER_JOB=$(env SPOOL_EXCLUDE_TASKS="$EXCLUDE" SPOOL_SATURATED="@${SATURATED:-/groups/gai51740/aci18914wh/msl/base/saturated_tasks_dojo.json}" CRITIC_FREE="${CRITIC_FREE:-1}" OBSERVE_ENTROPY="${OBSERVE_ENTROPY:-1}" \
    MILES_SIF="${MILES_SIF:-/home/aci18914wh/mho-model-harness-optimization/miles.sif}" RUN_NAME="$TRAINER_RUN" \
    SPOOL_DIR="${S}/${ROLLOUT_RUN}/spool" SPOOL_TASKS_DIR="$T" SCORE_KEYS_DIR="$T" METRIC_DIRECTIONS="$D" \
    ATTEMPTS="${ATTEMPTS:-3}" NUM_ROLLOUT="${NUM_ROLLOUT:-40}" SAVE_INTERVAL="${SAVE_INTERVAL:-2}" KEEP_CKPT="${KEEP_CKPT:-3}" \
    KEEP_HF_EVERY="${KEEP_HF_EVERY:-10}" ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}" GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}" \
    LR="${LR:-2e-6}" SPOOL_MAX_STALENESS="${SPOOL_MAX_STALENESS:-4}" SPOOL_REWARD="${SPOOL_REWARD:-lab}" SPOOL_TRUNC_REWARD=none SPOOL_EPISODE_BUDGET=0 \
    SPOOL_MAX_TOKENS="${SPOOL_MAX_TOKENS:-$SPOOL_MAX_TOKENS_DEFAULT}" ${SEED:+SEED="$SEED"} \
    qsub -N "$TRAINER_RUN" -j oe -o logs/ -P "$PROJECT" -q "$QUEUE" -V -v RTYPE=rt_HF -l select=1 -l walltime="$WALLTIME" scripts/trainer.sh)
  log "trainer ${TRAINER_JOB}"
}

# --- TRAINER_BACKEND=platoon (docs/port/platoon-lend.md) -----------------------------------------------------------
# lend_nodes: LEND_NODES (space-separated node indices; default every node of the pool spec) -> BACKEND_RUN_ID.
lend_nodes() {
  local nodes args=()
  nodes="${LEND_NODES:-$(python3 -c 'import json,sys; print(*range(int(json.load(open(sys.argv[1]))["spec"]["nodes"])))' "$POOL_SPEC")}"
  for n in $nodes; do args+=(--node "$n"); done
  log "lend: pool nodes ${nodes} -> ${BACKEND_RUN_ID} (rollout.json in ${S}/${TRAINER_RUN})"
  pool_ctl lend --to "$BACKEND_RUN_ID" "${args[@]}" --run-dir "${S}/${TRAINER_RUN}" --on-restart latest >/dev/null
}
unlend_nodes() {
  log "unlend: nodes lent to ${BACKEND_RUN_ID} back to the pool (base policy reloaded + verified)"
  pool_ctl unlend --to "$BACKEND_RUN_ID" --run-dir "${S}/${TRAINER_RUN}" >/dev/null
}
# The Trainer job (miles-tinker engine + platoon algorithm; scripts/port/backend.pbs, docs/port/platoon-c3.md). It gets the
# trainer's spool / credit settings exactly as submit_trainer passes them to the MILES trainer. BACKEND_SCRIPT=none:
# no trainer job (lend + client only; the lent engines serve the base).
start_backend() {
  local script="${BACKEND_SCRIPT:-scripts/port/backend.pbs}"
  if [ "$script" = none ]; then
    TRAINER_JOB=""
    log "platoon: BACKEND_SCRIPT=none: no trainer job; the lent engines serve the base"
    return 0
  fi
  [ -f "$script" ] || { log "BACKEND_SCRIPT $script not found"; return 1; }
  # the experience path's settings are in its run config: no SPOOL_LAB_* reaches its trainer algorithm (it refuses them)
  local unset_lab=()
  if [ "${EXPERIENCE:-0}" = 1 ]; then for v in $(compgen -e | grep '^SPOOL_LAB_' || true); do unset_lab+=(-u "$v"); done; fi
  TRAINER_JOB=$(env "${unset_lab[@]}" ROLLOUT_JSON="${S}/${TRAINER_RUN}/rollout.json" BACKEND_RUN_ID="$BACKEND_RUN_ID" RUN_NAME="$TRAINER_RUN" \
    TRAINER_DIR="${S}/${TRAINER_RUN}" SPOOL_DIR="${S}/${ROLLOUT_RUN}/spool" POOL_SPEC="$POOL_SPEC" MSL_REPO="$REPO" \
    SPOOL_EXCLUDE_TASKS="$EXCLUDE" SPOOL_SATURATED="@${SATURATED:-/groups/gai51740/aci18914wh/msl/base/saturated_tasks_dojo.json}" \
    SPOOL_TASKS_DIR="$T" SCORE_KEYS_DIR="$T" METRIC_DIRECTIONS="$D" \
    NUM_ROLLOUT="${NUM_ROLLOUT:-40}" ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}" GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}" \
    LR="${LR:-2e-6}" KL_COEF="${KL_COEF:-0.01}" SPOOL_MAX_STALENESS="${SPOOL_MAX_STALENESS:-4}" SPOOL_REWARD="${SPOOL_REWARD:-lab}" \
    SPOOL_TRUNC_REWARD=none SPOOL_EPISODE_BUDGET=0 SPOOL_MAX_TOKENS="${SPOOL_MAX_TOKENS:-$SPOOL_MAX_TOKENS_DEFAULT}" WALLTIME="$WALLTIME" \
    SPOOL_LOSS_NORM="${SPOOL_LOSS_NORM:-experiment}" SPOOL_VERSION_SHIFT="${SPOOL_VERSION_SHIFT:--1}" \
    ${SEED:+SEED="$SEED"} \
    qsub -N "$TRAINER_RUN" -j oe -o logs/ -P "$PROJECT" -q "$QUEUE" -V -v RTYPE=rt_HF -l select=1 -l walltime="$WALLTIME" "$script")
  log "Trainer (miles-tinker engine + platoon algorithm) ${TRAINER_JOB}"
}
# --- EXPERIENCE=1 (default; docs/agents/EXPERIENCE_AND_CREDIT.md): the experience service replaces the spool ---------
# The service (its own always-on rt_HC job over EXPERIENCE_STORE; started if not up) gets the run rollout-$NAME; the
# external agent (DISPATCH_AGENT_KIND=external) streams its calls there and the Harbor plugin posts outcomes; the
# Trainer job runs src.experience.frontend (ExperienceWorkflow + the run config's credit estimator, `credit: lab` =
# LabCreditEstimator) as FRONTEND_CMD.
EXP_PY="${EXPERIENCE_PY:-/home/aci18914wh/hf-dev/train/platoon-msl-venv/bin/python}"
EXP_STORE="${EXPERIENCE_STORE:-/groups/gai51740/aci18914wh/msl/experience/${NAME}}"

# lora_reason: why this run is LoRA (empty: it is not). LORA_RANK / MEGATRON_MODEL_TYPE (the MILES trainer's LoRA
# switches, run_q36*.sh) or the pool spec ("msl": {"lora": true}: adapters hot-loaded; engine_args enable-lora).
lora_reason() {
  if [ -n "${LORA_RANK:-}" ] && [ "${LORA_RANK}" != 0 ]; then echo "LORA_RANK=${LORA_RANK}"; return; fi
  case "${MEGATRON_MODEL_TYPE:-}" in *_lora|*-lora) echo "MEGATRON_MODEL_TYPE=${MEGATRON_MODEL_TYPE}"; return ;; esac
  if [ -f "${POOL_SPEC:-}" ]; then
    python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
ea = (d.get("spec") or {}).get("engine_args") or {}
if (d.get("msl") or {}).get("lora"): print("pool spec msl.lora")
elif ea.get("enable-lora") or ea.get("enable_lora"): print("pool spec engine_args enable-lora")' "$POOL_SPEC" 2>/dev/null || true
  fi
  return 0
}

# require_full_ft_for_lent_pool: the temporary LoRA guard (the only place it lives). The miles-tinker Trainer cannot yet
# push LoRA adapters into lent SGLang engines, so a LoRA run on TRAINER_BACKEND=platoon is refused (never switched
# silently to miles). TODO(LoRA lending): remove or relax this check when miles-tinker LoRA adapter push into lent engines
# lands (the separate LoRA-lending workstream); TRAINER_BACKEND=miles keeps the old MILES LoRA path either way.
require_full_ft_for_lent_pool() {
  [ "$TRAINER_BACKEND" = platoon ] || return 0
  local why
  why=$(lora_reason)
  [ -n "$why" ] || return 0
  log "REFUSED: this is a LoRA run ($why) and TRAINER_KIND=platoon ($TRAINER_BACKEND_FROM): the miles-tinker" \
      "Trainer cannot push LoRA adapters to lent engines (yet: LoRA lending is in progress). Set TRAINER_KIND=miles (or its alias TRAINER_BACKEND=miles)" \
      "(the MILES trainer + weight watcher, installed agent, spool) for LoRA runs; the launcher does not switch it for you."
  return 1
}

# check_stack: the refusals of start / dry-run (no side effects). Returns 1 with a message on the first problem.
check_stack() {
  : "${POOL_SPEC:?set POOL_SPEC=<pool.json> (scripts/port/pool.sh)}"
  [ -f "$POOL_SPEC" ] || { log "POOL_SPEC $POOL_SPEC not found"; return 1; }
  require_full_ft_for_lent_pool || return 1
  if [ "$TRAINER_BACKEND" = platoon ]; then
    python3 -c 'import json,sys; sys.exit(0 if (json.load(open(sys.argv[1])).get("msl") or {}).get("single_key") else 1)' "$POOL_SPEC" \
      || { log "TRAINER_KIND=platoon ($TRAINER_BACKEND_FROM) needs a pool spec with \"msl\": {\"single_key\": true} (miles sends one key); POOL_SPEC=$POOL_SPEC has none (or opt out: TRAINER_KIND=miles (alias TRAINER_BACKEND))"; return 1; }
  fi
  if [ "$EXPERIENCE" = 1 ]; then
    [ "$TRAINER_BACKEND" = platoon ] || { log "EXPERIENCE=1 needs TRAINER_KIND=platoon (alias TRAINER_BACKEND; with miles set EXPERIENCE=0 too)"; return 1; }
    [ "$DISPATCH_AGENT_KIND" = external ] || { log "EXPERIENCE=1 needs DISPATCH_AGENT_KIND=external (the installed agent: EXPERIENCE=0)"; return 1; }
    [ -f "${RUN_CONFIG:-}" ] || { log "the default path (EXPERIENCE=1) needs RUN_CONFIG=configs/runs/<name>.yaml, e.g. configs/runs/labsel1.yaml (docs/agents/EXPERIENCE_AND_CREDIT.md §3.10; got '${RUN_CONFIG:-}'); or opt out: TRAINER_KIND=miles (alias TRAINER_BACKEND)"; return 1; }
  fi
  if [ "$DISPATCH_AGENT_KIND" = external ]; then
    local ev="${MSL_EXT_VENV:-$HOME/msl-ext-venv}"
    [ -x "$ev/bin/harbor" ] || { log "DISPATCH_AGENT_KIND=external needs the external agent's venv: $ev/bin/harbor missing (scripts/port/mk_ext_venv.sh; or DISPATCH_AGENT_KIND=installed)"; return 1; }
  fi
}

# experience_trainer_env <resolved config>: the Trainer job's settings from the run config (start and restart-trainer).
experience_trainer_env() {
  local rc
  rc=$(PYTHONPATH="$REPO" "$EXP_PY" -m src.experience.runconfig shell --config "$1") || { log "run config $1 invalid"; return 1; }
  eval "$rc"
  # the Trainer job reads KL_COEF; the steps / batch go to its logs and the trainer's NUM_ROLLOUT, from the config
  export KL_COEF NUM_ROLLOUT="$RC_STEPS" GLOBAL_BATCH_SIZE="$RC_BATCH" ROLLOUT_BATCH_SIZE="$RC_BATCH"
  export FRONTEND_CMD="${EXP_PY} -m src.experience.frontend --run-dir \$TRAINER_DIR/backend --config $1"
}

start_experience() {
  [ "${EXPERIENCE:-0}" = 1 ] || return 0
  local rc
  rc=$(PYTHONPATH="$REPO" "$EXP_PY" -m src.experience.runconfig shell --config "$RUN_CONFIG") || { log "run config $RUN_CONFIG invalid"; return 1; }
  eval "$rc"
  EXP_STORE="${RC_STORE:-$EXP_STORE}"
  mkdir -p "$EXP_STORE"
  if ! PYTHONPATH="$REPO" "$EXP_PY" -m src.experience.admin wait --store "$EXP_STORE" --timeout 5 >/dev/null 2>&1; then
    EXPERIENCE_JOB=$(qsub -N "exp-${NAME}" -j oe -o logs/ -P "$PROJECT" -q "$QUEUE" -v RTYPE=rt_HC,EXPERIENCE_STORE="$EXP_STORE",MSL_REPO="$REPO" \
      -l select=1 -l walltime="${EXPERIENCE_WALLTIME:-72:00:00}" scripts/experience/service.pbs)
    log "experience service job ${EXPERIENCE_JOB} (store $EXP_STORE)"
  fi
  local url cfg tok
  url=$(PYTHONPATH="$REPO" "$EXP_PY" -m src.experience.admin wait --store "$EXP_STORE" --timeout "${EXPERIENCE_WAIT:-1800}") \
    || { log "experience service not up"; return 1; }
  cfg=$(printf '{"version_shift": %s, "max_staleness": %s, "critic_only_steps": %s, "ready_policy": "lab_peers", "ready_options": %s, "kinds": %s}' \
    "$RC_VERSION_SHIFT" "$RC_MAX_STALENESS" "$RC_CRITIC_ONLY" "$RC_READY" "$RC_KINDS")
  tok=$(PYTHONPATH="$REPO" "$EXP_PY" -m src.experience.admin create --store "$EXP_STORE" --run "$ROLLOUT_RUN" --config "$cfg") \
    || { log "experience run $ROLLOUT_RUN not created"; return 1; }
  # the resolved run config, recorded in the run dirs: what the trainer algorithm reads
  mkdir -p "${S}/${ROLLOUT_RUN}" "${S}/${TRAINER_RUN}"
  RESOLVED_CONFIG="${S}/${TRAINER_RUN}/run-config.yaml"
  PYTHONPATH="$REPO" "$EXP_PY" -m src.experience.runconfig resolve --config "$RUN_CONFIG" --out "$RESOLVED_CONFIG" \
    --url "$url" --run "$ROLLOUT_RUN" --token-file "$tok" --store "$EXP_STORE" >/dev/null || return 1
  cp "$RESOLVED_CONFIG" "${S}/${ROLLOUT_RUN}/run-config.yaml"
  # the Harbor plugin's outcome settings (rollout side; stage 2 moves it to the config too)
  local labenv="${S}/${ROLLOUT_RUN}/experience-lab-env.json"
  PYTHONPATH="$REPO" "$EXP_PY" -m src.experience.runconfig plugin-env --config "$RESOLVED_CONFIG" --out "$labenv" \
    --rollout-dir "${S}/${ROLLOUT_RUN}" --exclude "$EXCLUDE" >/dev/null || return 1
  export DISPATCH_EXPERIENCE_URL="$url" DISPATCH_EXPERIENCE_RUN="$ROLLOUT_RUN" DISPATCH_EXPERIENCE_TOKEN_FILE="$tok" DISPATCH_EXPERIENCE_LAB_ENV="$labenv"
  experience_trainer_env "$RESOLVED_CONFIG" || return 1
  log "experience: $url run $ROLLOUT_RUN; config $RUN_CONFIG -> $RESOLVED_CONFIG ($RC_STEPS steps x $RC_BATCH experiences)"
}
check_backend_marker() {
  local m="${S}/${TRAINER_RUN}/BACKEND"
  if [ -s "$m" ] && [ "$(cat "$m")" != "$TRAINER_BACKEND" ]; then
    log "${S}/${TRAINER_RUN} belongs to TRAINER_KIND=$(cat "$m"), not $TRAINER_BACKEND: one run never has two trainers (use another NAME)"
    return 1
  fi
}

# dry_run: the resolved settings and the checks of `start`, without qsub, pool / fleet / service calls or file writes.
# Exit 0 = `start` would go ahead with these settings (job and service availability aside).
dry_run() {
  local ok=0
  echo "launch_lab dry-run: NAME=$NAME (runs $ROLLOUT_RUN, $TRAINER_RUN)"
  echo "  TRAINER_KIND=$TRAINER_BACKEND ($TRAINER_BACKEND_FROM; alias TRAINER_BACKEND)"
  echo "  DISPATCH_AGENT_KIND=$DISPATCH_AGENT_KIND ($DISPATCH_AGENT_KIND_FROM)"
  echo "  EXPERIENCE=$EXPERIENCE ($EXPERIENCE_FROM)"
  echo "  CAPTURE=$CAPTURE ($CAPTURE_FROM)"
  echo "  POOL_SPEC=${POOL_SPEC:-}"
  echo "  HPCSB_FLEET_SPEC=${HPCSB_FLEET_SPEC:-}${HPCSB_FLEET_SPEC_GPU:+ HPCSB_FLEET_SPEC_GPU=$HPCSB_FLEET_SPEC_GPU}"
  echo "  LORA=$(lora_reason)"
  if [ "$TRAINER_BACKEND" = platoon ]; then
    echo "  trainer job: ${BACKEND_SCRIPT:-scripts/port/backend.pbs} (Trainer: miles-tinker engine + platoon algorithm) on lent nodes ${LEND_NODES:-all} -> $BACKEND_RUN_ID; no weight watcher"
  else
    echo "  trainer job: scripts/trainer.sh (MILES); weight watcher LATEST -> pool"
  fi
  if [ "$EXPERIENCE" = 1 ]; then
    echo "  RUN_CONFIG=${RUN_CONFIG:-}"
    echo "  trainer algorithm: src.experience.frontend (ExperienceWorkflow) on the experience service (store $EXP_STORE)"
    if [ -f "${RUN_CONFIG:-}" ] && [ -x "$EXP_PY" ]; then
      PYTHONPATH="$REPO" "$EXP_PY" - "$RUN_CONFIG" <<'PY' || ok=1
import sys
from src.experience import runconfig as R
try:
    c = R.load(sys.argv[1])
except R.RunConfigError as e:
    sys.exit(f"  run config: {e}")
t, o = c["trainer"], c["credit"]["options"]
print(f"  credit: {c['credit']['estimator']} ({R.estimator_ref(c)})")
print(f"  trainer: steps {t['steps']}, batch_experiences {t['batch_experiences']}, lr {t['lr']}, kl_coef {t['kl_coef']}, "
      f"max_staleness {t['max_staleness']}, loss_norm {t['loss_norm']}, version_shift {t['version_shift']}, "
      f"max_tokens {t['max_tokens']}")
print("  credit options: " + ", ".join(f"{k} {o[k]}" for k in ("alpha", "frontier_ref", "frontier_k", "normalize",
                                                               "reward_split", "selector") if k in o))
PY
    elif [ -f "${RUN_CONFIG:-}" ]; then
      echo "  (run config not parsed: EXPERIENCE_PY $EXP_PY missing)"
    fi
  elif [ "$TRAINER_BACKEND" = platoon ]; then
    echo "  trainer algorithm: src.platoon_spool.frontend (SpoolWorkflow, deprecated) on the spool; SPOOL_LOSS_NORM=${SPOOL_LOSS_NORM:-experiment} SPOOL_VERSION_SHIFT=${SPOOL_VERSION_SHIFT:--1}"
  fi
  check_stack || ok=1
  check_backend_marker || ok=1
  echo "dry-run: $([ "$ok" = 0 ] && echo OK || echo REFUSED)"
  return "$ok"
}

start() {
  case "${1:-}" in --dry-run) dry_run; exit $? ;; "") ;; *) log "unknown option $1"; exit 2 ;; esac
  check_stack || exit 1
  check_backend_marker || exit 1
  # A "local" launcher starts the engines where the controller runs: only inside a GPU job (smoke_pool.sh), never
  # from the login node, which is where this launcher usually runs. Use a PBS spec (msl-pool.json, msl-pool-1node-smoke.json).
  if [ -z "${PBS_JOBID:-}" ] && python3 -c 'import json,sys; sys.exit(0 if (json.load(open(sys.argv[1]))["spec"].get("launcher") or {}).get("kind") == "local" else 1)' "$POOL_SPEC"; then
    log "POOL_SPEC $POOL_SPEC uses the local launcher (engines on this node); outside a job use a PBS pool spec"; exit 1
  fi
  if [ -f "$STATE" ]; then
    local want_backend="$TRAINER_BACKEND" want_run="$BACKEND_RUN_ID" want_exp="$EXPERIENCE" want_store="$EXP_STORE"
    local want_kind="$DISPATCH_AGENT_KIND" want_capture="$CAPTURE"
    # shellcheck disable=SC1090
    . "$STATE"
    # this start's choices, not the previous launch's
    TRAINER_BACKEND="$want_backend"; BACKEND_RUN_ID="$want_run"; EXPERIENCE="$want_exp"; EXP_STORE="$want_store"
    DISPATCH_AGENT_KIND="$want_kind"; CAPTURE="$want_capture"
    for j in ${CLIENT_JOB:-} ${TRAINER_JOB:-}; do
      qstat "$j" >/dev/null 2>&1 && { log "$NAME already running (job $j); stop it first or set NAME"; exit 1; }
    done
  fi
  # 1. Fleet (optional) and pool: start is idempotent; then wait until usable.
  if [ -n "${HPCSB_FLEET_SPEC:-}" ]; then
    log "fleet: start ${HPCSB_FLEET_SPEC}"
    fleet_ctl start --no-wait
  else
    log "no HPCSB_FLEET_SPEC: sandboxes run on the client node only"
  fi
  if [ -n "${HPCSB_FLEET_SPEC_GPU:-}" ]; then
    log "GPU fleet: start ${HPCSB_FLEET_SPEC_GPU}"
    FLEET_SPEC="$HPCSB_FLEET_SPEC_GPU" fleet_ctl start --no-wait
  fi
  # A resumed run must serve the trainer's latest weights, not the base as v0 (pool.sh start --from-latest).
  # (platoon: the engines start on the base; the trainer engine replays its own deltas)
  local from=()
  [ "$TRAINER_BACKEND" = miles ] && [ -s "$S/trainer-$NAME/LATEST" ] && from=(--from-latest "$S/trainer-$NAME/LATEST")
  log "pool: start ${POOL_SPEC} ${from[*]}"
  # An already running pool (e.g. shared with an eval) is used as is: start refuses an existing pool.
  pool_ctl start --no-wait "${from[@]}" || log "pool start refused (already running?); waiting for the running pool"
  # `pool.sh status` always exits 0; `wait` blocks until every engine is routed and serving.
  timeout "${POOL_WAIT:-2400}" bash -c 'POOL_SPEC="$0" bash scripts/port/pool.sh wait' "$POOL_SPEC" >/dev/null \
    || { log "pool not serving after ${POOL_WAIT:-2400}s; see: POOL_SPEC=$POOL_SPEC scripts/port/pool.sh status"; exit 1; }
  log "pool serving"
  if [ -n "${HPCSB_FLEET_SPEC:-}" ]; then
    wait_fleet "$HPCSB_FLEET_SPEC" "${FLEET_MIN_HOSTS:-1}" || exit 1
  fi
  if [ -n "${HPCSB_FLEET_SPEC_GPU:-}" ]; then
    wait_fleet "$HPCSB_FLEET_SPEC_GPU" "${FLEET_MIN_HOSTS_GPU:-1}" || exit 1
  fi
  mkdir -p "${S}/${ROLLOUT_RUN}" "${S}/${TRAINER_RUN}" logs
  echo "$TRAINER_BACKEND" > "${S}/${TRAINER_RUN}/BACKEND"
  # 2. Trainer. miles: unchanged scripts/trainer.sh (reads the client's spool, publishes LATEST). platoon: lend the
  #    pool nodes first (out of the router, drained, checked), then the trainer engine attaches to them.
  local watch_env=(LATEST_FILE="${S}/${TRAINER_RUN}/LATEST")
  start_experience || exit 1
  if [ "$TRAINER_BACKEND" = platoon ]; then
    lend_nodes || { log "lend failed; see ${S}/${TRAINER_RUN}/rollout.json"; exit 1; }
    start_backend || { unlend_nodes || true; exit 1; }
    watch_env=(FWD_INCLUDE_LENT_TO="$BACKEND_RUN_ID")
  else
    submit_trainer
  fi
  # 3. Client (CPU): forwarder -> pool, weight watcher (LATEST -> pool), dispatcher (lab rounds) -> fleet.
  #    DISPATCH_AGENT_KIND / CAPTURE as resolved above (default: external agent, no forwarder spool).
  CLIENT_JOB=$(env DISPATCH_AGENT_KIND="$DISPATCH_AGENT_KIND" CAPTURE="$CAPTURE" \
    DISPATCH_EXCLUDE="$EXCLUDE" SANDBOX=hpcsb DISPATCH_LAB=1 LAB_K="${LAB_K:-4}" LAB_M="${LAB_M:-4}" \
    LAB_EXP_MAX_ITER="${LAB_EXP_MAX_ITER:-200}" LAB_EXP_MAX_SECONDS="${LAB_EXP_MAX_SECONDS:-3600}" LAB_MEMORY_MB="${LAB_MEMORY_MB:-65536}" LAB_DIRECTIONS="$D" \
    RUN_NAME="$ROLLOUT_RUN" DISPATCH_STOP_AFTER_VALIDATES=0 DISPATCH_TASKS="${DISPATCH_TASKS:-all}" DISPATCH_TASKS_DIR="$T" SCORE_KEYS_DIR="$T" DISPATCH_SHUFFLE=1 \
    AGENT_TIMEOUT_MULTIPLIER="${AGENT_TIMEOUT_MULTIPLIER:-2}" TRIAL_MAX_SECONDS="${TRIAL_MAX_SECONDS:-18000}" EPISODE_BUDGET=0 MAX_ITERATIONS=500 TRIAL_MAX_STEPS=500 \
    DISPATCH_TRIAL_TIMEOUT="${DISPATCH_TRIAL_TIMEOUT:-21600}" DISPATCH_ROUNDS=0 DISPATCH_MAX_CONCURRENT="${ROUNDS_IN_FLIGHT:-8}" DISPATCH_LAUNCH_BATCH="${DISPATCH_LAUNCH_BATCH:-16}" \
    CONDENSER_MAX_EVENTS=120 MAX_GEN_TOKENS=16384 TERMINAL_MAX_TIMEOUT="${TERMINAL_MAX_TIMEOUT:-600}" "${watch_env[@]}" \
    POOL_SPEC="$POOL_SPEC" ${HPCSB_FLEET_SPEC:+HPCSB_FLEET_SPEC="$HPCSB_FLEET_SPEC"} ${HPCSB_LOCAL_SLOTS:+HPCSB_LOCAL_SLOTS="$HPCSB_LOCAL_SLOTS"} \
    ${HPCSB_FLEET_SPEC_GPU:+HPCSB_FLEET_SPEC_GPU="$HPCSB_FLEET_SPEC_GPU"} \
    ${SEED:+SEED="$SEED"} \
    qsub -N "$ROLLOUT_RUN" -j oe -o logs/ -P "$PROJECT" -q "$QUEUE" -V -v RTYPE=rt_HC -l select=1 -l walltime="$WALLTIME" scripts/port/rollout_client.sh)
  log "client ${CLIENT_JOB}"
  umask 077
  cat > "$STATE" <<EOS
CLIENT_JOB=${CLIENT_JOB%%.*}
TRAINER_JOB=${TRAINER_JOB%%.*}
TRAINER_BACKEND=${TRAINER_BACKEND}
BACKEND_RUN_ID=${BACKEND_RUN_ID}
POOL_SPEC=${POOL_SPEC}
HPCSB_FLEET_SPEC=${HPCSB_FLEET_SPEC:-}
HPCSB_FLEET_SPEC_GPU=${HPCSB_FLEET_SPEC_GPU:-}
STARTED=$(date -Is)
EXPERIENCE=${EXPERIENCE:-0}
EXPERIENCE_JOB=${EXPERIENCE_JOB:-}
EXP_STORE=${EXP_STORE}
DISPATCH_AGENT_KIND=${DISPATCH_AGENT_KIND}
CAPTURE=${CAPTURE}
RUN_CONFIG=${RUN_CONFIG:-}
RESOLVED_CONFIG=${RESOLVED_CONFIG:-}
EOS
  # Auto-stop (default on, AUTO_STOP=0 to keep the services): when the trainer job ends, stop the client, the pool
  # and the fleet, so 3 GPU nodes and the CPU hosts do not idle after training (lab run 1 idled ~10 h).
  if [ "${AUTO_STOP:-1}" = 1 ] && [ -z "${TRAINER_JOB:-}" ]; then
    log "auto-stop off: no trainer job (BACKEND_SCRIPT=none); stop with: NAME=$NAME $0 stop --services"
  elif [ "${AUTO_STOP:-1}" = 1 ]; then
    (setsid nohup env NAME="$NAME" POOL_SPEC="$POOL_SPEC" HPCSB_FLEET_SPEC="${HPCSB_FLEET_SPEC:-}" HPCSB_FLEET_SPEC_GPU="${HPCSB_FLEET_SPEC_GPU:-}" bash "$0" _autostop        >> "${S}/${ROLLOUT_RUN}/autostop.log" 2>&1 < /dev/null &)
    log "auto-stop: services stop when trainer ${TRAINER_JOB} ends (log ${S}/${ROLLOUT_RUN}/autostop.log)"
  fi
  echo "${CLIENT_JOB%%.*} ${TRAINER_JOB%%.*}"
}

load_state() {
  [ -f "$STATE" ] || { log "no launch state at $STATE (NAME=$NAME)"; exit 1; }
  # A launch state is the truth about its run, not this shell's defaults: launches from before the new defaults have
  # no TRAINER_BACKEND / EXPERIENCE line and were miles / no experience service.
  TRAINER_BACKEND=miles; EXPERIENCE=0; RESOLVED_CONFIG=""
  # shellcheck disable=SC1090
  . "$STATE"
}

status() {
  load_state
  qstat "$CLIENT_JOB" ${TRAINER_JOB:+"$TRAINER_JOB"} 2>&1 | tail -n +3 || true
  if [ "${TRAINER_BACKEND:-miles}" = platoon ]; then
    echo "-- platoon: run ${BACKEND_RUN_ID}, rollout.json: $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("status"), "nodes", d.get("nodes"), len(d.get("engines") or []), "engines")' "${S}/${TRAINER_RUN}/rollout.json" 2>/dev/null)"
    echo "-- lent engines (weight_version):"; pool_ctl lent 2>/dev/null | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("   pool policy", d["pool_policy"], "| router workers", len(d["router_workers"]))
for n, v in d["lent"].items():
    print("   node", n, "to=%s forward=%s held=%s" % (v.get("to"), v.get("forward"), v.get("held")), v.get("engines"))' || true
  fi
  local R="${S}/${ROLLOUT_RUN}"
  echo "-- client (logs/rollout-${CLIENT_JOB}):"
  local DL; DL=$(ls -d "$REPO"/logs/rollout-"$CLIENT_JOB" 2>/dev/null || true)
  [ -n "$DL" ] && { grep -h 'status:\|LAUNCH FAIL\|relay down\|relay back' "$DL/dispatch.log" 2>/dev/null | tail -3; tail -2 "$DL/forwarder.log" 2>/dev/null; }
  echo "-- spool: $(ls "$R/spool" 2>/dev/null | wc -l) session files, weight_version $(cat "$R/weight_version" 2>/dev/null), rounds finished $(ls -d "$R"/trials/*/*/result.json 2>/dev/null | wc -l)"
  echo "-- trainer: $(tail -1 "$REPO/logs/trainer-${TRAINER_JOB}.progress" 2>/dev/null)"
  echo "-- LATEST: $(cat "${S}/${TRAINER_RUN}/LATEST" 2>/dev/null)"
  [ -d "$R/records" ] && echo "-- task records (accum): $(ls "$R/records" | wc -l) tasks, $(ls -d "$R"/records/*/e*/ 2>/dev/null | wc -l) records, $(du -sh "$R/records" 2>/dev/null | cut -f1)"
  echo "-- pool:"; POOL_SPEC="$POOL_SPEC" pool_ctl status 2>&1 | tail -5 || true
  if [ -n "${HPCSB_FLEET_SPEC:-}" ]; then echo "-- fleet:"; fleet_ctl status 2>&1 | tail -8 || true; fi
  if [ -n "${HPCSB_FLEET_SPEC_GPU:-}" ]; then echo "-- GPU fleet:"; FLEET_SPEC="$HPCSB_FLEET_SPEC_GPU" fleet_ctl status 2>&1 | tail -8 || true; fi
}

stop() {
  load_state
  local drain=0 services=0
  for x in "$@"; do case "$x" in --drain) drain=1;; --services) services=1;; *) log "unknown option $x"; exit 1;; esac; done
  if [ "$drain" = 1 ]; then
    touch "${S}/${ROLLOUT_RUN}/STOP"
    log "drain: ${S}/${ROLLOUT_RUN}/STOP written; waiting for client ${CLIENT_JOB} to finish its running rounds"
    while qstat "$CLIENT_JOB" >/dev/null 2>&1; do sleep 60; done
  else
    qdel "$CLIENT_JOB" 2>/dev/null && log "qdel client ${CLIENT_JOB} (SIGTERM: trials stop their sandboxes)" || log "client ${CLIENT_JOB} not running"
  fi
  if [ -n "${TRAINER_JOB:-}" ]; then
    qdel "$TRAINER_JOB" 2>/dev/null && log "qdel trainer ${TRAINER_JOB}" || log "trainer ${TRAINER_JOB} not running"
  fi
  if [ "${TRAINER_BACKEND:-miles}" = platoon ]; then
    # return the lent nodes (the trainer engine's teardown may have done it already: then this is a no-op)
    if [ -n "${TRAINER_JOB:-}" ]; then
      local w=0; while qstat "$TRAINER_JOB" >/dev/null 2>&1 && [ "$w" -lt 600 ]; do sleep 10; w=$((w + 10)); done
    fi
    unlend_nodes || log "unlend failed: the nodes stay lent (see ${S}/${TRAINER_RUN}/rollout.json); retry: POOL_SPEC=$POOL_SPEC scripts/port/pool.sh unlend --to $BACKEND_RUN_ID"
  fi
  if [ "${EXPERIENCE:-0}" = 1 ]; then  # the run's pipeline metrics, while the service is up
    PYTHONPATH="$REPO" "$EXP_PY" -m src.experience.admin metrics --store "$EXP_STORE" --run "$ROLLOUT_RUN" \
      --out "${S}/${ROLLOUT_RUN}/experience-metrics.json" >/dev/null 2>&1 && log "experience metrics: ${S}/${ROLLOUT_RUN}/experience-metrics.json"
  fi
  if [ "$services" = 1 ]; then
    [ -n "${EXPERIENCE_JOB:-}" ] && { qdel "$EXPERIENCE_JOB" 2>/dev/null && log "qdel experience service ${EXPERIENCE_JOB}"; }
    pool_ctl stop || true
    [ -n "${HPCSB_FLEET_SPEC:-}" ] && { fleet_ctl stop || true; }
    [ -n "${HPCSB_FLEET_SPEC_GPU:-}" ] && { FLEET_SPEC="$HPCSB_FLEET_SPEC_GPU" fleet_ctl stop || true; }
  else
    log "pool${HPCSB_FLEET_SPEC:+ and fleet}${HPCSB_FLEET_SPEC_GPU:+ and GPU fleet} left running (shared services); add --services to stop them"
  fi
}

case "${1:-}" in
  start) shift; start "$@" ;;
  dry-run) dry_run; exit $? ;;
  status) status ;;
  stop) shift; stop "$@" ;;
  restart-trainer)
             # Resubmit only the trainer (it resumes from its last checkpoint); pool, fleet and client keep running.
             load_state
             qstat "$TRAINER_JOB" >/dev/null 2>&1 && qstat -x -f "$TRAINER_JOB" | grep -q "job_state = [RQH]" && { log "trainer $TRAINER_JOB still running"; exit 1; }
             mkdir -p "${S}/${TRAINER_RUN}" logs
             if [ "$EXPERIENCE" = 1 ]; then
               # the experience path's Trainer job: the trainer algorithm on the run's resolved config, as `start` submitted it
               RESOLVED_CONFIG="${RESOLVED_CONFIG:-${S}/${TRAINER_RUN}/run-config.yaml}"
               [ -f "$RESOLVED_CONFIG" ] || { log "no resolved run config at $RESOLVED_CONFIG"; exit 1; }
               experience_trainer_env "$RESOLVED_CONFIG" || exit 1
             fi
             if [ "$TRAINER_BACKEND" = platoon ]; then start_backend; else submit_trainer; fi
             [ -n "${TRAINER_JOB:-}" ] || exit 0
             sed -i "s/^TRAINER_JOB=.*/TRAINER_JOB=${TRAINER_JOB%%.*}/" "$STATE"
             if [ "${AUTO_STOP:-1}" = 1 ]; then
               (setsid nohup env NAME="$NAME" POOL_SPEC="$POOL_SPEC" HPCSB_FLEET_SPEC="${HPCSB_FLEET_SPEC:-}" HPCSB_FLEET_SPEC_GPU="${HPCSB_FLEET_SPEC_GPU:-}" bash "$0" _autostop >> "${S}/${ROLLOUT_RUN}/autostop.log" 2>&1 < /dev/null &)
               log "auto-stop re-armed for trainer ${TRAINER_JOB}"
             fi ;;
  _autostop) load_state
             # The trainer has ended only when PBS SAYS so (job_state F / unknown job id). A qstat that cannot reach
             # the PBS server (outage, errno 15010) is not an ending: keep waiting, or a PBS outage would stop the
             # services of a live run.
             while :; do
               out=$(qstat -x -f "$TRAINER_JOB" 2>&1); rc=$?
               if [ $rc = 0 ]; then echo "$out" | grep -q "job_state = F" && break
               elif echo "$out" | grep -qi "Unknown Job Id"; then break
               else log "qstat failed (rc=$rc: $(echo "$out" | head -1)); PBS unreachable? not treating it as the trainer ending"; fi
               sleep 300
             done
             log "trainer $TRAINER_JOB ended: stopping client, pool and fleet"; stop --services ;;
  *) echo "usage: $0 start [--dry-run]|dry-run|status|stop [--drain] [--services]|restart-trainer   (env: NAME, POOL_SPEC, HPCSB_FLEET_SPEC, RUN_CONFIG, ROUNDS_IN_FLIGHT, TRAINER_KIND (alias TRAINER_BACKEND), DISPATCH_AGENT_KIND, EXPERIENCE, CAPTURE, ...)"; exit 2 ;;
esac
