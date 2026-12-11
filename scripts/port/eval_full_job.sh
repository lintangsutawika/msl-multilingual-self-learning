#!/bin/bash
# The job of scripts/port/eval_full.sh (rt_HC): own sandbox fleet + own 1-node pool -> checkpoint load -> lab rounds
# (scripts/port/rollout_client.sh) -> stop pool and fleet. Everything comes in through the environment (qsub -V).
set -uo pipefail
cd "${PBS_O_WORKDIR:?}"
umask 022
export PATH=/opt/pbs/bin:$PATH
: "${POOL_SPEC:?}" "${HPCSB_FLEET_SPEC:?}" "${EVAL_CKPT:?}" "${EVAL_VER:?}" "${RUN_NAME:?}"
log() { echo "[eval-full $(date +%F' '%T)] $*"; }
# PBS copies the job output to logs/ only at the end: keep a live copy in the run dir.
mkdir -p "/groups/gai51740/aci18914wh/msl/runs/$RUN_NAME"
exec > >(tee -a "/groups/gai51740/aci18914wh/msl/runs/$RUN_NAME/eval_full.log") 2>&1
FL=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["harnessforge_src"])' "$HPCSB_FLEET_SPEC")
FPY=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["python"])' "$HPCSB_FLEET_SPEC")
fleet() { PYTHONPATH=$FL $FPY -m harnessforge.sandboxhost "$1" --spec "$HPCSB_FLEET_SPEC" "${@:2}"; }
CPID=""; STOPPED=0
stop_all() {
  [ "$STOPPED" = 1 ] && return; STOPPED=1
  if [ -n "$CPID" ] && kill -0 "$CPID" 2>/dev/null; then
    log "stopping the rollout client"; kill -TERM "$CPID" 2>/dev/null
    for _ in $(seq 150); do kill -0 "$CPID" 2>/dev/null || break; sleep 1; done
    kill -KILL "$CPID" 2>/dev/null
  fi
  log "stopping pool and fleet"
  bash scripts/port/pool.sh stop || log "pool stop failed: run POOL_SPEC=$POOL_SPEC scripts/port/pool.sh stop"
  fleet stop || log "fleet stop failed: stop it with harnessforge.sandboxhost stop --spec $HPCSB_FLEET_SPEC"
  log "STOPPED"
}
trap stop_all EXIT
trap 'log "SIGTERM"; exit 143' TERM INT
# Finish (and clean up) 20 min before the walltime: PBS's kill would leave no time to stop pool and fleet.
IFS=: read -r h m s <<< "${EVAL_WALLTIME:-14:00:00}"; BUDGET=$(( 10#$h * 3600 + 10#$m * 60 + 10#$s - 1200 ))
log "job ${PBS_JOBID:-?} on $(hostname): eval $RUN_NAME, ckpt $EVAL_CKPT v$EVAL_VER, client budget ${BUDGET}s"
log "fleet start ($HPCSB_FLEET_SPEC)"; fleet start --no-wait || { log "fleet start failed"; exit 1; }
log "pool start ($POOL_SPEC)"; bash scripts/port/pool.sh start || { log "pool start failed"; exit 1; }
log "pool serving"
if [ "$EVAL_CKPT" != base ]; then
  log "loading $EVAL_CKPT as v$EVAL_VER"
  bash scripts/port/pool.sh load "$EVAL_CKPT" "$EVAL_VER" --no-stagger || { log "checkpoint load failed"; exit 1; }
fi
bash scripts/port/pool.sh versions || true
log "rollout client: $(tr -cd , <<< "$DISPATCH_TASKS" | wc -c | xargs -I{} expr {} + 1) tasks x $DISPATCH_ROUNDS rounds, $DISPATCH_MAX_CONCURRENT in flight"
timeout -s TERM "$BUDGET" bash scripts/port/rollout_client.sh & CPID=$!
wait "$CPID"; rc=$?
log "rollout client ended rc=$rc"
exit $rc
