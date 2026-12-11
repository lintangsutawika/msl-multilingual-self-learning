#!/bin/bash
# Oracle smoke of the MLE-bench split suite (--mount-data tasks): one `harbor run -a oracle` per task on the sandbox
# fleet (HPCSB_FLEET_SPEC), public data bind-mounted read-only at /workspace/public (task.toml public_data), and the
# validation grader on THIS node (validate_host.py, as in run_babel.sh), reached from the fleet pod as upstream
# http://val:8080 through a unix socket (src.sandbox.uds_forward) and an endpoint file copied to /etc/msl-validate
# with the fleet route substituted (HPCSB_UPLOAD_REWRITTEN).
# No LLM. Client job on one rt_HC node:
#
#   cd ~/msl-port-oracle; env RUN=<name> TASKS_FILE=<file of task dirs> PAR=16 HPCSB_FLEET_SPEC=<fleet.json> \
#     qsub -N oracle-<name> -j oe -o logs/ -P gai51740 -q R9920261300 -V -v RTYPE=rt_HC -l select=1 \
#          -l walltime=10:00:00 scripts/port/oracle_suite.sh
#
# Output: /groups/gai51740/aci18914wh/msl/runs/oracle-suite/<RUN>/{jobs,logs,validate,times.tsv}; summarize with
# scripts/port/oracle_summary.py <run dir>.
set -uo pipefail
cd "${PBS_O_WORKDIR:-$HOME/msl-port-oracle}"
export REPO=$PWD
: "${RUN:?}" "${TASKS_FILE:?}" "${HPCSB_FLEET_SPEC:?}"
export PATH=/opt/pbs/bin:$PATH
export OUTR=/groups/gai51740/aci18914wh/msl/runs/oracle-suite/$RUN
mkdir -p "$OUTR"/{jobs,logs,validate,.endpoints}; chmod 700 "$OUTR/.endpoints"
export HARBOR=$HOME/msl-port/.venv/bin/harbor PY=$HOME/msl-port/.venv/bin/python
export GRADER_PY=$HOME/msl-mlebench/src/benchmarks/mlebench/prepare/.venv/bin/python
export VHOST=$HOME/msl-mlebench/src/benchmarks/mlebench/validate_host.py
export SOCKD=/dev/shm/oracle-${PBS_JOBID:-$$}; mkdir -p "$SOCKD"; chmod 700 "$SOCKD"
export HPCSB_FLEET_SPEC HPCSB_LOCAL_SLOTS=0 HPCSB_MAX_STARTING=${HPCSB_MAX_STARTING:-32}
export HPCSB_PREPARED_DIR=/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared
export HPC_SANDBOX_IMAGE_CACHE=/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/cache
export HPC_SANDBOX_SCRATCH=${PBS_LOCALDIR:-/tmp}/oracle-hpcsb; mkdir -p "$HPC_SANDBOX_SCRATCH/tmp"
export APPTAINER_TMPDIR=$HPC_SANDBOX_SCRATCH/tmp SINGULARITY_TMPDIR=$HPC_SANDBOX_SCRATCH/tmp
export PYTHONPATH=$REPO
export TRIAL_TIMEOUT=${TRIAL_TIMEOUT:-10800}
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
echo "[oracle $(date +%T)] run $RUN: $(wc -l < "$TASKS_FILE") tasks, par ${PAR:-8}, fleet $HPCSB_FLEET_SPEC"

run_one() {
  local T=${1%/} n tier pub val ep vpid fpid url token port sock t0 rc
  n=$(basename "$T"); tier=$(basename "$(dirname "$T")"); tier=${tier#mlebench-}; tier=${tier%-split}
  pub=$($PY -c 'import sys,tomllib; print(tomllib.load(open(sys.argv[1],"rb"))["metadata"]["public_data"])' "$T/task.toml")
  val=$($PY -c 'import sys,tomllib; print(tomllib.load(open(sys.argv[1],"rb"))["metadata"].get("val_answers",""))' "$T/task.toml")
  ep=$OUTR/.endpoints/$n; rm -rf "$ep"; mkdir -p "$ep/host" "$ep/pod"; chmod 700 "$ep" "$ep/host" "$ep/pod"
  t0=$(date +%s); vpid=; fpid=; local up="" upl="" mounts
  mounts=$(printf '[{"type":"bind","source":"%s","target":"/workspace/public","read_only":true}' "$pub")
  if [ -n "$val" ]; then
    "$GRADER_PY" "$VHOST" --competition "$n" --answers "$val" --key "$T/environment/score_key" --endpoint-dir "$ep/host" \
      --log "$OUTR/validate/$n.jsonl" > "$OUTR/validate/$n.server.log" 2>&1 & vpid=$!
    for _ in $(seq 120); do [ -f "$ep/host/endpoint" ] || ! kill -0 $vpid 2>/dev/null && break; sleep 1; done
    if [ -f "$ep/host/endpoint" ]; then
      read -r url token < "$ep/host/endpoint"; port=${url##*:}; port=${port%%/*}
      sock=$SOCKD/v$(printf %s "$n" | md5sum | cut -c1-8).sock   # short: the fleet relay appends to it (AF_UNIX 108-byte limit)
      $PY -m src.sandbox.uds_forward "$sock" "127.0.0.1:$port" > "$OUTR/validate/$n.fwd.log" 2>&1 & fpid=$!
      for _ in $(seq 50); do [ -S "$sock" ] && break; sleep 0.2; done
      ( umask 077; printf 'http://val:8080/ %s\n' "$token" > "$ep/pod/endpoint" )
      up="val=$sock@8080"
      upl="$ep/pod/endpoint:/etc/msl-validate/endpoint"   # copied in with the fleet route (HpcSandboxEnvironment)
    else
      echo "host grader failed to start" >> "$OUTR/validate/$n.server.log"
    fi
  fi
  mounts+="]"
  echo "[oracle $(date +%T)] start $tier/$n"
  HPCSB_UPSTREAMS="$up" HPCSB_UPLOAD_REWRITTEN="$upl" timeout "$TRIAL_TIMEOUT" "$HARBOR" run -p "$T" -a oracle \
    -e src.sandbox.hpc_sandbox_env:HpcSandboxEnvironment -n 1 --mounts "$mounts" \
    --job-name "oracle-$n" -o "$OUTR/jobs" -y > "$OUTR/logs/$n.log" 2>&1; rc=$?
  [ -n "$fpid" ] && kill $fpid 2>/dev/null; [ -n "$vpid" ] && kill $vpid 2>/dev/null
  printf '%s\t%s\t%s\t%s\n' "$tier" "$n" "$rc" "$(( $(date +%s) - t0 ))" >> "$OUTR/times.tsv"
  echo "[oracle $(date +%T)] done $tier/$n rc=$rc $(( $(date +%s) - t0 ))s"
}
export -f run_one
T0=$(date +%s)
grep -v '^\s*$' "$TASKS_FILE" | xargs -P "${PAR:-8}" -I{} bash -c 'run_one "$@"' _ {}
echo "[oracle $(date +%T)] all done in $(( $(date +%s) - T0 ))s"
rm -rf "$SOCKD"
