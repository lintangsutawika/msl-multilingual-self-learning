#!/bin/bash
# tbs-harder-1 oracle / empty-answer smoke on hpc-sandbox, local pods on this CPU node (no fleet, no LLM, no GPU).
#
#   cd ~/msl-opcd; qsub -q R9920261300 -P gai51740 -v RTYPE=rt_HC,RUN=<name>,TASKS_FILE=<file of task dirs>[,AGENTS="oracle nop"] \
#        -l select=1 -l walltime=04:00:00 -j oe -o logs/ scripts/opcd/oracle_job.sh
#
# Per task and agent: harbor run -a oracle (solution/solve.sh, then the separate verifier) and -a nop (empty answer:
# the verifier on nothing). Output /groups/gai51740/aci18914wh/msl/runs/opcd-tasks/<RUN>/{jobs,logs,times.tsv};
# summarize with scripts/opcd/oracle_summary.py <run dir>.
set -uo pipefail
cd "${PBS_O_WORKDIR:-$HOME/msl-opcd}"
export REPO=$PWD
: "${RUN:?}" "${TASKS_FILE:?}"
export AGENTS=${AGENTS:-"oracle nop"}
export OUTR=/groups/gai51740/aci18914wh/msl/runs/opcd-tasks/$RUN
mkdir -p "$OUTR"/{jobs,logs}
export HARBOR=${HARBOR:-$HOME/msl-port/.venv/bin/harbor} PY=${PY:-$HOME/msl-port/.venv/bin/python}
export HPCSB_PREPARED_DIR=${HPCSB_PREPARED_DIR:-/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared}
export HPC_SANDBOX_IMAGE_CACHE=/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/cache
export HPC_SANDBOX_SCRATCH=${PBS_LOCALDIR:-/tmp}/opcd-hpcsb; mkdir -p "$HPC_SANDBOX_SCRATCH/tmp"
export APPTAINER_TMPDIR=$HPC_SANDBOX_SCRATCH/tmp SINGULARITY_TMPDIR=$HPC_SANDBOX_SCRATCH/tmp
export PYTHONPATH=$REPO
export TRIAL_TIMEOUT=${TRIAL_TIMEOUT:-5400}
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
# The sandboxes inherit this process's umask; the PBS default (027) leaves files that root creates in a trial (harbor's
# `chmod +x solve.sh` included: +x honours the umask) unreadable / unexecutable for the task's agent user (65534).
# Docker's default is 022.
umask 022
chmod 700 "$OUTR"
if [ "${BUILD_PREPARED:-0}" = 1 ]; then   # prepared SIFs (agent + verifier) for these tasks first
  export HPCSB_PREPARED_DIR=${PREP:-/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared-tbs}
  PREP=$HPCSB_PREPARED_DIR bash scripts/opcd/build_tbs_prepared.sh
fi
if [ "${STAGE_TASKS:-0}" = 1 ]; then   # private node-local copy, world-readable inside (the dataset is mode 600/700)
  S=${PBS_LOCALDIR:-/tmp}/opcd-tasks-$$; mkdir -p "$S"; chmod 700 "$S"; : > "$S.list"
  while read -r T; do [ -z "$T" ] && continue; cp -r "$T" "$S/"; echo "$S/$(basename "$T")" >> "$S.list"; done < "$TASKS_FILE"
  chmod -R a+rX "$S"/*; chmod 700 "$S"; TASKS_FILE=$S.list
fi
echo "[opcd-oracle $(date +%T)] $RUN: $(grep -c . "$TASKS_FILE") tasks x [$AGENTS], par ${PAR:-8}, node $(hostname), nproc $(nproc)"
run_one() {
  local T=${1%/} a=$2 n t0 rc
  n=$(basename "$T"); t0=$(date +%s)
  timeout "$TRIAL_TIMEOUT" "$HARBOR" run -p "$T" -a "$a" -e src.sandbox.hpc_sandbox_env:HpcSandboxEnvironment -n 1 \
    --job-name "$a-$n" -o "$OUTR/jobs" -y > "$OUTR/logs/$a-$n.log" 2>&1; rc=$?
  printf '%s\t%s\t%s\t%s\n' "$a" "$n" "$rc" "$(( $(date +%s) - t0 ))" >> "$OUTR/times.tsv"
  echo "[opcd-oracle $(date +%T)] done $a $n rc=$rc $(( $(date +%s) - t0 ))s"
}
export -f run_one
T0=$(date +%s)
for a in $AGENTS; do grep -v '^\s*$' "$TASKS_FILE" | sed "s|$| $a|"; done | xargs -P "${PAR:-8}" -L1 bash -c 'run_one "$@"' _
echo "[opcd-oracle $(date +%T)] all done in $(( $(date +%s) - T0 ))s"
$PY scripts/opcd/oracle_summary.py "$OUTR"
