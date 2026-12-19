#!/bin/bash
# Prepared hpc-sandbox SIFs for science-rl tbs tasks: one per distinct leading-RUN signature of the AGENT Dockerfile
# (environment/Dockerfile) and of the separate VERIFIER Dockerfile (tests/Dockerfile). The verifier runs no-network, so
# its pip installs cannot be replayed at start: they must be baked in. CPU job:
#
#   cd ~/msl-opcd; qsub -q R9920261300 -P gai51740 -v RTYPE=rt_HC,TASKS_FILE=<file of task dirs>[,PREP=<out dir>] \
#        -l select=1 -l walltime=04:00:00 -j oe -o logs/ scripts/opcd/build_tbs_prepared.sh
#
# Can also be sourced-called from oracle_job.sh (BUILD_PREPARED=1).
set -uo pipefail
cd "${PBS_O_WORKDIR:-$HOME/msl-opcd}"
: "${TASKS_FILE:?}"
PREP=${PREP:-/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared-tbs}
PY=${PY:-$HOME/msl-port/.venv/bin/python}
ST=${PBS_LOCALDIR:-/dev/shm}/opcd-prep-$$
mkdir -p "$ST/agent" "$ST/verifier" "$PREP"
while read -r T; do
  [ -z "$T" ] && continue; n=$(basename "$T")
  mkdir -p "$ST/agent/$n/environment" "$ST/verifier/$n/environment"
  cp "$T/environment/Dockerfile" "$ST/agent/$n/environment/"
  cp "$T/tests/Dockerfile" "$ST/verifier/$n/environment/"
done < "$TASKS_FILE"
export SINGULARITY_TMPDIR=${PBS_LOCALDIR:-/tmp} APPTAINER_TMPDIR=${PBS_LOCALDIR:-/tmp}
t0=$(date +%s)
$PY scripts/hpcsb/build_prepared.py --tasks-dir "$ST/agent" --tasks-dir "$ST/verifier" --out "$PREP" 2>&1 | cut -c1-300
echo "[build_tbs_prepared] $(( $(date +%s) - t0 ))s; $(ls "$PREP"/*.sif 2>/dev/null | wc -l) SIFs in $PREP, $(du -sh "$PREP" | cut -f1)"
ls -la "$PREP"/*.sif | awk '{print $5/1e6 " MB", $9}' | tail -40
rm -rf "$ST"
