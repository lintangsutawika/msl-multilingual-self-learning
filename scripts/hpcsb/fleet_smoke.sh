#!/bin/bash
# Smoke client for the sandbox-fleet port (docs/port/sandbox-fleet.md): 1-GPU SGLang + forwarder + dispatcher (lab mode),
# pods on sbh-msl-smoke. qsub -q R9920261300 -P gai51740 -v RTYPE=rt_HG[,INJOB_HOST=1,FLEET_WAIT_HOSTS=1] -l select=1 scripts/hpcsb/fleet_smoke.sh
export PATH=/opt/pbs/bin:$HOME/.local/bin:$PATH
cd ~/msl-port-sandbox
mkdir -p logs
{
  if ! .venv/bin/python -c "import harbor, hpc_sandbox, markupsafe" 2>/dev/null; then
    uv sync --frozen 2>&1 | tail -5
    .venv/bin/python -c "import hpc_sandbox" 2>/dev/null || uv pip install --python .venv/bin/python hpc-sandbox==0.6.0 2>&1 | tail -3
  fi
  .venv/bin/harbor --help >/dev/null && .venv/bin/python -c "import harbor, hpc_sandbox; print('venv ok', hpc_sandbox.__version__)"
} > logs/smoke_venv.log 2>&1
SPEC=$HOME/msl-port-sandbox/configs/sandboxhost/msl-fleet-smoke.json
# Fallback while the reservation has no rt_HC slot (njobs_rt_HC exhausted): host index 9 of the same fleet runs as a
# daemon inside this job (same daemon, same protocol over TCP; only not on another node). Real hosts join when they start.
if [ "${INJOB_HOST:-0}" = 1 ]; then
  HS=/local/${PBS_JOBID}/sbh; mkdir -p $HS/tmp
  ( export PYTHONPATH=$HOME/hf-dev/train/harnessforge-dppo/src HF_SANDBOXHOST_SCRATCH=$HS HPC_SANDBOX_SCRATCH=$HS/hpcsb \
      APPTAINER_TMPDIR=$HS/tmp SINGULARITY_TMPDIR=$HS/tmp PYTHONUNBUFFERED=1
    exec setsid $HOME/hf-dev/remote-sandboxes/venv/bin/python -m harnessforge.sandboxhost serve \
      --state $HOME/hf-dev/sandboxhosts/state/sbh-msl-smoke --index 9 ) > logs/smoke_injob_host.log 2>&1 &
  echo $! > logs/smoke_injob_host.pid
fi
ok=0; for i in $(seq 1 ${FLEET_WAIT_POLLS:-120}); do
  n=$(python3 -c 'import json,glob,time; print(sum(1 for f in glob.glob("'$HOME'/hf-dev/sandboxhosts/state/sbh-msl-smoke/hosts/*.json") for d in [json.load(open(f))] if d.get("status")=="ready" and time.time()-d.get("updated_at",0)<60))')
  echo "$(date +%T) live hosts: $n" >> logs/smoke_fleetwait.log; [ "$n" -ge "${FLEET_WAIT_HOSTS:-2}" ] && { ok=1; break; }; sleep 15
done; [ $ok = 1 ] || { echo "fleet not ready"; exit 1; }
.venv/bin/python scripts/hpcsb/fleet_probe.py --spec "$SPEC" \
  --image /groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared/570001aaa6df641a.sif > logs/smoke_probe.log 2>&1 \
  || { echo "probe failed"; exit 1; }
[ "${PROBE_ONLY:-0}" = 1 ] && exit 0
T=/groups/gai51740/aci18914wh/msl/data/mle-dojo-harbor-tasks-nokaggle/tasks
export SANDBOX=hpcsb DISPATCH_LAB=1 LAB_K=2 LAB_M=2 LAB_EXP_MAX_ITER=25 LAB_EXP_MAX_SECONDS=1800 LAB_MEMORY_MB=32768 \
  LAB_DIRECTIONS=/groups/gai51740/aci18914wh/msl/base/metric_directions_run14.json \
  RUN_NAME=${RUN_NAME:-port-sandbox-smoke} DISPATCH_TASKS=${DISPATCH_TASKS:-playground-series-s3e1,tabular-playground-series-aug-2022} \
  DISPATCH_TASKS_DIR=$T SCORE_KEYS_DIR=$T DISPATCH_ROUNDS=1 DISPATCH_MAX_CONCURRENT=2 DISPATCH_TRIAL_TIMEOUT=10800 \
  MAX_ITERATIONS=200 CONDENSER_MAX_EVENTS=120 MAX_GEN_TOKENS=16384 TERMINAL_MAX_TIMEOUT=600 TP_SIZE=1 DP_SIZE=1 \
  CONTEXT_LENGTH=131072 HPCSB_FLEET_SPEC=$HOME/msl-port-sandbox/configs/sandboxhost/msl-fleet-smoke.json HPCSB_LOCAL_SLOTS=0
exec bash scripts/rollout.sh
