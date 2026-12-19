#!/bin/bash
cd ~/msl-opcd; umask 022
T0=/groups/gai51740/aci18914wh/msl/data/science-rl/tasks/tbs-harder-1/tbs-harder-1--00016-drscientist-all-3045021f83ef--bcfd925938a9
S=${PBS_LOCALDIR:-/tmp}/opcd-probe; mkdir -p $S; chmod 700 $S; cp -r $T0 $S/; chmod -R a+rX $S/*; T=$S/$(basename $T0)
export PROBE_TASK=$T PYTHONPATH=$PWD HPCSB_PREPARED_DIR=/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared-tbs
export HPC_SANDBOX_IMAGE_CACHE=/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/cache HPC_SANDBOX_SCRATCH=${PBS_LOCALDIR:-/tmp}/opcd-hpcsb
mkdir -p $HPC_SANDBOX_SCRATCH/tmp; export SINGULARITY_TMPDIR=$HPC_SANDBOX_SCRATCH/tmp
O=/groups/gai51740/aci18914wh/msl/runs/opcd-tasks/probe3; mkdir -p $O
~/msl-port/.venv/bin/harbor run -p $T -a scripts.opcd.probe_agent:ProbeAgent -e src.sandbox.hpc_sandbox_env:HpcSandboxEnvironment -n 1 --job-name probe -o $O -y > $O/run.log 2>&1
cat $O/probe/*/agent/probe.txt
