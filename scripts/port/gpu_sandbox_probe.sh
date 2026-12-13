#!/bin/bash
#PBS -N gpu-sbx-probe
#PBS -j oe
set -x
cd $PBS_O_WORKDIR  # qsub -P gai51740 -q R9920261300 -v RTYPE=rt_HF -l select=1 -l walltime=01:00:00 scripts/port/gpu_sandbox_probe.sh (from the repo root)
export HPC_SANDBOX_SCRATCH=$PBS_LOCALDIR/hpcsb; mkdir -p $HPC_SANDBOX_SCRATCH/tmp
export APPTAINER_TMPDIR=$HPC_SANDBOX_SCRATCH/tmp SINGULARITY_TMPDIR=$HPC_SANDBOX_SCRATCH/tmp
nvidia-smi --query-gpu=index,pci.bus_id,driver_version --format=csv; lscpu | grep -i "numa\|socket\|core\|thread"
PYTHONPATH=/home/aci18914wh/hf-dev/train/harnessforge-litegpu/src timeout 3000 /home/aci18914wh/hf-dev/remote-sandboxes/venv/bin/python -u scripts/port/gpu_sandbox_probe.py
