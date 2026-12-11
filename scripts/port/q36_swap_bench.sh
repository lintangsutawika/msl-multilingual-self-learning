#!/bin/bash
# Weight-sync benchmark (src/port/q36_swap_bench.py) on one rt_HF node:
#   qsub -N q36-swapbench -j oe -o logs/ -P gai51740 -q R9920261300 -v RTYPE=rt_HF,MERGED=<hf/step_N>,OUT=<dir>[,SPOOL=<spool>] -l select=1 -l walltime=2:00:00 scripts/port/q36_swap_bench.sh
set -euo pipefail
REPO="${PBS_O_WORKDIR:-$(cd "$(dirname "$0")/../.." && pwd)}"; cd "$REPO"
MODEL="${MODEL:-/groups/gai51740/aci18914wh/msl/base/hf/Qwen3.6-35B-A3B}"
SPOOL="${SPOOL:-/groups/gai51740/aci18914wh/msl/runs/labeval-q36-base/spool}"
mkdir -p "$OUT"; chmod 700 "$OUT"
singularity exec --nv --writable-tmpfs --ipc --bind /groups --bind /groups/gai51740/aci18914wh/msl/pools/.emptyroot:/root \
  --env CUDA_DEVICE_ORDER=PCI_BUS_ID /home/aci18914wh/mho-model-harness-optimization/miles.sif \
  python3 "$REPO/src/port/q36_swap_bench.py" "$MODEL" "$MERGED" "$MERGED/adapter" "$SPOOL" "$OUT" 2>&1 | tee "$OUT/bench.log"
