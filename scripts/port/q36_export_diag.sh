#!/bin/bash
set -euo pipefail
REPO="${PBS_O_WORKDIR}"; cd "$REPO"; mkdir -p "$OUT"; chmod 700 "$OUT"
singularity exec --nv --writable-tmpfs --ipc --bind /groups --bind /groups/gai51740/aci18914wh/msl/pools/.emptyroot:/root \
  /home/aci18914wh/mho-model-harness-optimization/miles.sif python3 "$REPO/src/port/q36_export_diag.py" \
  /groups/gai51740/aci18914wh/msl/base/hf/Qwen3.6-35B-A3B "$RUN" /groups/gai51740/aci18914wh/msl/runs/labeval-q36-base/spool "$OUT" 2>&1 | tee "$OUT/diag.log"
