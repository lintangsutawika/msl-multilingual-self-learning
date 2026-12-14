#!/bin/bash
cd "$PBS_O_WORKDIR"
singularity exec --bind /groups /home/aci18914wh/mho-model-harness-optimization/miles.sif python3 src/port/q36_cmp_export.py "$BASE" "$EXP"
