#!/bin/bash
# Reproduce the in-image validation-row grade (tests/test.sh val step) for vinbigdata with the oracle's submission.
T=/groups/gai51740/aci18914wh/msl/data/mlebench-tasks/mlebench-high-split/vinbigdata-chest-xray-abnormalities-detection
P=/groups/gai51740/aci18914wh/msl/data/mlebench-full/vinbigdata-chest-xray-abnormalities-detection/valsplit
SIF=/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared/f74d0ad3d4fd6dd8.sif
W=${PBS_LOCALDIR:-/tmp}/vb; mkdir -p $W/tmp; export APPTAINER_TMPDIR=$W/tmp SINGULARITY_TMPDIR=$W/tmp
cp $T/environment/grade_subset.py $W/
SUB=$(ls $P/public/*ample*ubmission*.csv | head -1); echo "sub $SUB"; ls $P
/usr/bin/time -v singularity exec --bind $W:/w --bind $P:/p:ro --bind $SUB:/w/sub.csv:ro $SIF python3 -c '
import sys, json; sys.path.insert(0, "/w")
from grade_subset import grade
print("val_score", grade("/w/sub.csv", "vinbigdata-chest-xray-abnormalities-detection", "/p/private_val"))' 2>&1 | tail -n 40
