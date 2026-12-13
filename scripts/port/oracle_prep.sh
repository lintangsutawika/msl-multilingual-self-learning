#!/bin/bash
# Oracle-suite prep job (rt_HC): build the one prepared hpc-sandbox image shared by all 73 MLE-bench split tasks
# (signature f74d0ad3d4fd6dd8: python:3.12-slim + apt/pip/mle-bench RUN steps) and measure each task's public data.
#   cd ~/msl-port-oracle; qsub -N oracle-prep -j oe -o logs/ -P gai51740 -q R9920261300 -v RTYPE=rt_HC -l select=1 \
#       -l walltime=03:00:00 scripts/port/oracle_prep.sh
set -uo pipefail
cd "${PBS_O_WORKDIR:-$HOME/msl-port-oracle}"
D=/groups/gai51740/aci18914wh/msl/data/mlebench-tasks
OUT=${OUT:-/groups/gai51740/aci18914wh/msl/runs/oracle-suite}; mkdir -p "$OUT"
S=${PBS_LOCALDIR:-/tmp}/prep; mkdir -p "$S/tmp"; export APPTAINER_TMPDIR=$S/tmp SINGULARITY_TMPDIR=$S/tmp
( ~/msl-port/.venv/bin/python scripts/hpcsb/build_prepared.py --tasks-dir $D/mlebench-low-split \
    --tasks-dir $D/mlebench-medium-split --tasks-dir $D/mlebench-high-split > "$OUT/prep_build.log" 2>&1; echo "build rc=$?" >> "$OUT/prep_build.log" ) &
# public data sizes: the mounted valsplit/public (task.toml) and the original prepared/public
: > "$OUT/sizes.tsv.tmp"
for t in $D/mlebench-{low,medium,high}-split/*/; do
  n=$(basename "$t"); tier=$(basename "$(dirname "$t")"); tier=${tier#mlebench-}; tier=${tier%-split}
  pub=$(python3 -c 'import sys,tomllib; print(tomllib.load(open(sys.argv[1],"rb"))["metadata"]["public_data"])' "$t/task.toml")
  p2=/groups/gai51740/aci18914wh/msl/data/mlebench-full/$n/prepared/public
  a=$(du -sk "$pub" 2>/dev/null | cut -f1); b=$(du -sk "$p2" 2>/dev/null | cut -f1)
  f=$(find "$pub" -type f 2>/dev/null | wc -l)
  printf '%s\t%s\t%s\t%s\t%s\n' "$tier" "$n" "${a:-NA}" "${b:-NA}" "$f" >> "$OUT/sizes.tsv.tmp"
done &
wait
mv "$OUT/sizes.tsv.tmp" "$OUT/sizes.tsv"; echo "prep done $(date)"
