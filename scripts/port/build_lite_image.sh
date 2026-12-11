#!/bin/bash
#PBS -N litegpu-build
#PBS -j oe
# Prepared hpc-sandbox image for an MLE-bench Lite variant tree (scripts/port/make_lite_tasks.py): one SIF per
# distinct set of leading RUN steps. qsub -v RTYPE=rt_HC,TV=<variant dir> scripts/port/build_lite_image.sh
cd "$PBS_O_WORKDIR"
export SINGULARITY_TMPDIR=$PBS_LOCALDIR APPTAINER_TMPDIR=$PBS_LOCALDIR SINGULARITY_CACHEDIR=$PBS_LOCALDIR/cache
umask 027
~/msl-multilingual-self-learning/.venv/bin/python scripts/hpcsb/build_prepared.py --tasks-dir "${TV:?}"
