#!/bin/bash
#PBS -N opcd-survey
#PBS -l select=1
#PBS -l walltime=00:30:00
#PBS -j oe
cd ~/msl-opcd
mkdir -p /groups/gai51740/aci18914wh/msl/runs/opcd-tasks
~/msl-ext-venv/bin/python scripts/opcd/task_survey.py --out /groups/gai51740/aci18914wh/msl/runs/opcd-tasks/survey.json
