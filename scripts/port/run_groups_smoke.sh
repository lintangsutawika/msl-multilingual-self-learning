#!/bin/bash
# GPU smoke of task groups (docs/agents/EXPERIENCE_AND_CREDIT.md §0, §3.11): the labsel smoke stack (2 rt_HF: 1 pool node
# lent to the miles-tinker Trainer + the Trainer node; 1 CPU sandbox fleet host; the experience service; the external
# LabAgent) with configs/runs/groups-smoke.yaml: G = 2 (one deep visit of 2 slots per task), B = 4 groups per step,
# 3 steps, m = 1 (a group closes at its first finished episode), straggler grace 5 min, hard cap 40 min.
# Lab format v2 deep (the training default) with a SHORTENED budget for the smoke only: experiments 15 min / 60 steps,
# a visit's lab budget 45 min / 400 steps (new experiments while >= 5 min are left), so each slot runs 2-4 waves and
# each visit ends with its selector. 2 tasks x 2 slots = 4 experiments in flight; wave members finish minutes apart:
# some within the grace (the group's leave-one-out baseline averages both), some cancelled as stragglers.
#   NAME=groups-smoke1 scripts/port/run_groups_smoke.sh dry-run | start | status | stop --services
# Verify (CPU job or the login node's read-only check):
#   python scripts/experience/groups_smoke_check.py --store <experience store> --run rollout-$NAME \
#          --records <store>/rollout-$NAME/records --pipeline <trainer run>/backend/<platoon log>/experience_pipeline.jsonl
# It checks that groups formed (closed with members, waves 0/1, slot indices), that >= 1 straggler was cancelled (state
# cancelled, its trial stopped, none of its records in the task's lab record, never handed out, never a peer), and that
# the credit log holds group cases whose baseline counts the group's members.
cd "$(dirname "$0")/../.." || exit 1
export NAME=${NAME:-groups-smoke1}
export RUN_CONFIG=${RUN_CONFIG:-$PWD/configs/runs/groups-smoke.yaml}
export LAB_PRESET=${LAB_PRESET:-deep} LAB_INFLIGHT=${LAB_INFLIGHT:-4}
export LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-900} LAB_EXP_MAX_ITER=${LAB_EXP_MAX_ITER:-60}
export LAB_TOTAL_SECONDS=${LAB_TOTAL_SECONDS:-2700} LAB_TOTAL_STEPS=${LAB_TOTAL_STEPS:-400} LAB_MIN_START_SECONDS=${LAB_MIN_START_SECONDS:-300}
export LAB_SEL_MAX_SECONDS=${LAB_SEL_MAX_SECONDS:-600} LAB_SEL_MAX_ITER=${LAB_SEL_MAX_ITER:-25}
export WANDB_EXP_NAME=${WANDB_EXP_NAME:-9b-groups-smoke}
exec scripts/port/run_labsel_smoke.sh "$@"
