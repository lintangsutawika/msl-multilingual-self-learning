#!/bin/bash
# Smoke of lab format v2 in TRAINING mode (docs/labsel/LAB_V2.md): scripts/port/run_labsel_mixed_smoke.sh (1 pool node,
# 1 GPU sandbox host, 1 CPU sandbox host, 1 trainer, 2 GPU + 2 CPU tasks, 2 steps) with short experiments, the time
# warning 4 min before their 10-min cap, auto-submit, isolation, and LAB_TEST_KILLALL=exp: every experiment's first
# command starts with broad kills (kill -9 -1, pkill python, kill every python), which must not reach the runner.
# Stop with: NAME=lv2-smoke1 scripts/port/run_labv2_smoke.sh stop --services
cd "$(dirname "$0")/../.." || exit 1
export NAME=${NAME:-lv2-smoke1} WANDB_EXP_NAME=${WANDB_EXP_NAME:-9b-labv2-smoke}
export LAB_EXP_MAX_SECONDS=${LAB_EXP_MAX_SECONDS:-600} LAB_TIME_WARN_SECONDS=${LAB_TIME_WARN_SECONDS:-240}
export LAB_EXP_GRACE_SECONDS=${LAB_EXP_GRACE_SECONDS:-120} LAB_TEST_KILLALL=${LAB_TEST_KILLALL-exp}
export LAB_AUTO_SUBMIT=${LAB_AUTO_SUBMIT:-1} LAB_ISOLATE=${LAB_ISOLATE:-1} SPOOL_LAB_AUTO_SUBMIT_R_FACTOR=${SPOOL_LAB_AUTO_SUBMIT_R_FACTOR:-1.0}
exec scripts/port/run_labsel_mixed_smoke.sh "$@"
