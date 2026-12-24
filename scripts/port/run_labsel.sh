#!/bin/bash
# labsel1 = accum2 + the selector (docs/labsel/DESIGN.md): when a task leaves the active set after its LAB_TASK_QUOTA
# experiments of a visit (and they have finished), ONE selector trial reads the task's record and nominates one of the
# top LAB_SEL_TOP_M (5) submitted experiments by validation score as the lab's final answer (LAB_SEL_MAX_ITER 25 steps,
# LAB_SEL_MAX_SECONDS 900 s). Its advantage (SPOOL_LAB_SELECTOR=1): A_sel = SPOOL_SEL_WEIGHT x [R_test(nominee) -
# R_test(best-val candidate)], no nomination SPOOL_SEL_NONOM_A (-0.1); trained in the same batches as experiments.
# Experiments are exactly accum2:
# 9B asynchronous accumulating-lab run 1 (docs/accum/DESIGN.md): one experiment per trial/sandbox; each starts from a
# snapshot of its task's record (runs/rollout-$NAME/records/<task>) and its record is merged back as soon as it ends.
# LAB_INFLIGHT experiments in flight, ~LAB_PER_TASK per active task (staggered), tasks rotate (LAB_TASK_QUOTA per visit).
# R = test-split percentile of the submitted file; A = R - mean R of the task's finished experiments within
# window = +-SPOOL_LAB_WINDOW record indices (default: SPOOL_MAX_STALENESS) (>= SPOOL_LAB_MIN_PEERS, else after SPOOL_LAB_PEER_TIMEOUT the task's running mean);
# accum2: A = (1-SPOOL_LAB_ALPHA)*peer/1.1 + SPOOL_LAB_ALPHA*headroom-closed vs R_frontier (SPOOL_LAB_FRONTIER_REF best|randk|topk, K);
# every experiment is trained. Budget per experiment (deep): 150 min, 500 calls, 600 s commands, 2 CPUs / 16 GB.
# Mixed GPU/CPU sandboxes (LAB_MIXED=1, default; docs/labsel/DESIGN.md §8): the GPU/memory-bound tasks of LAB_GPU_TASKS
# (base/gpu_tasks_dojo.json, 21 of 113) run in shared-GPU sandboxes (4 experiments per H200, 5 CPUs / 55 GB each, CUDA
# PyTorch image, prompt states the shared GPU) on 2 rt_HF hosts x 32 = 64 (LAB_INFLIGHT_GPU); the rest and every selector
# in CPU sandboxes (2 CPUs / 16 GB) on 6 rt_HC hosts x 16 = 96 (LAB_INFLIGHT_CPU). GPU tasks are oversampled to
# LAB_GPU_TASK_FRAC (0.4) of the active tasks. Nodes: 3 inference + 1 trainer + 2 GPU sandbox hosts = 6 rt_HF; 6 CPU
# sandbox hosts + 1 client = 7 rt_HC. LAB_MIXED=0: the old single CPU fleet (10 rt_HC x 16).
# Full FT of Qwen3.5-9B, lr 2e-6, batch 128, 100 steps, staleness 6.
#   scripts/port/run_labsel.sh start | status | stop [--drain] [--services] | restart-trainer
# Default stack (scripts/port/launch_lab.sh, docs/port/README.md "Defaults and opt-outs"): trainer algorithm (platoon) +
# miles-tinker Trainer on the lent pool nodes (single-key pool msl-pool-labsel1-plat.json), the external LabAgent, the
# experience service and the run config RUN_CONFIG (default configs/runs/labsel1.yaml: `credit: lab`, per-experiment loss
# norm, task groups (dispatch.group_size, trainer.batch_groups), steps, lr, KL; on this path the SPOOL_* / batch / NUM_ROLLOUT / LR exports below are the old
# path's and are NOT read by the trainer: change the run config instead). Check with
#   scripts/port/run_labsel.sh dry-run
# Opt-out, the old path: TRAINER_KIND=miles (alias TRAINER_BACKEND=miles) (MILES trainer + weight watcher, installed agent, forwarder spool,
# msl-pool-labsel1.json, the environment below).
cd "$(dirname "$0")/../.." || exit 1
export LAB_MIXED=${LAB_MIXED:-1}
if [ "$LAB_MIXED" = 1 ]; then
  export HPCSB_FLEET_SPEC=${HPCSB_FLEET_SPEC:-$PWD/configs/sandboxhost/msl-fleet-labsel1-cpu.json}
  export HPCSB_FLEET_SPEC_GPU=${HPCSB_FLEET_SPEC_GPU:-$PWD/configs/sandboxhost/msl-fleet-labsel1-gpu.json}
  export LAB_GPU_TASKS=${LAB_GPU_TASKS:-/groups/gai51740/aci18914wh/msl/base/gpu_tasks_dojo.json}
  # GPU-pool variant of TASKS (scripts/port/make_gpu_tasks.py; prepared image: scripts/port/build_lite_image.sh TV=<it>)
  export DISPATCH_TASKS_DIR_GPU=${DISPATCH_TASKS_DIR_GPU:-/groups/gai51740/aci18914wh/msl/data/mle-dojo-harbor-tasks-v2-nokaggle-accum-reward-gpu/tasks}
  export LAB_GPU_TASK_FRAC=${LAB_GPU_TASK_FRAC:-0.4} LAB_GPU_CPUS=${LAB_GPU_CPUS:-5} LAB_GPU_MEMORY_MB=${LAB_GPU_MEMORY_MB:-56320} LAB_GPU_THREADS=${LAB_GPU_THREADS:-5}
  export LAB_INFLIGHT_GPU=${LAB_INFLIGHT_GPU:-64} LAB_INFLIGHT_CPU=${LAB_INFLIGHT_CPU:-96}
else
  export HPCSB_FLEET_SPEC=${HPCSB_FLEET_SPEC:-$PWD/configs/sandboxhost/msl-fleet-labsel1.json}
fi
# TRAINER_KIND / TRAINER_BACKEND unset = the default (platoon): the single-key copy of the pool; launch_lab.sh resolves the rest.
export NAME=${NAME:-labsel1} POOL_SPEC=${POOL_SPEC:-$PWD/configs/pool/msl-pool-labsel1$([ "${TRAINER_KIND:-${TRAINER_BACKEND:-platoon}}" = platoon ] && echo -plat).json}
export RUN_CONFIG=${RUN_CONFIG:-$PWD/configs/runs/labsel1.yaml}
# Task copies whose verifier also grades the experiment's submission on the test split (scripts/port/make_accum_tasks.py).
# The verifier also writes each experiment's REWARD per split (task-owned rewards; the trainer skips grades without them).
export TASKS=${TASKS:-/groups/gai51740/aci18914wh/msl/data/mle-dojo-harbor-tasks-v2-nokaggle-accum-reward/tasks}
export SATURATED=${SATURATED:-/groups/gai51740/aci18914wh/msl/base/saturated_tasks_dojo_accum.json}
# Saturated tasks (agents beat the leaderboard's #1: the percentile reward pins at 1, no advantage) are not trained on:
# the dispatcher never schedules them (src/rollout/dispatch.py saturated_tasks).
export DISPATCH_EXCLUDE_SATURATED=${DISPATCH_EXCLUDE_SATURATED:-1}
export LAB_INFLIGHT=${LAB_INFLIGHT:-160} LAB_PER_TASK=${LAB_PER_TASK:-4} LAB_TASK_QUOTA=${LAB_TASK_QUOTA:-8}
export ROUNDS_IN_FLIGHT=$LAB_INFLIGHT DISPATCH_LAUNCH_BATCH=${DISPATCH_LAUNCH_BATCH:-16}
export LAB_CPUS=${LAB_CPUS:-2} LAB_MEMORY_MB=${LAB_MEMORY_MB:-16384}
# Lab format v2 deep (docs/labsel/LAB_V2.md §3; the training default): 2 parallel experiments per visit, 150 min / 500
# steps per experiment (LAB_EXP_MAX_SECONDS / LAB_EXP_MAX_ITER override); a visit runs for the lab's budget
# (LAB_TOTAL_SECONDS / LAB_TOTAL_STEPS, the lab's defaults 41400 s / 3000 steps). Threads stay the sandbox's CPUs.
export LAB_PRESET=${LAB_PRESET:-deep} LAB_THREADS=${LAB_THREADS:-$LAB_CPUS} TERMINAL_MAX_TIMEOUT=${TERMINAL_MAX_TIMEOUT:-600}
# The task's agent timeout (7200 s) x 2 covers a 150-min experiment + its 5-min watchdog grace; the outer kill above it.
export AGENT_TIMEOUT_MULTIPLIER=${AGENT_TIMEOUT_MULTIPLIER:-2} TRIAL_MAX_SECONDS=${TRIAL_MAX_SECONDS:-14400} DISPATCH_TRIAL_TIMEOUT=${DISPATCH_TRIAL_TIMEOUT:-18000}
export LAB_MIN_FIELD_CHARS=${LAB_MIN_FIELD_CHARS:-20} LAB_VALIDATE_CAP=${LAB_VALIDATE_CAP:-5} LAB_DIR_CODE_LEN=${LAB_DIR_CODE_LEN:-16}
export LAB_KEEP_MAX_MB=${LAB_KEEP_MAX_MB:-200} LAB_CODE_MAX_MB=${LAB_CODE_MAX_MB:-10} DISPATCH_LAB_RECORD=${DISPATCH_LAB_RECORD:-1}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-128} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-128} SPOOL_MAX_STALENESS=${SPOOL_MAX_STALENESS:-6}
export NUM_ROLLOUT=${NUM_ROLLOUT:-100} SAVE_INTERVAL=${SAVE_INTERVAL:-2} KEEP_HF_EVERY=${KEEP_HF_EVERY:-10} LR=${LR:-2e-6} WALLTIME=${WALLTIME:-72:00:00}
export SPOOL_REWARD=lab_accum SPOOL_LAB_ADV_CENTER=${SPOOL_LAB_ADV_CENTER:-none} SPOOL_LAB_NOVELTY_LAMBDA=${SPOOL_LAB_NOVELTY_LAMBDA:-0}
export SPOOL_LAB_WINDOW=${SPOOL_LAB_WINDOW:-} SPOOL_LAB_MIN_PEERS=${SPOOL_LAB_MIN_PEERS:-2} SPOOL_LAB_PEER_TIMEOUT=${SPOOL_LAB_PEER_TIMEOUT:-10800}
export SPOOL_LAB_FRONTIER_BONUS=${SPOOL_LAB_FRONTIER_BONUS:-0} SPOOL_LAB_ALPHA=${SPOOL_LAB_ALPHA:-0.5} SPOOL_LAB_FRONTIER_REF=${SPOOL_LAB_FRONTIER_REF:-topk} SPOOL_LAB_FRONTIER_K=${SPOOL_LAB_FRONTIER_K:-5} SPOOL_LAB_NORMALIZE=${SPOOL_LAB_NORMALIZE:-1} LAB_TASK_GAP=${LAB_TASK_GAP:-120} SPOOL_LAB_NOVAL_R=${SPOOL_LAB_NOVAL_R:--0.1}
# LAB_VALIDATE=off: no validation oracle in the sandbox (agents validate on their own split, report --self-score);
# SPOOL_LAB_REWARD_SPLIT=test|val: R from the submitted file's test-split score or its signed validation score (accum1: val).
# accum1 (user, 2026-12-12): validate on, at most 5 per experiment, reward on the submitted file's VALIDATION score;
# every submission is still graded on the TEST split host-side and logged (overfitting monitor; never shown to agents).
export LAB_VALIDATE=${LAB_VALIDATE:-on} SPOOL_LAB_REWARD_SPLIT=${SPOOL_LAB_REWARD_SPLIT:-val}
# The selector (dispatcher + runner: LAB_*; trainer: SPOOL_*).
export LAB_SELECTOR=${LAB_SELECTOR:-1} LAB_SEL_TOP_M=${LAB_SEL_TOP_M:-8} LAB_SEL_MAX_ITER=${LAB_SEL_MAX_ITER:-40} LAB_SEL_MAX_SECONDS=${LAB_SEL_MAX_SECONDS:-900} LAB_SEL_NUDGES=${LAB_SEL_NUDGES:-2}
# Lab format v2 (docs/labsel/LAB_V2.md): auto-submit of the best validated file, time warning, watchdog, PID-namespace
# isolation per experiment; SPOOL_LAB_AUTO_SUBMIT_R_FACTOR scales an auto-submitted experiment's R (1 = as submitted).
export LAB_AUTO_SUBMIT=${LAB_AUTO_SUBMIT:-1} LAB_TIME_WARN_SECONDS=${LAB_TIME_WARN_SECONDS:-600} LAB_EXP_GRACE_SECONDS=${LAB_EXP_GRACE_SECONDS:-300}
export LAB_ISOLATE=${LAB_ISOLATE:-1} LAB_SEL_TAGSETS=${LAB_SEL_TAGSETS:-0} SPOOL_LAB_AUTO_SUBMIT_R_FACTOR=${SPOOL_LAB_AUTO_SUBMIT_R_FACTOR:-1.0}
export SPOOL_LAB_SELECTOR=${SPOOL_LAB_SELECTOR:-$LAB_SELECTOR} SPOOL_SEL_WEIGHT=${SPOOL_SEL_WEIGHT:-1} SPOOL_SEL_NONOM_A=${SPOOL_SEL_NONOM_A:--0.1}
if [ "$LAB_VALIDATE" = off ] && [ "$SPOOL_LAB_REWARD_SPLIT" = val ]; then
  echo "run_accum.sh: SPOOL_LAB_REWARD_SPLIT=val needs validation scores, but LAB_VALIDATE=off records none; use test" >&2; exit 2
fi
export WANDB_EXP_NAME=${WANDB_EXP_NAME:-9b-${NAME}-lr${LR:-2e-6}-valreward-cap5-win${SPOOL_LAB_WINDOW:-$SPOOL_MAX_STALENESS}-a${SPOOL_LAB_ALPHA}-${SPOOL_LAB_FRONTIER_REF}${SPOOL_LAB_FRONTIER_K}-sel${LAB_SEL_TOP_M}$([ "$LAB_MIXED" = 1 ] && echo "-gpu${LAB_GPU_TASK_FRAC}")}  # one W&B run across trainer restarts
if [ "$LAB_MIXED" = 1 ] && { [ "${1:-}" = start ] || { [ "${1:-}" = up ] && { [ "${2:-}" = all ] || [ "${2:-}" = inference ]; }; }; }; then
  # The GPU pool needs its variant tree and its prepared (CUDA PyTorch) image; without the image every trial would
  # replay the pip install of torch in its sandbox.
  [ -f "$LAB_GPU_TASKS" ] || { echo "run_labsel.sh: LAB_GPU_TASKS $LAB_GPU_TASKS not found" >&2; exit 2; }
  python3 - "$LAB_GPU_TASKS" "$DISPATCH_TASKS_DIR_GPU" <<'PY' || { echo "run_labsel.sh: build it: python3 scripts/port/make_gpu_tasks.py --dst $DISPATCH_TASKS_DIR_GPU (in a job), then qsub -P gai51740 -q R9920261300 -v RTYPE=rt_HC,TV=$DISPATCH_TASKS_DIR_GPU -l select=1 -l walltime=02:00:00 scripts/port/build_lite_image.sh" >&2; exit 2; }
import json, sys
from pathlib import Path
want = [k for k in json.load(open(sys.argv[1])) if not k.startswith("_")]
miss = [t for t in want if not (Path(sys.argv[2]) / t / "task.toml").is_file()]
if miss:
    sys.exit(f"GPU tasks missing in {sys.argv[2]}: {miss}")
PY
  MAIN_CHECKOUT="$(cd "$(git rev-parse --git-common-dir)/.." && pwd)"
  VPY=${MSL_VENV:-$([ -x .venv/bin/python ] && echo "$PWD/.venv" || echo "$MAIN_CHECKOUT/.venv")}/bin/python
  "$VPY" - "$DISPATCH_TASKS_DIR_GPU" <<'PY' || { echo "run_labsel.sh: build the GPU prepared image: qsub -P gai51740 -q R9920261300 -v RTYPE=rt_HC,TV=$DISPATCH_TASKS_DIR_GPU -l select=1 -l walltime=02:00:00 scripts/port/build_lite_image.sh" >&2; exit 2; }
import sys
from pathlib import Path
sys.path.insert(0, ".")
from src.sandbox.hpc_sandbox_env import DockerfileInfo, prepared_signature
tv = Path(sys.argv[1]); prep = Path("/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared")
sigs = {prepared_signature(DockerfileInfo(d / "environment/Dockerfile").steps, DockerfileInfo(d / "environment/Dockerfile").image)[0]
        for d in tv.iterdir() if (d / "environment/Dockerfile").is_file()}
missing = [s for s in sigs if not (prep / f"{s}.sif").is_file()]
print(f"GPU pool prepared image(s) {sorted(sigs)}: {'MISSING ' + str(missing) if missing else 'ok'}")
sys.exit(1 if missing else 0)
PY
fi
exec scripts/port/launch_lab.sh "$@"
