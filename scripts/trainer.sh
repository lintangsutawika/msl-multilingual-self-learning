#!/usr/bin/env bash
# Trainer job of the lifelong loop: MILES PPO (actor + critic, 8 GPUs) on episodes the
# rollout job records in the shared spool. Runs no SGLang; reads the spool, writes
# checkpoints + HF exports to MSL_STORE/RUN_NAME and publishes RUN_NAME/LATEST after each
# save (src/trainer/publisher.py), which the rollout job's weight watcher hot-swaps in.
#
#   qsub -N trainer -j oe -o logs/ -P gai51740 -q R9920261300 -v RTYPE=rt_HF,MILES_SIF=<sif> \
#        -l select=1 -l walltime=24:00:00 scripts/trainer.sh
#
# Entry point: src/trainer/run_train.py, bind-mounted over MILES's example run.py; the
# rollout function is src/trainer/spool_rollout.py.
#
# Resume: a job (or a retry attempt) whose RUN_NAME already has checkpoints continues from
# the last save (actor + critic + optimizer, next step = saved step + 1); resubmit with the
# same RUN_NAME to continue a run past its walltime. RESUME=0 starts fresh.
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT"
: "${MILES_SIF:?set MILES_SIF}"
# Checkpoints live on group storage (/home has a 2 TiB quota; one actor+critic save is ~260 GB).
MSL_ROOT="${MSL_ROOT:-/groups/gai51740/aci18914wh/msl}"   # base/ (torch_dist, seed) + runs/
MSL_STORE="${MSL_STORE:-${MSL_ROOT}/runs}"
RUN_NAME="${RUN_NAME:-trainer-${PBS_JOBID%%.*}}"
export SAVE="${SAVE:-${MSL_STORE}/${RUN_NAME}/checkpoints}"
# MILES_SAVE_HF= (set, empty): no merged HF export; a LoRA run then publishes its adapter (src/trainer/publisher.py)
export MILES_SAVE_HF="${MILES_SAVE_HF-${MSL_STORE}/${RUN_NAME}/hf/step_{rollout_id}}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-${RUN_NAME}}"
mkdir -p "${MSL_STORE}/${RUN_NAME}"
# Qwen3.6-35B-A3B LoRA (src/trainer/run_train.py _lora_overrides): LORA_RANK=16 MEGATRON_MODEL_TYPE=qwen3.6-35B-A3B_lora
# HF_CHECKPOINT=HF_BASE_DIR=<local snapshot> KL_COEF=0 TP_SIZE=2 CP_SIZE=4 DYNAMIC_BATCH=0 LR=1e-5. The patched Megatron-Bridge
# peft_bridge.py (third_party/megatron_bridge/) is always bound: it only changes the shared-outer expert LoRA export.
# Base snapshot: the publisher copies its config/tokenizer files into each HF export.
HF_BASE_DIR="${HF_BASE_DIR:-/home/aci18914wh/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
NUM_ROLLOUT="${NUM_ROLLOUT:-1000}"   # PPO steps before the job ends (lifelong: large)
SPOOL_DIR="${SPOOL_DIR:-${MSL_STORE}/rollout/spool}"
PROG="${REPO_ROOT}/logs/trainer-${PBS_JOBID%%.*}.progress"
# Scratch: /local/<job> (PBS_LOCALDIR) is only ~64 MB on these nodes and Ray's session logs
# filled it ~50 min in (job died on 2026-11-03). Ray's session dir needs a short path (Unix
# socket names), so it goes to /dev/shm; other temp files (torch inductor cache, ...) to group storage.
JOBTAG="${PBS_JOBID:-local-$$}"; JOBTAG="${JOBTAG%%.*}"
RAY_TMP="${RAY_TMP:-/dev/shm/msl-ray-${JOBTAG}}"
LOCAL="${TRAINER_TMP:-${MSL_STORE}/${RUN_NAME}/tmp-${JOBTAG}}"
mkdir -p "$RAY_TMP" "$LOCAL"
trap 'rm -rf "$RAY_TMP" "$LOCAL"' EXIT
NODE_IP="$(hostname -i 2>/dev/null | awk '{print $1}')"; NODE_IP="${NODE_IP:-127.0.0.1}"
export MASTER_ADDR="$NODE_IP" TMPDIR="$LOCAL" RAY_TMPDIR="$RAY_TMP"
export RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE=1 RAY_object_store_memory=5368709120 RAY_raylet_startup_timeout=300
echo "[trainer] start $(date) run=$RUN_NAME save=$SAVE spool=$SPOOL_DIR node_ip=$NODE_IP" > "$PROG"
# ~/.cache/huggingface may be a symlink off /home (2026-11-10: moved to /groups for the /home
# quota); the container only sees bound paths, so bind the cache's real location too.
HF_CACHE_REAL="$(readlink -f "${HOME}/.cache/huggingface" 2>/dev/null || true)"
HF_BIND=()
case "$HF_CACHE_REAL" in /home/*|"") ;; *) HF_BIND=(--bind "${HF_CACHE_REAL}:${HF_CACHE_REAL}") ;; esac
run_trainer() {
  singularity exec --nv --writable-tmpfs --ipc \
    --bind "${REPO_ROOT}/src:/mnt/msl_src" \
    --bind "${REPO_ROOT}/src/trainer/run_train.py:/root/miles/examples/experimental/harbor/run.py" \
    --bind "${REPO_ROOT}/src/trainer/miles_patches/train_async.py:/root/miles/train_async.py" \
    --bind "${REPO_ROOT}/src/trainer/miles_patches/model.py:/root/miles/miles/backends/megatron_utils/model.py" \
    --bind "${REPO_ROOT}/third_party/megatron_bridge/peft_bridge.py:/opt/sglang/lib/python3.12/site-packages/megatron/bridge/models/conversion/peft_bridge.py" \
    --bind "${MSL_ROOT}:${MSL_ROOT}" "${HF_BIND[@]}" \
    --env "MSL_REPO=${REPO_ROOT}" --env "MSL_BASE=${MSL_ROOT}/base" \
    --env "NUM_GPUS=${TRAINER_NUM_GPUS:-8}" --env "CUDA_VISIBLE_DEVICES=${TRAINER_CUDA:-0,1,2,3,4,5,6,7}" \
    --env "ONLINE_MODE=1" --env "SPOOL_DIR=${SPOOL_DIR}" --env "NUM_ROLLOUT=${NUM_ROLLOUT}" \
    --env "TRAIN_GPUS=${TRAIN_GPUS:-8}" --env "TP_SIZE=${TP_SIZE:-4}" --env "CP_SIZE=${CP_SIZE:-2}" --env "MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-80000}" \
    --env "DYNAMIC_BATCH=${DYNAMIC_BATCH:-1}" --env "ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-16}" --env "LR=${LR:-1e-6}" \
    --env "SPOOL_MAX_TOKENS=${SPOOL_MAX_TOKENS:-160000}" --env "SPOOL_MAX_STALENESS=${SPOOL_MAX_STALENESS:-10}" ${SPOOL_SORT:+--env "SPOOL_SORT=${SPOOL_SORT}"} ${SPOOL_STATE:+--env "SPOOL_STATE=${SPOOL_STATE}"} \
    --env "METRIC_DIRECTIONS=${METRIC_DIRECTIONS:-${MSL_ROOT}/base/metric_directions.json}" \
    --env "HF_BASE_DIR=${HF_BASE_DIR}" --env "KEEP_HF=${KEEP_HF:-3}" --env "KEEP_HF_EVERY=${KEEP_HF_EVERY:-20}" --env "KEEP_CKPT=${KEEP_CKPT:-1}" \
    --env "MODEL=${MODEL:-Qwen/Qwen3.5-9B}" --env "RESUME=${RESUME:-1}" ${MEGATRON_MODEL_TYPE:+--env "MEGATRON_MODEL_TYPE=${MEGATRON_MODEL_TYPE}"} ${HF_CHECKPOINT:+--env "HF_CHECKPOINT=${HF_CHECKPOINT}"} ${REF_LOAD:+--env "REF_LOAD=${REF_LOAD}"} --env "KL_COEF=${KL_COEF:-0.01}" ${SEED:+--env "SEED=${SEED}"} ${USE_TIS:+--env "USE_TIS=${USE_TIS}"} ${BF16_GRADS:+--env "BF16_GRADS=${BF16_GRADS}"} ${CRITIC_ONLY_STEPS:+--env "CRITIC_ONLY_STEPS=${CRITIC_ONLY_STEPS}"} ${CRITIC_LR:+--env "CRITIC_LR=${CRITIC_LR}"} ${OBSERVE_ENTROPY:+--env "OBSERVE_ENTROPY=${OBSERVE_ENTROPY}"} ${WANDB_ENTITY:+--env "WANDB_ENTITY=${WANDB_ENTITY}"} ${TASK_BASELINE:+--env "TASK_BASELINE=${TASK_BASELINE}"} ${CRITIC_FREE:+--env "CRITIC_FREE=${CRITIC_FREE}"} ${GLOBAL_BATCH_SIZE:+--env "GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE}"} ${CRITIC_TRAIN_ITERS:+--env "CRITIC_TRAIN_ITERS=${CRITIC_TRAIN_ITERS}"} ${TIS_CLIP:+--env "TIS_CLIP=${TIS_CLIP}"} \
    ${MISMATCH_METRICS:+--env "MISMATCH_METRICS=${MISMATCH_METRICS}"} ${LORA_RANK:+--env "LORA_RANK=${LORA_RANK}"} ${LORA_ALPHA:+--env "LORA_ALPHA=${LORA_ALPHA}"} ${EP_SIZE:+--env "EP_SIZE=${EP_SIZE}"} ${LOG_PROBS_CHUNK_SIZE:+--env "LOG_PROBS_CHUNK_SIZE=${LOG_PROBS_CHUNK_SIZE}"} \
    --env "MASTER_ADDR=${NODE_IP}" --env "TMPDIR=${LOCAL}" --env "RAY_TMPDIR=${RAY_TMP}" \
    --env "RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE=1" --env "RAY_object_store_memory=5368709120" --env "RAY_raylet_startup_timeout=300" \
    "${MILES_SIF}" bash -c "set -euo pipefail
test -d ${SPOOL_DIR} && echo '[trainer] spool visible' >> ${PROG}
cd /root/miles/examples/experimental/harbor
PYTHONPATH=${REPO_ROOT}:${REPO_ROOT}/src:/root/miles:/root/Megatron-LM:/root/miles/examples/experimental/harbor:/root/miles/examples/swe-agent-harbor-docker python3 run.py --mode train --save ${SAVE} --save-interval ${SAVE_INTERVAL:-1} 2>&1 | tee -a ${PROG}"
}
# GPU memory log (every 15 s) next to the progress file: logs/trainer-<job>.gpumem (nvidia-smi on the trainer node)
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader -l 15 \
  >> "${REPO_ROOT}/logs/trainer-${JOBTAG}.gpumem" 2>/dev/null &
GPUMEM_PID=$!
trap 'kill $GPUMEM_PID 2>/dev/null; rm -rf "$RAY_TMP" "$LOCAL"' EXIT
ATTEMPTS="${ATTEMPTS:-5}"
for attempt in $(seq 1 "$ATTEMPTS"); do
  echo "[trainer] attempt $attempt $(date)" >> "$PROG"
  if run_trainer; then echo "[trainer] SUCCEEDED on attempt $attempt" >> "$PROG"; exit 0; fi
  echo "[trainer] attempt $attempt failed; backoff 60s" >> "$PROG"
  sleep 60
done
echo "[trainer] all attempts failed" >> "$PROG"; exit 1
