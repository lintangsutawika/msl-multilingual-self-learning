"""MILES trainer launcher for the lifelong loop: PPO on episodes the rollout job records in the spool."""
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
import typer
from launch_common import agentic_pythonpath_dirs, harbor_env_vars
import miles.utils.external_utils.command_utils as U

@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    mode: str = "train"
    run_id: str = U.create_run_id()
    # MEGATRON_MODEL_TYPE picks MILES' scripts/models/<type>.py (default 9B); set HF_CHECKPOINT, REF_LOAD, HF_BASE_DIR to match
    megatron_model_type: str = os.environ.get("MEGATRON_MODEL_TYPE", "qwen3.5-9B")
    num_gpus_per_node: int = int(os.environ.get("NUM_GPUS", "8"))
    megatron_path: str = "/root/Megatron-LM"
    skip_prepare: bool = True
    base_dir: str = "/root"
    model_name: str = os.environ.get("MEGATRON_MODEL_TYPE", "qwen3.5-9B")
    # Keep the Hub id: --critic-load reuses this, and a local HF dir there makes MILES take its
    # HF loader (bridge mode only). HF exports get config/tokenizer copied by the publisher instead.
    hf_checkpoint: str = os.environ.get("HF_CHECKPOINT", "Qwen/Qwen3.5-9B")
    _msl_repo: str = os.environ.get("MSL_REPO", str(Path(__file__).resolve().parents[1]))
    # Base model inputs on group storage (MSL_BASE): the Megatron torch_dist conversion of the
    # base HF model (actor init + KL reference) and the placeholder prompt file MILES requires
    # (the spool rollout fn ignores its contents).
    _msl_base: str = os.environ.get("MSL_BASE", "/groups/gai51740/aci18914wh/msl/base")
    ref_load: str = os.environ.get("REF_LOAD", f"{_msl_base}/qwen3.5-9B_torch_dist")
    save_dir: str = os.environ.get("SAVE", f"{_msl_repo}/runs/qwen3.5-9b_mlebench_episodes/checkpoints")
    episodes_dir: str = os.environ.get("EPISODES_DIR", f"{_msl_repo}/runs/qwen3.5-9b_mlebench_episodes/episodes")
    max_seq_len: int = 32768
    global_batch_size: int = int(os.environ.get("GLOBAL_BATCH_SIZE", "4"))
    num_rollout: int = int(os.environ.get("NUM_ROLLOUT", "16"))
    save_interval: int = int(os.environ.get("SAVE_INTERVAL", "1"))
    save_hf: str = os.environ.get("MILES_SAVE_HF", f"{_msl_repo}/runs/qwen3.5-9b_mlebench_episodes/checkpoints/hf/step_{{rollout_id}}")  # MILES formats with save_hf.format(rollout_id=...)
    harbor_env_type: str = os.environ.get("HARBOR_ENV_TYPE", "sail")
    harbor_env_kwargs: str = os.environ.get("HARBOR_ENV_KWARGS", "")
    harbor_tasks_dir: str = os.environ.get("HARBOR_TASKS_DIR", f"{_msl_repo}/harbor_tasks/mlebench-low")
    harbor_trials_dir: str = os.environ.get("HARBOR_TRIALS_DIR", f"{_msl_repo}/runs/qwen3.5-9b_mlebench_episodes/harbor_trials")
    prompt_data: str = os.environ.get("PROMPT_DATA", f"{_msl_base}/seed_list.jsonl")
    agent_model_name: str = os.environ.get("AGENT_MODEL_NAME", "qwen3.5-9B")
    agent_timeout: int = int(os.environ.get("AGENT_TIMEOUT", "5400"))
    modal_config_file: str = os.environ.get("MODAL_CONFIG_PATH", "")
    router_external_host: str = os.environ.get("MILES_ROUTER_EXTERNAL_HOST", "127.0.0.1")
    miles_host_ip: str = os.environ.get("MILES_HOST_IP", "")
    wandb_key: str = os.environ.get("WANDB_KEY", "")
    wandb_project: str = os.environ.get("WANDB_PROJECT", "msl-lifelong")
    wandb_entity: str = os.environ.get("WANDB_ENTITY", "lintang-collab")   # W&B team (MILES --wandb-team)
    wandb_run_name: str = os.environ.get("WANDB_RUN_NAME", "trainer")

def cleanup():
    for t in ["sglang", "train.py", "MegatronTrain"]:
        subprocess.run("pgrep -f '%s' | xargs -r kill 2>/dev/null || true" % t, shell=True)
    time.sleep(3)

def _has_ckpt(d: str) -> bool:
    return os.path.isfile(os.path.join(d, "latest_checkpointed_iteration.txt"))


# ----------------------------------------------------------------------------- LoRA (Qwen3.6-35B-A3B)
# LORA_RANK>0 trains a LoRA adapter through Megatron-Bridge (--megatron-to-hf-mode bridge) instead of a full
# fine-tune: HF_CHECKPOINT must then be the LOCAL base snapshot (the bridge builds the model from it; no torch_dist,
# no --ref-load), MEGATRON_MODEL_TYPE e.g. qwen3.6-35B-A3B_lora. Recipe from MILES scripts/run_qwen3_5_35b_a3b_lora.py
# (the TTS project's Qwen3.6 LoRA GRPO): LoRA on attention, GDN in/out projections, routed + shared experts of the
# decoder layers only (not MTP, not the vision tower), shared-outer expert LoRAs. scripts/trainer.sh bind-mounts the
# patched Megatron-Bridge peft_bridge.py (third_party/megatron_bridge/), without which the adapter export names all
# 256 per-expert tensors alike and the exported/served policy drifts away from the trained one.
# Layout: TP <= 2 (num_query_groups=2), EP = TRAIN_GPUS, CP splits each sequence (GDN supports CP; bshd only, since
# megatron-core GatedDeltaNet rejects packed sequences -> micro-batch 1, no dynamic batching).
_LORA_LAYERS = "language_model.decoder.layers.*"
LORA_TARGET_MODULES = ",".join(f"{_LORA_LAYERS}.{m}" for m in (
    "self_attention.linear_qkv", "self_attention.linear_proj",
    "mlp.experts.linear_fc1", "mlp.experts.linear_fc2",
    "mlp.shared_experts.linear_fc1", "mlp.shared_experts.linear_fc2",
    "self_attention.in_proj", "self_attention.out_proj",
))


def _lora_rank() -> int:
    return int(os.environ.get("LORA_RANK", "0") or 0)


def _latest_adapter(save_dir: str) -> str | None:
    """Newest <save>/iter_N/adapter with saved training state (MILES save_checkpoint_with_lora), else None."""
    import glob
    its = sorted(d for d in glob.glob(os.path.join(save_dir, "iter_*", "adapter"))
                 if glob.glob(os.path.join(d, "training_state_rank*.pt")))
    return its[-1] if its else None


def _lora_overrides(args, ppo_args: str) -> tuple[str, str, str]:
    rank = _lora_rank()
    adapter = _latest_adapter(args.save_dir) if os.environ.get("RESUME", "1") == "1" else None
    if adapter:
        print(f"[run_train] LoRA: resuming adapter + optimizer from {adapter}", flush=True)
    ckpt = (f"--hf-checkpoint {args.hf_checkpoint} --megatron-to-hf-mode bridge --save {args.save_dir} "
            f"--save-interval {args.save_interval} "
            + (f"--save-hf {args.save_hf} " if args.save_hf else "")
            + (f"--lora-adapter-path {adapter} " if adapter else ""))
    if adapter:
        # Continue the rollout counter too (iter_N -> next rollout N+1): otherwise MILES restarts at rollout 0, new
        # exports get versions below the one the pool already serves, the weight watcher (monotone versions) ignores
        # them, and the trainer silently learns from a frozen policy until it passes the old version.
        import re as _re
        m = _re.search(r"iter_(\d+)", adapter)
        if m:
            ckpt += f"--start-rollout-id {int(m.group(1)) + 1} "
            print(f"[run_train] LoRA: continuing at rollout {int(m.group(1)) + 1}", flush=True)
    ckpt += (f"--lora-rank {rank} --lora-alpha {os.environ.get('LORA_ALPHA', str(2 * rank))} --lora-dropout 0.0 "
             f'--target-modules "{LORA_TARGET_MODULES}" --experts-shared-outer-loras --no-gradient-accumulation-fusion ')
    tp, cp = int(os.environ.get("TP_SIZE", "2")), int(os.environ.get("CP_SIZE", "4"))
    ngpu = int(os.environ.get("TRAIN_GPUS", "8"))
    perf = (f"--tensor-model-parallel-size {tp} " + ("--sequence-parallel " if tp > 1 else "")
            + f"--pipeline-model-parallel-size 1 --context-parallel-size {cp} "
            f"--expert-model-parallel-size {int(os.environ.get('EP_SIZE', str(ngpu)))} --expert-tensor-parallel-size 1 "
            "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
            f"--qkv-format bshd --micro-batch-size 1 --max-tokens-per-gpu {os.environ.get('MAX_TOKENS_PER_GPU', '40000')} "
            f"--log-probs-chunk-size {os.environ.get('LOG_PROBS_CHUNK_SIZE', '1024')} ")
    # Under LoRA there is no separate reference model (MILES would need a torch_dist copy of the base and swaps it in
    # as full weights); KL_COEF>0 is refused rather than silently ignored.
    if float(os.environ.get("KL_COEF", "0")) != 0.0:
        raise SystemExit("[run_train] LoRA: set KL_COEF=0 (no reference model under LoRA)")
    ppo = ppo_args.replace("--use-kl-loss ", "")
    return ckpt, perf, ppo


def execute(args: ScriptArgs):
    # Resume: when this run already saved (actor in SAVE, critic in SAVE_critic, MILES's
    # default), continue from there with optimizer state; MILES starts at the saved rollout
    # id + 1. Otherwise start fresh: actor from ref_load, critic from the HF checkpoint.
    # RESUME=0 forces a fresh start.
    critic_dir = args.save_dir.rstrip("/") + "_critic"
    resume = os.environ.get("RESUME", "1") == "1" and _has_ckpt(args.save_dir) and _lora_rank() == 0  # LoRA: _lora_overrides
    # Critic-free runs (CRITIC_FREE / TASK_BASELINE: grpo) save no critic, so only the actor checkpoint is needed.
    critic_free = os.environ.get("CRITIC_FREE") == "1" or os.environ.get("TASK_BASELINE") == "1"
    if resume and not critic_free and not _has_ckpt(critic_dir):
        raise SystemExit(f"[run_train] actor checkpoint in {args.save_dir} but no critic checkpoint in {critic_dir}")
    critic_load = critic_dir if resume else args.hf_checkpoint
    if resume:
        step = open(os.path.join(args.save_dir, "latest_checkpointed_iteration.txt")).read().strip()
        print(f"[run_train] resuming from {args.save_dir} (step {step}) and {critic_dir}", flush=True)
    ckpt_args = (f"--hf-checkpoint {args.hf_checkpoint} --ref-load {args.ref_load} --save {args.save_dir} --save-interval {args.save_interval} "
                 + (f"--load {args.save_dir} " if resume else "")
                 + (f"--save-hf {args.save_hf} " if args.save_hf else ""))
    # Long context (episodes reach 150k+ tokens; Qwen3.5-9B allows 262144): context parallelism
    # splits each sequence across CP_SIZE GPUs (MILES passes GDN state between CP ranks);
    # dynamic batching packs samples up to MAX_TOKENS_PER_GPU per micro-batch. Logprobs are
    # computed in LOG_PROBS_CHUNK_SIZE-token chunks: full-vocab logits for an 80k-token
    # micro-batch are ~16 GB and ran out of memory unchunked.
    # MILES places the critic on the SAME GPUs as the actor (it expects --offload-train to
    # page one out while the other trains; we keep offload off, see below), so both models
    # are resident on all TRAIN_GPUS: shard each across all of them.
    tp, cp = os.environ.get("TP_SIZE", "2"), os.environ.get("CP_SIZE", "1")
    dyn = "--use-dynamic-batch-size " if os.environ.get("DYNAMIC_BATCH", "1") == "1" else ""
    perf_args = ("--tensor-model-parallel-size %s --sequence-parallel --pipeline-model-parallel-size 1 --context-parallel-size %s --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 --micro-batch-size 1 --max-tokens-per-gpu %s --log-probs-chunk-size %s %s--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer " % (tp, cp, os.environ.get("MAX_TOKENS_PER_GPU", "16384"), os.environ.get("LOG_PROBS_CHUNK_SIZE", "4096"), dyn))
    # MILES turns --offload-train on by default (model memory paged out between steps); the trainer
    # runs no SGLang, so it buys nothing here, and with it the HF export read paged-out params
    # and wrote all-zero weights (2026-11-03). Only an explicit --no-offload-train disables it.
    # Opt back in with OFFLOAD_TRAIN=1.
    offload = "--offload-train " if os.environ.get("OFFLOAD_TRAIN") == "1" else "--no-offload-train "
    # USE_TIS=1: PPO ratio against the trainer's own old log-probs (Megatron forward pass) plus a truncated
    # importance weight min(pi_old_train / pi_rollout, TIS_CLIP) for the engine mismatch + staleness
    # (Yao et al., off-policy RL note). Default: --use-rollout-logprobs (ratio against the rollout's log-probs).
    # MISMATCH_METRICS=1: also report the trainer-vs-rollout log-prob gap (src/trainer/mismatch_metrics.py; the loss is unchanged)
    mm_args = ("--get-mismatch-metrics --custom-tis-function-path src.trainer.mismatch_metrics.observe_only "
               if os.environ.get("MISMATCH_METRICS") == "1" and os.environ.get("USE_TIS") != "1" else "")
    lp_args = mm_args + ("--use-tis --tis-clip %s --tis-clip-low %s " % (os.environ.get("TIS_CLIP", "2.0"), os.environ.get("TIS_CLIP_LOW", "0"))
               if os.environ.get("USE_TIS") == "1" else "--use-rollout-logprobs ")
    ppo_args = ("--advantage-estimator ppo --critic-load %s %s" % (critic_load, offload) + lp_args + "--use-kl-loss --kl-loss-coef %s --kl-loss-type low_var_kl --entropy-coef 0.0 --eps-clip 0.2 --eps-clip-high 0.28 " % (os.environ.get("KL_COEF", "0.01"),))
    if os.environ.get("CRITIC_FREE") == "1" and os.environ.get("TASK_BASELINE") != "1":
        # Critic-free with advantages computed in the spool itself (e.g. SPOOL_REWARD=lab): grpo without reward
        # normalization uses each sample's reward unchanged as its advantage.
        ppo_args = ("--advantage-estimator grpo --disable-rewards-normalization %s" % offload + lp_args + "--use-kl-loss --kl-loss-coef %s --kl-loss-type low_var_kl --entropy-coef 0.0 --eps-clip 0.2 --eps-clip-high 0.28 " % (os.environ.get("KL_COEF", "0.01"),))
    if os.environ.get("TASK_BASELINE") == "1":
        # Critic-free: the spool subtracts a per-task moving-average baseline from each reward
        # (SPOOL_TASK_BASELINE); grpo without reward normalization uses that number as every token's advantage.
        ppo_args = ("--advantage-estimator grpo --disable-rewards-normalization %s" % offload + lp_args + "--use-kl-loss --kl-loss-coef %s --kl-loss-type low_var_kl --entropy-coef 0.0 --eps-clip 0.2 --eps-clip-high 0.28 " % (os.environ.get("KL_COEF", "0.01"),))
        os.environ["SPOOL_TASK_BASELINE"] = "1"
    optimizer_args = ("--optimizer adam --lr %s " % os.environ.get("LR", "1e-6") + "--lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 ")
    if os.environ.get("ONLINE_MODE"):
        # Online: the trainer never generates. The rollout fn reads closed episodes that the rollout job's
        # forwarder captured into the shared spool. Critic (--advantage-estimator ppo) computes
        # values in-loop; --use-rollout-logprobs makes the captured behavior logprobs the ratio denominator.
        fn = os.environ.get("ROLLOUT_FUNCTION_PATH", "src.trainer.spool_rollout.generate_rollout")
        ingest_args = (
            "--debug-train-only "  # the trainer runs no sglang; rollouts come from the rollout job via the rollout fn
            # After each save: copy config/tokenizer into the HF export, publish LATEST for the
            # rollout job's weight watcher, prune old checkpoints (src/trainer/publisher.py).
            "--custom-megatron-post-save-hook-path src.trainer.publisher.post_save "
            "--rollout-function-path %s "
            "--prompt-data %s --input-key prompt --metadata-key metadata "
            "--rollout-shuffle "
            "--global-batch-size %s --rollout-batch-size %s --num-rollout %s " % (fn, args.prompt_data, os.environ.get("GLOBAL_BATCH_SIZE") or os.environ.get("ROLLOUT_BATCH_SIZE", "8"), os.environ.get("ROLLOUT_BATCH_SIZE", "8"), os.environ.get("NUM_ROLLOUT", "16"))
        # GLOBAL_BATCH_SIZE < ROLLOUT_BATCH_SIZE: several optimizer steps per rollout (actor and critic), e.g. 128 / 32 = 4
        )
        print("[run_train] ONLINE_MODE: rollout-function-path=%s spool=%s" % (fn, os.environ.get("SPOOL_DIR", "")), flush=True)
    else:
        ingest_args = ("--load-debug-rollout-data %s/{rollout_id}.pt --prompt-data %s --input-key prompt --metadata-key metadata --rollout-shuffle --global-batch-size %s --rollout-batch-size %s --num-rollout %s " % (args.episodes_dir, args.prompt_data, args.global_batch_size, args.global_batch_size, args.num_rollout))
    misc_args = ("--attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend flash --actor-num-nodes 1 --actor-num-gpus-per-node %s " % os.environ.get("TRAIN_GPUS", "8"))
    # W&B: on unless WANDB_MODE=disabled. Without an explicit key, wandb uses the ~/.netrc login.
    wandb_args = ""
    if os.environ.get("WANDB_MODE") != "disabled":
        # One W&B run per training run, across restarts: the group/name is WANDB_EXP_NAME (else the run name) with no
        # random suffix, and the run id is kept in <run dir>/wandb_run_id, so a resumed trainer continues the same
        # W&B run (WANDB_RUN_ID + WANDB_RESUME=allow, see extra_env_vars) instead of starting a new one.
        exp_name = os.environ.get("WANDB_EXP_NAME") or args.wandb_run_name
        wandb_args = "--use-wandb --wandb-project %s --wandb-group %s --disable-wandb-random-suffix " % (args.wandb_project, exp_name)
        if args.wandb_entity:
            wandb_args += "--wandb-team %s " % args.wandb_entity
        key = args.wandb_key or os.environ.get("WANDB_API_KEY", "")
        if key:
            wandb_args += "--wandb-key %s " % key
    # SEED (env): Megatron/MILES --seed; unset keeps MILES' default (1234)
    seed_args = ("--seed %s " % os.environ["SEED"]) if os.environ.get("SEED") else ""
    # DUMP_DETAILS=<dir>: MILES --dump-details (rollout batch, train data, per-call policy-loss tensors), for the
    # one-batch parity check against the platoon/miles-tinker backend (docs/port/platoon-c3.md)
    seed_args += ("--dump-details %s " % os.environ["DUMP_DETAILS"]) if os.environ.get("DUMP_DETAILS") else ""
    # BF16_GRADS=1: bf16 gradient buffers (--grad-reduce-in-bf16 --main-grads-dtype bf16) instead of fp32
    # accumulation; halves the DDP grad buffer. Needed for 27B on one 8xH200 node: the fp32 buffer
    # (39.4 GiB/GPU) plus the colocated critic (62.9 GiB) ran out of memory at init (2026-11-17).
    if os.environ.get("BF16_GRADS") == "1":
        misc_args = misc_args.replace("--accumulate-allreduce-grads-in-fp32 ", "--grad-reduce-in-bf16 --main-grads-dtype bf16 ")
    # CRITIC_ONLY_STEPS=N: value-function warm-up (MILES --num-critic-only-steps): the first N steps train only the
    # critic, the actor stays frozen (so the rollout keeps serving the base policy). CRITIC_LR: separate critic lr.
    critic_args = ("--num-critic-only-steps %s " % os.environ["CRITIC_ONLY_STEPS"]) if os.environ.get("CRITIC_ONLY_STEPS") else ""
    if os.environ.get("CRITIC_ONLY_STEPS"):  # the spool counts staleness from the first actor step
        os.environ["SPOOL_CRITIC_ONLY_STEPS"] = os.environ["CRITIC_ONLY_STEPS"]
    critic_args += ("--critic-lr %s " % os.environ["CRITIC_LR"]) if os.environ.get("CRITIC_LR") else ""
    # OBSERVE_ENTROPY=1: log the policy entropy (train/entropy_loss) without adding it to the loss (entropy coef stays 0)
    critic_args += "--observe-training-entropy " if os.environ.get("OBSERVE_ENTROPY") == "1" else ""
    if _lora_rank() > 0:
        ckpt_args, perf_args, ppo_args = _lora_overrides(args, ppo_args)
    train_args = ckpt_args + perf_args + ppo_args + optimizer_args + ingest_args + misc_args + wandb_args + seed_args + critic_args
    _msl_src = str(Path(__file__).resolve().parent)
    wandb_env = {}
    if os.environ.get("WANDB_MODE") != "disabled":
        import secrets, string
        id_file = Path(args.save_dir).parent / "wandb_run_id"
        if id_file.is_file() and id_file.read_text().strip():
            run_id = id_file.read_text().strip()
        else:
            run_id = "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(8))
            id_file.parent.mkdir(parents=True, exist_ok=True)
            id_file.write_text(run_id + "\n")
        wandb_env = {"WANDB_RUN_ID": run_id, "WANDB_RESUME": "allow"}
        print(f"[run_train] W&B run {run_id} (group/name {os.environ.get('WANDB_EXP_NAME') or args.wandb_run_name}; resumes it if it exists)", flush=True)
    extra_env_vars = {"PYTHONPATH": ":".join([_msl_src, args.megatron_path, *agentic_pythonpath_dirs(), str(U.repo_base_dir)]), **harbor_env_vars(args), "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"), "EPISODE_CHECKER_MODULE": "src.episode.mlebench", **wandb_env, **{k: v for k, v in os.environ.items() if k.startswith("SPOOL_") or k in ("METRIC_DIRECTIONS", "HF_BASE_DIR", "LORA_RANK", "KEEP_HF", "KEEP_HF_EVERY", "KEEP_CKPT", "CRITIC_TRAIN_ITERS")}}
    U.execute_train(train_args=train_args, config=args, num_gpus_per_node=args.num_gpus_per_node, megatron_model_type=args.megatron_model_type, megatron_path=args.megatron_path, extra_env_vars=extra_env_vars, train_script="train_async.py")

@U.dataclass_cli
def main(args: ScriptArgs):
    cleanup(); args.skip_prepare = True; execute(args)

if __name__ == "__main__":
    main()
