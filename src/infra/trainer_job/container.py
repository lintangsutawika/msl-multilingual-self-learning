"""The trainer engine's container: serve_tinker's arguments, the `singularity exec` argv, and the Ray head that runs
inside it (from harnessforge.train.gateway, external 1-node mode only: miles attaches engines MSL lent, so there are
no miles-managed engines, no rollout nodes and no pbsdsh workers).

    python3 -m src.infra.trainer_job.container inner-head --run-dir D --ip IP --port P --local-ckpt DIR   (in the SIF)
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .run import TrainerRun

RAY_PORT = 6379
DASH_PORT = 8265
REPO = Path(__file__).resolve().parents[3]
TRAIN_MODES = ("full", "lora")
LORA_DEFAULTS: dict[str, Any] = {"slots": 8, "rank": 32, "alpha": 32,
                                 "targets": ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]}


def train_mode(run: TrainerRun) -> str:
    mode = str(run.gateway.get("train_mode", "full"))
    if mode not in TRAIN_MODES:
        raise ValueError(f"gateway.train_mode must be one of {TRAIN_MODES}, not {mode!r}")
    return mode


def weight_sync(run: TrainerRun) -> str:
    return str(run.gateway.get("weight_sync", "broadcast" if train_mode(run) == "lora" else "disk-delta"))


def lora_config(run: TrainerRun) -> dict[str, Any]:
    L = {**LORA_DEFAULTS, **(run.gateway.get("lora") or {})}
    if int(L["slots"]) < 1 or int(L["rank"]) < 1:
        raise ValueError(f"gateway.lora slots and rank must be >= 1, got {L}")
    targets = L["targets"]
    if isinstance(targets, str):
        targets = [t.strip() for t in targets.split(",") if t.strip()]
    return {"slots": int(L["slots"]), "rank": int(L["rank"]), "alpha": int(L["alpha"]), "targets": list(targets)}


def tinker_port(run: TrainerRun, job_id: str = "") -> int:
    p = int(run.gateway.get("port") or 0)
    if p:
        return p
    digits = "".join(c for c in job_id.split(".")[0] if c.isdigit()) or "0"
    return 20000 + int(digits) % 20000


def serve_args(run: TrainerRun, *, port: int, addrs: list[str] | None = None) -> list[str]:
    """serve_tinker.py's flags (the model architecture flags come from miles' scripts/models/<type>.py)."""
    g, m = run.gateway, run["model"]
    local_ckpt = run.engine_local_dir()
    # device: miles renders SGLang's argv on a GPU-less manager actor; name it explicitly
    sg = {"device": "cuda", "mem-fraction-static": 0.85, "context-length": 65536,
          "chunked-prefill-size": 8192, "max-running-requests": 256, **(g.get("sglang") or {})}
    lora = train_mode(run) == "lora"
    tp = int(g.get("tp", 1 if lora else 2))
    sync = weight_sync(run)
    trainer_gpus = int(g.get("trainer_gpus", 8))
    if trainer_gpus != 8:
        raise ValueError("gateway.trainer_gpus must be 8 (the trainer engine has its node to itself)")
    if trainer_gpus % tp:
        raise ValueError("gateway.trainer_gpus must be a multiple of gateway.tp")
    if lora and int(sg.get("tokenizer-worker-num", 1)) != 1:
        raise ValueError("gateway.train_mode lora needs sglang tokenizer-worker-num 1 (one LoRA registry)")
    args = [
        "--hf-checkpoint", m["hf_checkpoint"],
        # LoRA: the frozen base comes from --hf-checkpoint (the bridge's HF load hides the adapters)
        # mainline loads the trainer from --hf-checkpoint (it asserts trainer and engines load the same frozen HF base):
        # no --ref-load there (model.ref_load null)
        *([] if lora or not m.get("ref_load") else ["--ref-load", m["ref_load"]]),
        "--tinker-train-mode", train_mode(run), "--tinker-server-port", str(port),
        "--tinker-checkpoint-root", str(run.paths.tinker_root),
        "--tinker-base-model", m["name"],
        "--tinker-lease-timeout-s", str(int(g.get("lease_timeout_s", 3600))),
        "--tinker-max-concurrent-samples", str(int(g.get("max_concurrent_samples", 512))),
        "--tinker-max-tokens-per-datum", str(int(g.get("max_tokens_per_datum",
                                                       run["train"].get("context_window_length", 32768)))),
        "--optimizer", "adam", "--lr", str(run["train"].get("optimizer", {}).get("learning_rate", 1e-6)),
        "--tensor-model-parallel-size", str(tp),
        *(["--sequence-parallel"] if tp > 1 else []),
        "--pipeline-model-parallel-size", "1", "--context-parallel-size", "1",
        "--use-dynamic-batch-size", "--max-tokens-per-gpu", str(int(g.get("max_tokens_per_gpu", 65536))),
        "--recompute-granularity", "full", "--recompute-method", "uniform", "--recompute-num-layers", "1",
        "--rollout-temperature", "1.0",
        "--rollout-num-gpus-per-engine", "1",
        "--pause-generation-mode", "retract",
        "--update-weight-buffer-size", str(int(g.get("update_weight_buffer_size", 1 << 30))),
        "--num-gpus-per-node", "8", "--actor-num-nodes", "1", "--actor-num-gpus-per-node", str(trainer_gpus),
        "--attention-dropout", "0.0", "--hidden-dropout", "0.0",
        "--accumulate-allreduce-grads-in-fp32", "--attention-softmax-in-fp32",
        "--attention-backend", "flash",
    ]
    if lora:
        L = lora_config(run)
        args += ["--multi-lora-n-adapters", str(L["slots"]), "--lora-rank", str(L["rank"]),
                 "--lora-alpha", str(L["alpha"]), "--lora-dropout", "0.0",
                 "--target-modules", ",".join(L["targets"]),
                 "--megatron-to-hf-mode", "bridge", "--no-gradient-accumulation-fusion",
                 "--sglang-lora-backend", str(g.get("lora_backend", "triton"))]
    if not lora and g.get("megatron_to_hf_mode"):
        # mainline full FT loads the HF base through megatron-bridge (args.load falls back to --hf-checkpoint), as its
        # own examples do; serve_tinker asserts the trainer loads the engines' frozen HF base
        args += ["--megatron-to-hf-mode", str(g["megatron_to_hf_mode"])]
    if g.get("log_probs_chunk_size"):
        args += ["--log-probs-chunk-size", str(int(g["log_probs_chunk_size"]))]
    for k, v in sg.items():
        args += [f"--sglang-{k}", str(v)]
    # msl-kl takes a --rollout-external switch; mainline derives it from the addresses (and refuses the switch)
    engines = run.engine_addrs() if addrs is None else addrs
    args += [*(["--rollout-external"] if g.get("rollout_external_flag", True) else []),
             "--rollout-external-engine-addrs", *engines]
    if not g.get("rollout_external_flag", True):
        # mainline sizes its (external) SGLang model group from --rollout-num-gpus, as its external-rollout e2e test
        # passes it; msl-kl derives it from the address list and refuses another value
        args += ["--rollout-num-gpus", str(len(engines))]
    if sync == "disk-delta":
        args += ["--update-weight-transfer-mode", "disk-delta",
                 "--update-weight-disk-dir", str(run.paths.delta_dir),
                 "--update-weight-local-checkpoint-dir", local_ckpt,
                 "--update-weight-delta-encoding", g.get("delta_encoding", "xor")]
    elif sync != "broadcast":
        raise ValueError(f"gateway.weight_sync must be disk-delta or broadcast, not {sync!r}")
    return args + [str(a) for a in g.get("extra_args", [])]


def hf_cache_binds() -> list[str]:
    """~/.cache/huggingface may be a symlink off /home; the container only sees bound paths."""
    p = Path.home() / ".cache" / "huggingface"
    real = p.resolve() if p.exists() else p
    return [] if str(real).startswith("/home/") else [f"{real}:{real}"]


def container_argv(run: TrainerRun, *, node_local: str, ifname: str = "", master: str = "",
                   extra_env: dict[str, str] | None = None) -> list[str]:
    """`singularity exec ... <sif>` (append the command). The repo is on the container's PYTHONPATH (src.infra)."""
    g = run.gateway
    extra_site = [g["extra_site"]] if g.get("extra_site") else []     # mainline images ship their own tinker SDK
    binds = [f"{g['miles_src']}:/root/miles", *extra_site, str(run.dir), node_local,
             *hf_cache_binds(), str(REPO), *g.get("binds", ["/groups"])]
    env = {
        "PYTHONPATH": ":".join(["/root/miles", "/root/Megatron-LM", *extra_site, str(REPO)]),
        "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONFAULTHANDLER": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TMPDIR": f"{node_local}/tmp", "RAY_TMPDIR": f"{node_local}/ray",
        "TRITON_CACHE_DIR": f"{node_local}/triton", "TORCHINDUCTOR_CACHE_DIR": f"{node_local}/inductor",
        "FLASHINFER_WORKSPACE_DIR": f"{node_local}/flashinfer", "XDG_CACHE_HOME": f"{node_local}/xdg",
        "RAY_memory_monitor_refresh_ms": "0", "RAY_raylet_startup_timeout": "300",
        "RAY_AUTH_MODE": "token", "RAY_AUTH_TOKEN_PATH": str(run.paths.secrets / "ray_token"),
        "MILES_SCRIPT_EXTERNAL_RAY": "1", "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        # ABCI jobs set CUDA_VISIBLE_DEVICES to GPU UUIDs; miles parses Ray's GPU ids as ints
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(8))),
        "WANDB_MODE": "disabled",
        **({"NCCL_SOCKET_IFNAME": ifname, "GLOO_SOCKET_IFNAME": ifname} if ifname else {}),
        **({"MASTER_ADDR": master} if master else {}),
        **{k: str(v) for k, v in (g.get("env") or {}).items()},
        **(extra_env or {}),
    }
    argv = ["singularity", "exec", "--nv"]
    for b in dict.fromkeys(binds):
        argv += ["--bind", b]
    for k, v in env.items():
        argv += ["--env", f"{k}={v}"]
    return argv + [g["sif"]]


def _ray(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["ray", *args], check=check, text=True, capture_output=not check)


def inner_head(run_dir: str, ip: str, port: int, local_ckpt: str, gpus: int = 8) -> int:
    """Inside the container: a 1-node Ray head, then `ray job submit ... serve_tinker.py <args>`."""
    run = TrainerRun.load(Path(run_dir) / "run.json")
    _ray("start", "--head", f"--node-ip-address={ip}", f"--port={RAY_PORT}", "--dashboard-host=127.0.0.1",
         f"--dashboard-port={DASH_PORT}", "--num-gpus", str(gpus),
         "--temp-dir", os.environ.get("RAY_TMPDIR", "/tmp/ray"), "--disable-usage-stats")
    import ray  # noqa: PLC0415  (in the container)
    ray.init(address=f"{ip}:{RAY_PORT}", logging_level="ERROR")
    t0 = time.time()
    while ray.cluster_resources().get("GPU", 0) < gpus:
        if time.time() - t0 > 900:
            print(f"only {ray.cluster_resources().get('GPU', 0)} of {gpus} GPUs joined", flush=True)
            return 1
        time.sleep(10)
    ray.shutdown()
    print(f"ray cluster up: {gpus} GPUs after {time.time() - t0:.0f}s", flush=True)
    try:   # mainline moved it
        from miles.utils.external_utils.model_args_utils import shell_safe_model_args  # noqa: PLC0415
    except ImportError:
        from miles.utils.external_utils.command_utils import shell_safe_model_args  # noqa: PLC0415
    model_args = shell_safe_model_args(run["model"].get("megatron_model_type", "qwen3.5-9B"))
    args = serve_args(run, port=port)
    env_vars = {
        "PYTHONUNBUFFERED": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "NCCL_NVLS_ENABLE": "1",
        "no_proxy": f"127.0.0.1,{ip}", "MASTER_ADDR": ip, "PYTHONFAULTHANDLER": "1",
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        **{k: os.environ[k] for k in ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "NCCL_DEBUG",
                                      "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TMPDIR",
                                      "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
                                      "FLASHINFER_WORKSPACE_DIR", "XDG_CACHE_HOME", "WANDB_MODE")
           if k in os.environ},
        **{k: os.environ[k] for k in (run.gateway.get("env") or {}) if k in os.environ},
    }
    cmd = (f"ray job submit --address=http://127.0.0.1:{DASH_PORT} "
           f"--runtime-env-json={shlex.quote(json.dumps({'env_vars': env_vars}))} "
           f"-- python3 /root/miles/serve_tinker.py {model_args} {shlex.join(args)}")
    print("EXEC: " + cmd.split(" -- ", 1)[1][:4000], flush=True)
    return subprocess.run(cmd, shell=True, cwd="/root/miles").returncode


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python3 -m src.infra.trainer_job.container")
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("inner-head")
    h.add_argument("--run-dir", required=True)
    h.add_argument("--ip", required=True)
    h.add_argument("--port", type=int, required=True)
    h.add_argument("--local-ckpt", required=True)
    a = ap.parse_args(argv)
    return inner_head(a.run_dir, a.ip, a.port, a.local_ckpt)


if __name__ == "__main__":
    sys.exit(main())
