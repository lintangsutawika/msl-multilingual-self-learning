"""DEPRECATED (the EXPERIENCE=0 platoon path; the default frontend is src/experience/frontend.py; docs/port/README.md
"Defaults and opt-outs"). The platoon FRONTEND of TRAINER_BACKEND=platoon: platoon's rl trainer on MSL's spool (SpoolWorkflow), against the
miles-tinker backend (src/platoon_spool/backend.py). Run by scripts/port/backend.pbs on the backend's node, with the
platoon venv's python (docs/port/platoon-loss-weights.patch and platoon-server-metrics.patch applied):

    python -m src.platoon_spool.frontend --run-dir <trainer run>/backend [--dry-run]

Settings from the trainer's environment (the names the MILES trainer reads): NUM_ROLLOUT (steps), GLOBAL_BATCH_SIZE
(segments per step, also SPOOL_NORM_BATCH), LR, SPOOL_MAX_STALENESS, WANDB_EXP_NAME / WANDB_MODE, plus every SPOOL_* of
the lab credit layer. platoon's optimizer = MILES' (Adam 0.9/0.98, eps 1e-8, weight decay 0.1, clip 1.0) and its loss
= MILES' PPO clip 0.2/0.28 (Tinker ppo thresholds 0.8/1.28); the KL penalty is the backend's.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return default if v in (None, "") else v


def platoon_config(run_dir: Path, url: str) -> dict:
    run = json.loads((run_dir / "run.json").read_text())
    batch = int(env("GLOBAL_BATCH_SIZE", "128"))
    steps = int(env("NUM_ROLLOUT", "100"))
    name = env("WANDB_EXP_NAME", run_dir.parent.name)
    max_tok = int(run["gateway"]["max_tokens_per_datum"])
    # LoRA backend (the 35B): the client asks for the backend's adapter rank (the gateway's per-slot maximum; alpha is
    # the gateway's --lora-alpha). Full fine-tuning ignores the request.
    lora = run["gateway"].get("train_mode") == "lora"
    rank = int(run["gateway"]["lora"]["rank"]) if lora else 32
    return {
        "log_path": str(run_dir / "platoon"),
        "tinker_base_url": url,
        "train": {
            "model_name": run["model"]["name"],
            "renderer_name": "chat_template",
            "renderer_kwargs": {"tool_call_parser": "qwen3_coder"},
            "lora_rank": rank,                     # full mode: ignored by the backend
            "batch_size": batch,
            "max_training_steps": steps,
            "num_minibatches": 1,
            "num_microbatches": 1,                 # the one microbatch is the step's batch (PLATOON_EXPERIMENT_NORM)
            "context_window_length": max_tok,
            "max_staleness": int(env("SPOOL_MAX_STALENESS", "6")),
            "stale_filter": "datum",
            "group_admission": "all",
            "max_concurrent_rollouts": batch,
            "sample_timeout_seconds": int(env("SPOOL_SAMPLE_TIMEOUT", "86400")),
            "forward_backward_timeout_seconds": 5400,
            "optim_step_timeout_seconds": 1800,
            "loss_fn": "ppo",
            "loss_fn_config": {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28},
            "optimizer": {"learning_rate": float(env("LR", "2e-6")), "beta1": 0.9, "beta2": 0.98, "eps": 1e-8,
                          "weight_decay": 0.1, "grad_clip_norm": 1.0},
            # MILES trains zero-advantage segments too (their KL term, and they count in G)
            "workflow_config": {"group_size": 1, "filter_zero_advantage_datums": False},
        },
        "checkpoint": {"every": int(env("SAVE_INTERVAL_PLATOON", "1000000")),
                       "recovery_every": int(env("RECOVERY_INTERVAL", "1000000"))},
        "watchdog": {"timeout_seconds": int(env("PLATOON_WATCHDOG_SECONDS", "86400"))},
        "stats": {"experiment_name": name, "trial_name": "train",
                  "wandb": {"mode": env("WANDB_MODE", "offline"), "name": name,
                            "project": env("WANDB_PROJECT", "msl-lifelong")}},
        "environments": [{
            "name": "spool",
            "workflow": "src.platoon_spool.workflow:SpoolWorkflow",
            "workflow_kwargs": {"poll_secs": float(env("SPOOL_POLL_SECS", "30"))},
            "dataset_loader": "src.platoon_spool.stubs:rows",
            "dataset_kwargs": {"n": 1_000_000},
            "task_loader": "src.platoon_spool.stubs:task",
            "rollout": "src.platoon_spool.stubs:rollout",
        }],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    g = json.loads((run_dir / "gateway.json").read_text())
    if g.get("status") != "ready":
        raise SystemExit(f"backend not ready: {g.get('status')}")
    for k, want in (("SPOOL_LOSS_NORM", None), ("SPOOL_VERSION_SHIFT", None)):
        if os.environ.get(k) in (None, ""):
            raise SystemExit(f"{k} must be set for the platoon frontend")
    if os.environ["SPOOL_LOSS_NORM"] == "experiment":
        os.environ["PLATOON_EXPERIMENT_NORM"] = "1"   # platoon weights the trained batch per experiment
    cfg = platoon_config(run_dir, g["url"])
    path = run_dir / "platoon-train.json"
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"[frontend] {path}: {cfg['train']['max_training_steps']} steps x {cfg['train']['batch_size']} segments, "
          f"loss norm {os.environ['SPOOL_LOSS_NORM']}, version shift {os.environ['SPOOL_VERSION_SHIFT']}", flush=True)
    if a.dry_run:
        return 0
    ip = g.get("ip", "")
    e = {**os.environ, "TINKER_BASE_URL": g["url"], "TINKER_API_KEY": "tml-local",
         "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1",
         "PYTHONPATH": os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep),
         "no_proxy": ",".join(x for x in (ip, "127.0.0.1", "localhost", os.environ.get("no_proxy", "")) if x)}
    platoon = str(Path(sys.executable).with_name("platoon"))
    cmd = [sys.executable, "-c", "import sys; from platoon.cli import main; sys.argv=['platoon']+sys.argv[1:]; "
           "sys.exit(main())", "train", str(path)] if not os.access(platoon, os.X_OK) else [sys.executable, platoon,
                                                                                          "train", str(path)]
    return subprocess.call(cmd, env=e, cwd=str(REPO))


if __name__ == "__main__":
    sys.exit(main())
