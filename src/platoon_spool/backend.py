"""The miles-tinker BACKEND job of TRAINER_BACKEND=platoon (scripts/port/backend.pbs; docs/port/platoon-c3.md).

MSL drives harnessforge's backend job (`python -m harnessforge.train gateway-job`, MHO's name for it: "gateway")
directly, without harnessforge's `train launch`, whose lend and engine checks cannot talk to MSL's keyed engines.
MSL's own `pool.sh lend` has already lent the nodes and written <trainer run>/rollout.json; this module turns it into a
harnessforge run dir <trainer run>/backend:

    python -m src.platoon_spool.backend config --rollout-json R --trainer-dir T [--run-id ID]   # writes T/backend/run.json
    python -m src.platoon_spool.backend exporter-argv --run-dir T/backend --out T/hf            # JSON argv (container)

The backend (serve_tinker in the miles SIF, 1 rt_HF node, TP4 x DP2 for the 9B) attaches the lent engines
(--rollout-external), sends the pool's single key on every engine call (--engine-api-key-file), keeps engine labels
rising across restarts (--weight-version-offset auto), adds the KL penalty to the starting weights (--tinker-kl-coef,
low_var_kl) and pushes disk-delta weights into the engines' host-local dir from rollout.json.

Host python, stdlib only (and harnessforge on PYTHONPATH for exporter-argv). Never reads or prints a key: only the key
FILE's path goes on the backend's command line.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HOME = Path.home()
DEFAULTS = {
    "harnessforge_src": str(HOME / "hf-dev/train/harnessforge-main/src"),
    "abci_base": str(HOME / "hf-dev/train/harnessforge-main/configs/train/abci-base.json"),
    "miles_src": str(HOME / "hf-dev/train/miles-tinker-msl"),
    "sif": str(HOME / "mho-model-harness-optimization/miles_latest.sif"),
    "model_name": "Qwen/Qwen3.5-9B",
    "ref_load": "/groups/gai51740/aci18914wh/msl/base/qwen3.5-9B_torch_dist",
    "megatron_model_type": "qwen3.5-9B",
}


def env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return default if v in (None, "") else v


def backend_run(rollout: dict, trainer_dir: Path, run_id: str) -> dict:
    """The harnessforge TrainRun (resolved: no `extends`) of the backend job."""
    if rollout.get("status") != "lent":
        raise SystemExit(f"rollout.json status {rollout.get('status')!r}: lend the pool nodes first (pool.sh lend)")
    if not rollout.get("engines") or not rollout.get("api_key_file") or not rollout.get("engine_local_dir"):
        raise SystemExit("rollout.json lacks engines / api_key_file / engine_local_dir")
    base = json.loads(Path(env("BACKEND_ABCI_BASE", DEFAULTS["abci_base"])).read_text())
    hf = rollout.get("hf_checkpoint") or rollout.get("policy_path")
    if not hf:
        raise SystemExit("rollout.json lacks hf_checkpoint")
    tp = int(env("BACKEND_TP", "4"))
    max_tok = int(env("BACKEND_MAX_TOKENS", "131072"))
    kl = env("KL_COEF", "0.01")
    extra = ["--engine-api-key-file", rollout["api_key_file"],
             "--weight-version-offset", env("BACKEND_WEIGHT_VERSION_OFFSET", "auto")]
    if float(kl) != 0.0:
        extra += ["--tinker-kl-coef", kl, "--tinker-kl-type", env("KL_TYPE", "low_var_kl")]
    msl_repo = str(Path(__file__).resolve().parents[2])
    return {
        "_comment": "MSL TRAINER_BACKEND=platoon backend (src/platoon_spool/backend.py); written from rollout.json",
        "run_id": run_id,
        "runs_root": str(trainer_dir),
        "python": sys.executable,
        "harnessforge_src": env("HF_SRC", DEFAULTS["harnessforge_src"]),
        "launcher": base.get("launcher", {}),
        "model": {"name": env("BACKEND_MODEL_NAME", DEFAULTS["model_name"]), "hf_checkpoint": hf,
                  "ref_load": env("REF_LOAD", DEFAULTS["ref_load"]),
                  "megatron_model_type": env("MEGATRON_MODEL_TYPE", DEFAULTS["megatron_model_type"])},
        "gateway": {
            "sif": env("BACKEND_SIF", DEFAULTS["sif"]),
            "miles_src": env("MILES_TINKER_SRC", DEFAULTS["miles_src"]),
            "extra_site": base["gateway"]["extra_site"],
            "trainer_gpus": 8, "rollout_nodes": 0, "tp": tp, "weight_sync": "disk-delta",
            "walltime": env("WALLTIME", "06:00:00"),
            "max_tokens_per_gpu": max_tok, "max_tokens_per_datum": max_tok,
            "log_probs_chunk_size": int(env("LOG_PROBS_CHUNK_SIZE", "1024")),
            "max_concurrent_samples": 512,
            "sglang": {"context-length": int(env("BACKEND_SGLANG_CONTEXT", "262144"))},
            "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            "binds": ["/groups", msl_repo],
            "extra_args": extra,
        },
        "rollout": {"mode": "external", "engine_local_dir": rollout["engine_local_dir"],
                    "lend_nodes": rollout.get("nodes", []), "msl_rollout_json": str(trainer_dir / "rollout.json")},
        "train": {"context_window_length": max_tok, "optimizer": {"learning_rate": float(env("LR", "2e-6"))}},
        "export": {"every": int(env("EXPORT_EVERY", "1")), "version_offset": 2},
        "data": {"dataset": "msl-spool"},
        "harness": {"id": "msl-spool"},
        "driver": {"where": "none"},
        "stats": {"wandb": {"mode": "disabled"}},
    }


def cmd_config(a) -> int:
    trainer_dir = Path(a.trainer_dir)
    rollout = json.loads(Path(a.rollout_json).read_text())
    run = backend_run(rollout, trainer_dir, a.run_id)
    d = trainer_dir / a.run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    # harnessforge's own view of the attachment: the engines and their host-local dir. NOT "lent": the gateway job's
    # teardown (harnessforge unlend_for_run) then leaves the nodes to MSL's keyed unlend (pool.sh unlend).
    (d / "rollout.json").write_text(json.dumps({
        "status": "attached-by-msl", "engines": rollout["engines"], "engine_local_dir": rollout["engine_local_dir"],
        "nodes": rollout.get("nodes", []), "pool_id": rollout.get("pool_id"), "policy": rollout.get("policy")},
        indent=1) + "\n")
    print(d)
    return 0


def cmd_exporter_argv(a) -> int:
    """singularity argv of the MSL-named exporter (src/platoon_spool/export.py) in the backend's SIF."""
    from harnessforge.train.config import TrainRun
    from harnessforge.train.gateway import container_argv, node_local_dir
    run = TrainRun.load(Path(a.run_dir) / "run.json")
    repo = str(Path(__file__).resolve().parents[2])
    hf_src = run.get("harnessforge_src")
    g = run.gateway
    pp = ":".join([repo, "/root/miles", g["extra_site"], hf_src])
    argv = container_argv(run, node_local=node_local_dir(), extra_env={"PYTHONPATH": pp})
    argv += ["python3", "-m", "src.platoon_spool.export", "--run-dir", str(run.dir), "--out", a.out, "--follow"]
    print(json.dumps(argv))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.platoon_spool.backend")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("--rollout-json", required=True)
    c.add_argument("--trainer-dir", required=True)
    c.add_argument("--run-id", default="backend")
    e = sub.add_parser("exporter-argv")
    e.add_argument("--run-dir", required=True)
    e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return cmd_config(a) if a.cmd == "config" else cmd_exporter_argv(a)


if __name__ == "__main__":
    sys.exit(main())
