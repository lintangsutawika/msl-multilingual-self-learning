"""The platoon frontend on the experience path (docs/agents/EXPERIENCE_AND_CREDIT.md §3.8): platoon's rl trainer with
ExperienceWorkflow + an MSL credit estimator, against the Trainer (miles-tinker) as src/platoon_spool/frontend.py runs
it. backend.pbs runs it as FRONTEND_CMD:

    python -m src.experience.frontend --run-dir <trainer run>/backend [--dry-run]

Settings (environment): EXPERIENCE_URL, EXPERIENCE_RUN, EXPERIENCE_TOKEN_FILE (the service), EXPERIENCE_CREDIT
(lab, the default: src.lab_credit.estimator:LabCreditEstimator over the service's ServicePeerSource, options from the
run's SPOOL_* settings; engine: src.credit.engine_lab:EngineLabCredit, today's engine over the trial dirs; or any
module:Class with EXPERIENCE_CREDIT_OPTIONS JSON),
EXPERIENCE_PREFETCH, EXPERIENCE_KINDS; and what src/platoon_spool/frontend.py reads (NUM_ROLLOUT, GLOBAL_BATCH_SIZE =
EXPERIENCES per step here, LR, SPOOL_MAX_STALENESS, SPOOL_VERSION_SHIFT, SPOOL_LOSS_NORM, SPOOL_MAX_TOKENS,
WANDB_*). Consumption is marked at full checkpoints: the launch and final saves always, plus every
EXPERIENCE_CKPT_EVERY steps when set (default: spool frontend's cadence, i.e. none between); leases are renewed
meanwhile.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.platoon_spool.frontend import env, platoon_config as spool_config  # noqa: E402

CREDITS = {"engine": "src.credit.engine_lab:EngineLabCredit", "lab": "src.lab_credit.estimator:LabCreditEstimator",
           "fixed": "src.credit.fixed:FixedCredit"}


def lab_options(max_staleness: int) -> dict:
    """credit: lab's credit_options: today's SPOOL_* settings (options_from_env over the run's lab env) + the service
    source (ServicePeerSource: url, run, token file; the lab env for score keys and directions)."""
    from dataclasses import asdict

    from src.lab_credit.estimator import options_from_env

    lab_env = json.loads(Path(os.environ["EXPERIENCE_LAB_ENV"]).read_text())
    o = options_from_env(lab_env, max_staleness=max_staleness, source="src.lab_credit.peers:service_source",
                         source_options={"url": os.environ["EXPERIENCE_URL"], "run": os.environ["EXPERIENCE_RUN"],
                                         "token_file": os.environ["EXPERIENCE_TOKEN_FILE"],
                                         "consumer": env("EXPERIENCE_CONSUMER", "platoon"), "env": lab_env})
    return asdict(o)


def platoon_config(run_dir: Path, url: str) -> dict:
    cfg = spool_config(run_dir, url)
    if env("EXPERIENCE_CKPT_EVERY", ""):  # full checkpoints are the consumption points (a 9B save is ~120 GB)
        every = int(env("EXPERIENCE_CKPT_EVERY", "0"))
        cfg["checkpoint"] = {"every": every, "recovery_every": every}
    credit = env("EXPERIENCE_CREDIT", "lab")
    if credit == "engine":
        options = {"lab_env": os.environ["EXPERIENCE_LAB_ENV"], "state_dir": str(run_dir / "engine-lab")}
    elif credit == "lab":
        options = lab_options(cfg["train"]["max_staleness"])
    else:
        options = json.loads(env("EXPERIENCE_CREDIT_OPTIONS", "{}"))
    kinds = [k for k in env("EXPERIENCE_KINDS", "").split(",") if k] or None
    cfg["train"]["workflow_config"]["rollout_isolation"] = "inprocess"   # no rollout workers: draws are claims
    cfg["environments"] = [{
        "name": "experience",
        "workflow": "src.experience.workflow:ExperienceWorkflow",
        "workflow_kwargs": {
            "experience_url": os.environ["EXPERIENCE_URL"], "experience_run": os.environ["EXPERIENCE_RUN"],
            "token_file": os.environ["EXPERIENCE_TOKEN_FILE"], "consumer": env("EXPERIENCE_CONSUMER", "platoon"),
            "version_shift": int(env("SPOOL_VERSION_SHIFT", "-1")),
            "max_staleness": cfg["train"]["max_staleness"], "critic_only_steps": int(env("SPOOL_CRITIC_ONLY_STEPS", "0")),
            "max_tokens": int(env("SPOOL_MAX_TOKENS", "131072")), "loss_norm": env("SPOOL_LOSS_NORM", "experiment"),
            "prefetch": int(env("EXPERIENCE_PREFETCH", "4")), "kinds": kinds,
            "prefer_kinds": [k for k in env("EXPERIENCE_PREFER_KINDS", "").split(",") if k] or None},
        "credit": CREDITS.get(credit, credit),
        "credit_options": options,
        "dataset_loader": "src.platoon_spool.stubs:rows",
        "dataset_kwargs": {"n": 1_000_000},
        "task_loader": "src.platoon_spool.stubs:task",
        "rollout": "src.platoon_spool.stubs:rollout",
    }]
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    g = json.loads((run_dir / "gateway.json").read_text())
    if g.get("status") != "ready":
        raise SystemExit(f"backend not ready: {g.get('status')}")
    for k in ("SPOOL_LOSS_NORM", "SPOOL_VERSION_SHIFT", "EXPERIENCE_URL", "EXPERIENCE_RUN", "EXPERIENCE_TOKEN_FILE"):
        if os.environ.get(k) in (None, ""):
            raise SystemExit(f"{k} must be set for the experience frontend")
    if os.environ["SPOOL_LOSS_NORM"] == "experiment":
        os.environ["PLATOON_EXPERIMENT_NORM"] = "1"
    cfg = platoon_config(run_dir, g["url"])
    path = run_dir / "platoon-train.json"
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"[experience frontend] {path}: {cfg['train']['max_training_steps']} steps x {cfg['train']['batch_size']} "
          f"experiences, credit {cfg['environments'][0]['credit']}, service {os.environ['EXPERIENCE_URL']} run "
          f"{os.environ['EXPERIENCE_RUN']}", flush=True)
    if a.dry_run:
        return 0
    ip = g.get("ip", "")
    deps = os.path.expanduser(f"~/msl-experience-deps/py{sys.version_info.major}.{sys.version_info.minor}")
    e = {**os.environ, "TINKER_BASE_URL": g["url"], "TINKER_API_KEY": "tml-local",
         "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1",
         "PYTHONPATH": os.pathsep.join(x for x in (str(REPO), deps, os.environ.get("PYTHONPATH", "")) if x),
         "no_proxy": ",".join(x for x in (ip, "127.0.0.1", "localhost", os.environ.get("no_proxy", "")) if x)}
    import subprocess

    platoon = str(Path(sys.executable).with_name("platoon"))
    cmd = ([sys.executable, platoon, "train", str(path)] if os.access(platoon, os.X_OK) else
           [sys.executable, "-c", "import sys; from platoon.cli import main; sys.argv=['platoon']+sys.argv[1:]; "
            "sys.exit(main())", "train", str(path)])
    rc = subprocess.call(cmd, env=e, cwd=str(REPO))
    # the final checkpoint is written as platoon ends, after the workflow's watcher last looked: sweep it now
    try:
        from src.experience.client import ExperienceClient
        from src.experience.workflow import sweep_consumed

        kw = cfg["environments"][0]["workflow_kwargs"]
        n = sweep_consumed(ExperienceClient.from_options(kw["experience_url"], kw["experience_run"], kw["token_file"]),
                           cfg["log_path"], kw["consumer"], kw["experience_run"])
        print(f"[experience frontend] final sweep: {n} experiences consumed by the run's checkpoints", flush=True)
    except Exception as exc:  # noqa: BLE001 - the leases stay; a restarted frontend sweeps again
        print(f"[experience frontend] final sweep failed: {type(exc).__name__}: {exc}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
