"""The platoon frontend on the experience path (docs/agents/EXPERIENCE_AND_CREDIT.md §3.8, §3.10): platoon's rl trainer
with ExperienceWorkflow + an MSL credit estimator, against the Trainer (miles-tinker). backend.pbs runs it as
FRONTEND_CMD:

    python -m src.experience.frontend --run-dir <trainer run>/backend --config <trainer run>/run-config.yaml [--dry-run]

Every setting comes from the run config (src/experience/runconfig.py: credit, trainer, experience); a SPOOL_LAB_*
variable beside it is refused. Consumption is marked at full checkpoints (launch, final, and every
trainer.checkpoint_every steps when set), with a final sweep after platoon exits.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.experience import runconfig as RC  # noqa: E402
from src.platoon_spool.frontend import platoon_config as spool_config  # noqa: E402


def platoon_config(run_dir: Path, url: str, rc: dict) -> dict:
    cfg = spool_config(run_dir, url)    # the Trainer-facing settings (model, renderer, loss, optimizer shape)
    t, x = rc["trainer"], rc["experience"]
    tr = cfg["train"]
    # batch_size counts groups: a task group (its members, claimed at once), or an ungrouped experience;
    # workflow_config.group_size stays 1: one draw claims one group, whose members the service gives
    tr.update(batch_size=t["batch_groups"], max_training_steps=t["steps"], max_staleness=t["max_staleness"],
              max_concurrent_rollouts=t["batch_groups"], sample_timeout_seconds=t["sample_timeout_s"])
    tr["workflow_config"]["group_size"] = 1
    tr["optimizer"]["learning_rate"] = t["lr"]
    tr["workflow_config"]["rollout_isolation"] = "inprocess"   # no rollout workers: draws are claims
    if t["checkpoint_every"]:  # full checkpoints are the consumption points (a 9B save is ~120 GB)
        cfg["checkpoint"] = {"every": int(t["checkpoint_every"]), "recovery_every": int(t["checkpoint_every"])}
    name = t["wandb_name"] or rc["name"] or run_dir.parent.name
    cfg["stats"].update(experiment_name=name)
    cfg["stats"]["wandb"].update(name=name, project=t["wandb_project"], mode=t["wandb_mode"])
    est = rc["credit"]["estimator"]
    if est == "lab":
        options = RC.lab_options(rc)
    elif est == "engine":
        options = {"state_dir": str(run_dir / "engine-lab"), **rc["credit"]["options"]}
    else:
        options = dict(rc["credit"]["options"])
    cfg["environments"] = [{
        "name": "experience",
        "workflow": "src.experience.workflow:ExperienceWorkflow",
        "workflow_kwargs": {
            "experience_url": x["url"], "experience_run": x["run"], "token_file": x["token_file"],
            "consumer": x["consumer"], "version_shift": t["version_shift"], "max_staleness": t["max_staleness"],
            "critic_only_steps": t["critic_only_steps"], "max_tokens": t["max_tokens"], "loss_norm": t["loss_norm"],
            "prefetch": x["prefetch"], "kinds": x["kinds"] or None, "prefer_kinds": x["prefer_kinds"] or None,
            "lease_s": x["lease_s"]},
        "credit": RC.estimator_ref(rc),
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
    ap.add_argument("--config", required=True, help="the resolved run config (launcher: <trainer run>/run-config.yaml)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    try:
        RC.check_env()
        rc = RC.load(a.config)
    except RC.RunConfigError as e:
        raise SystemExit(f"run config {a.config}: {e}")
    for k in ("url", "run", "token_file"):
        if not rc["experience"][k]:
            raise SystemExit(f"run config {a.config}: experience.{k} unset (the launcher resolves it)")
    g = json.loads((run_dir / "gateway.json").read_text())
    if g.get("status") != "ready" and not a.dry_run:
        raise SystemExit(f"backend not ready: {g.get('status')}")
    if rc["trainer"]["loss_norm"] == "experiment":
        os.environ["PLATOON_EXPERIMENT_NORM"] = "1"   # the platoon patch's switch, set from the config
        # the per-token weights only feed the trainer engine's KL term: mainline refuses loss_fn_inputs a loss does not
        # read, so without a KL (the 35B LoRA recipe) they are not sent (platoon-0.7-msl.patch)
        os.environ.setdefault("PLATOON_EXPERIMENT_NORM_WEIGHTS", "1" if float(rc["trainer"]["kl_coef"] or 0) > 0 else "0")
    cfg = platoon_config(run_dir, g["url"], rc)
    path = run_dir / "platoon-train.json"
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"[experience frontend] {path}: {cfg['train']['max_training_steps']} steps x {cfg['train']['batch_size']} "
          f"groups (G={rc['dispatch']['group_size']}), credit {cfg['environments'][0]['credit']}, service {rc['experience']['url']} run "
          f"{rc['experience']['run']} (config {a.config})", flush=True)
    if a.dry_run:
        return 0
    staged = os.environ.get("ALGORITHM_GATE") == "1"
    if staged:  # the production sequence's gates (src/experience/gate.py): connected -> GO -> registered -> min_ready
        from src.experience import gate
        from src.experience.client import ExperienceClient

        x = rc["experience"]
        try:
            gate.run_gates(ExperienceClient.from_options(x["url"], x["run"], x["token_file"]), rc, run_dir,
                           log=lambda m: print(m, flush=True))
        except gate.GateError as e:
            gate.write_status(run_dir, "failed", error=str(e))
            raise SystemExit(f"[trainer algorithm] {e}")
    ip = g.get("ip", "")
    deps = os.path.expanduser(f"~/msl-experience-deps/py{sys.version_info.major}.{sys.version_info.minor}")
    if (json.loads((run_dir / "run.json").read_text()).get("gateway") or {}).get("train_mode") == "lora":
        # tinker 0.40's LoRA client asks for train_unembed=True by default; the engine trains attn + mlp only (the old 35B
        # recipe), and mainline refuses a mismatched layout (platoon-0.7-msl.patch passes this through)
        os.environ.setdefault("PLATOON_LORA_TRAIN_UNEMBED", "0")
    e = {**os.environ, "TINKER_BASE_URL": g["url"], "TINKER_API_KEY": "tml-local",
         "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1",
         "PYTHONPATH": os.pathsep.join(x for x in (str(REPO), deps, os.environ.get("PYTHONPATH", "")) if x),
         "no_proxy": ",".join(x for x in (ip, "127.0.0.1", "localhost", os.environ.get("no_proxy", "")) if x)}
    platoon = str(Path(sys.executable).with_name("platoon"))
    cmd = ([sys.executable, platoon, "train", str(path)] if os.access(platoon, os.X_OK) else
           [sys.executable, "-c", "import sys; from platoon.cli import main; sys.argv=['platoon']+sys.argv[1:]; "
            "sys.exit(main())", "train", str(path)])
    rc_code = subprocess.call(cmd, env=e, cwd=str(REPO))
    if staged:
        from src.experience import gate
        gate.write_status(run_dir, "ended", rc=rc_code)
    # the final checkpoint is written as platoon ends, after the workflow's watcher last looked: sweep it now
    try:
        from src.experience.client import ExperienceClient
        from src.experience.workflow import sweep_consumed

        x = rc["experience"]
        n = sweep_consumed(ExperienceClient.from_options(x["url"], x["run"], x["token_file"]), cfg["log_path"],
                           x["consumer"], x["run"])
        print(f"[experience frontend] final sweep: {n} experiences consumed by the run's checkpoints", flush=True)
    except Exception as exc:  # noqa: BLE001 - the leases stay; a restarted frontend sweeps again
        print(f"[experience frontend] final sweep failed: {type(exc).__name__}: {exc}", flush=True)
    return rc_code


if __name__ == "__main__":
    sys.exit(main())
