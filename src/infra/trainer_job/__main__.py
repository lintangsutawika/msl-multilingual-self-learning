"""python -m src.infra.trainer_job {run, exporter-argv}"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .container import container_argv, train_mode
from .job import node_local_dir, run_job
from .run import TrainerRun

REPO = Path(__file__).resolve().parents[3]


def exporter_argv(run_dir: str, out: str) -> list[str]:
    """The HF exporter (src/platoon_spool/export.py) argv: in the trainer SIF for a full-FT run (numpy, zstandard),
    host python for LoRA (hard links only)."""
    run = TrainerRun.load(Path(run_dir) / "run.json")
    tail = ["-m", "src.platoon_spool.export", "--run-dir", str(run_dir), "--out", out, "--follow"]
    if train_mode(run) == "lora":
        return ["env", f"PYTHONPATH={REPO}", sys.executable, *tail]
    pp = ":".join([str(REPO), "/root/miles", *([run.gateway["extra_site"]] if run.gateway.get("extra_site") else [])])
    return container_argv(run, node_local=node_local_dir(), extra_env={"PYTHONPATH": pp}) + ["python3", *tail]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.infra.trainer_job")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run-dir", required=True)
    e = sub.add_parser("exporter-argv")
    e.add_argument("--run-dir", required=True)
    e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run_job(a.run_dir)
    print(json.dumps(exporter_argv(a.run_dir, a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
