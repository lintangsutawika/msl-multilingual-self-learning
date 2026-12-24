"""The trainer-engine run dir and its resolved run.json (from harnessforge.train.config.{RunPaths,TrainRun}, trimmed:
MSL writes the run.json itself, fully resolved, so there is no `extends`, no `algo` and no driver).

    <trainer run>/backend/            TrainerRun.dir (runs_root/run_id)
      run.json                        the resolved config every process reads
      rollout.json                    the engines miles attaches (status attached-by-msl)
      gateway.json                    {status starting|ready|stopped, url, ip, port, job_id, hosts}
      STOP                            present => the job tears down
      logs/                           gateway.log, gateway.head.log, ray-head-<job>/
      .secrets/ray_token              0600
      tinker/                         tinker:// checkpoints
      weights/delta/weight_vNNNNNN/   the disk-delta stream (+ weights/delta.version.json)
      export/                         the exporter's work dir + FINAL
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunPaths:
    dir: Path

    @property
    def config(self) -> Path:
        return self.dir / "run.json"

    @property
    def rollout(self) -> Path:
        return self.dir / "rollout.json"

    @property
    def gateway_file(self) -> Path:
        return self.dir / "gateway.json"

    @property
    def stop_file(self) -> Path:
        return self.dir / "STOP"

    @property
    def logs(self) -> Path:
        return self.dir / "logs"

    @property
    def secrets(self) -> Path:
        return self.dir / ".secrets"

    @property
    def tinker_root(self) -> Path:
        return self.dir / "tinker"

    @property
    def delta_dir(self) -> Path:
        return self.dir / "weights" / "delta"

    @property
    def export_work(self) -> Path:
        return self.dir / "export" / "work"


@dataclass
class TrainerRun:
    raw: dict[str, Any]

    REQUIRED = ("run_id", "runs_root", "model", "gateway", "train")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainerRun":
        missing = [k for k in cls.REQUIRED if k not in d]
        if missing:
            raise ValueError(f"trainer run config needs {missing}")
        if d.get("extends") or d.get("algo"):
            raise ValueError("trainer run config must be resolved (no extends / algo)")
        return cls(d)

    @classmethod
    def load(cls, path: str | Path) -> "TrainerRun":
        return cls.from_dict(json.loads(Path(path).expanduser().read_text()))

    def __getitem__(self, k: str) -> Any:
        return self.raw[k]

    def get(self, k: str, default: Any = None) -> Any:
        return self.raw.get(k, default)

    @property
    def run_id(self) -> str:
        return self.raw["run_id"]

    @property
    def dir(self) -> Path:
        return Path(self.raw["runs_root"]) / self.run_id

    @property
    def paths(self) -> RunPaths:
        return RunPaths(self.dir)

    @property
    def gateway(self) -> dict[str, Any]:
        return self.raw["gateway"]

    @property
    def rollout_cfg(self) -> dict[str, Any]:
        return self.raw.get("rollout") or {}

    def engine_addrs(self) -> list[str]:
        """host:port of the engines miles attaches (<run dir>/rollout.json, written by MSL)."""
        f = self.paths.rollout
        addrs = (json.loads(f.read_text()) if f.exists() else {}).get("engines") or []
        if not addrs:
            raise ValueError(f"{f} lists no engines")
        return list(addrs)

    def engine_local_dir(self) -> str:
        d = self.rollout_cfg.get("engine_local_dir")
        if not d:
            raise ValueError("run.json rollout.engine_local_dir is required")
        return str(d).format(user=os.environ.get("USER", "u"), run_id=self.run_id)
