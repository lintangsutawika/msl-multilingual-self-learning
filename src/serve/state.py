"""The shared launch state: endpoints, job ids and key-FILE paths of one run (never a secret), written by each stage
for the later ones and read by status / down. <runs>/rollout-<NAME>/serve-state.json (0600); the legacy
port-launch.env (KEY=VALUE, sourced by older scripts) is written beside it and read when the JSON is missing."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

LEGACY = {"CLIENT_JOB": "client_job", "TRAINER_JOB": "trainer_job", "TRAINER_BACKEND": "trainer_kind",
          "BACKEND_RUN_ID": "backend_run_id", "POOL_SPEC": "pool_spec", "HPCSB_FLEET_SPEC": "fleet_spec",
          "HPCSB_FLEET_SPEC_GPU": "fleet_spec_gpu", "STARTED": "started", "EXPERIENCE": "experience",
          "EXPERIENCE_JOB": "experience_job", "EXP_STORE": "exp_store", "DISPATCH_AGENT_KIND": "agent_kind",
          "CAPTURE": "capture", "RUN_CONFIG": "run_config", "RESOLVED_CONFIG": "resolved_config"}
SECRET_HINTS = ("secret", "password", "api_key", "token=")


@dataclass
class State:
    name: str = ""
    trainer_kind: str = "miles"          # a state without one predates the new defaults: miles
    agent_kind: str = "installed"
    experience: bool = False
    capture: int = 1
    run_config: str = ""
    resolved_config: str = ""
    pool_spec: str = ""
    fleet_spec: str = ""
    fleet_spec_gpu: str = ""
    backend_run_id: str = ""
    exp_store: str = ""
    exp_url: str = ""
    exp_token_file: str = ""            # a path; the token itself never enters the state
    exp_lab_env: str = ""
    experience_job: str = ""
    trainer_job: str = ""
    clients: dict = field(default_factory=dict)       # user -> job id ("main" = rollout-<NAME>)
    client_runs: dict = field(default_factory=dict)   # user -> rollout run name (= its experience run)
    stages: dict = field(default_factory=dict)        # stage -> time it passed its readiness gate
    started: str = ""

    @property
    def client_job(self) -> str:
        return self.clients.get("main", "")

    def to_json(self) -> str:
        d = asdict(self)
        blob = json.dumps(d, indent=1, sort_keys=True)
        low = blob.lower()
        assert not any(h in low for h in SECRET_HINTS), "the launch state must not hold a secret"
        return blob

    @classmethod
    def from_dict(cls, d: dict) -> "State":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    @classmethod
    def from_legacy(cls, text: str) -> "State":
        kv = {}
        for line in text.splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()
        s = cls()
        for k, attr in LEGACY.items():
            if k in kv and kv[k] != "":
                v = kv[k]
                if attr == "experience":
                    v = v == "1"
                elif attr == "capture":
                    v = int(v)
                elif attr == "client_job":
                    s.clients["main"] = v
                    continue
                setattr(s, attr, v)
        return s

    def legacy_env(self) -> str:
        vals = {"CLIENT_JOB": self.client_job, "TRAINER_JOB": self.trainer_job, "TRAINER_BACKEND": self.trainer_kind,
                "BACKEND_RUN_ID": self.backend_run_id, "POOL_SPEC": self.pool_spec, "HPCSB_FLEET_SPEC": self.fleet_spec,
                "HPCSB_FLEET_SPEC_GPU": self.fleet_spec_gpu, "STARTED": self.started,
                "EXPERIENCE": "1" if self.experience else "0", "EXPERIENCE_JOB": self.experience_job,
                "EXP_STORE": self.exp_store, "DISPATCH_AGENT_KIND": self.agent_kind, "CAPTURE": str(self.capture),
                "RUN_CONFIG": self.run_config, "RESOLVED_CONFIG": self.resolved_config}
        return "".join(f"{k}={v}\n" for k, v in vals.items())


class StateFile:
    def __init__(self, rollout_dir: Path):
        self.dir = Path(rollout_dir)
        self.path = self.dir / "serve-state.json"
        self.legacy = self.dir / "port-launch.env"

    def exists(self) -> bool:
        return self.path.exists() or self.legacy.exists()

    def load(self) -> State:
        if self.path.exists():
            return State.from_dict(json.loads(self.path.read_text()))
        if self.legacy.exists():
            return State.from_legacy(self.legacy.read_text())
        return State()

    def save(self, st: State) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        old = os.umask(0o077)
        try:
            for path, text in ((self.path, st.to_json()), (self.legacy, st.legacy_env())):
                tmp = path.with_suffix(path.suffix + ".tmp")
                tmp.write_text(text)
                os.replace(tmp, path)
        finally:
            os.umask(old)

    def mark(self, st: State, stage: str) -> None:
        st.stages[stage] = round(time.time(), 1)
        self.save(st)
