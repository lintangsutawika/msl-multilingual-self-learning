"""The WeightPusher's records (docs/port/infra-ownership.md 3.3 / C4).

    <record dir>/pusher.json       state: {stream_id, offset, last_label, last_file_version, local_dir, mode}
    <record dir>/versions.jsonl    one line per push: {label, kind, stream_id, file_version, path, engines{url: ok|error},
                                   push_s, t}
    <adapter dir>/current.json     LoRA: {name, version, path, engines} (the forwarder's per-call adapter record; written
                                   only after every lent engine loaded it, the format disk-lora wrote)
    <adapter dir>/<name>/          LoRA: the adapter files (hard links of the trainer's committed dir) + version.json
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


class Records:
    def __init__(self, record_dir: str | Path):
        self.dir = Path(record_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    @property
    def state_file(self) -> Path:
        return self.dir / "pusher.json"

    @property
    def versions_file(self) -> Path:
        return self.dir / "versions.jsonl"

    def state(self) -> dict[str, Any]:
        return read_json(self.state_file, {}) or {}

    def save_state(self, **changes: Any) -> dict[str, Any]:
        st = {**self.state(), **changes, "updated_at": time.time()}
        write_json(self.state_file, st)
        return st

    def append(self, rec: dict[str, Any]) -> None:
        with open(self.versions_file, "a") as f:
            f.write(json.dumps({**rec, "t": round(time.time(), 3)}, sort_keys=True) + "\n")

    def versions(self) -> list[dict[str, Any]]:
        try:
            return [json.loads(line) for line in self.versions_file.read_text().splitlines() if line.strip()]
        except OSError:
            return []
