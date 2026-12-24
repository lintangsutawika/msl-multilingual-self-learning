"""The lab record across visits, kept by the harness (training only; docs/agents/EXTERNAL_LAB_AGENT.md §6).

    <record_store>/<task>/
        <id>/record.json + code/ + keep/ + <submission>   immutable once written (src/rollout/lab_record.py's layout)
        seq                                               last assigned seq
        .lock                                             flock (lab_record.locked; works on /groups Lustre)

load(): under the lock, the task's record folders -> t = count, ids = the snapshot; the folders are uploaded into the
sandbox's archive WITHOUT keep/ (§15 decision 5: kept files are fetched on `experiments fork`).
append(): at each experiment's end, before the verifier: the downloaded record is copied to .<id>.tmp, then under
the lock seq += 1, record.json gets seq / trial / t / merged_at and the folder is renamed into place. Idempotent by
id. No private.json: test scores and rewards stay in the trial dirs (verifier/grade.json) and the trainer joins
record.trial -> grade.json (src/lab_credit/trials.py: private_from_trials).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from src.rollout.lab_record import locked


def _records(task_dir: Path) -> list[Path]:
    return sorted(p.parent for p in task_dir.glob("*/record.json") if not p.parent.name.startswith("."))


class RecordStore:
    def __init__(self, root: Path | str):
        self.root = Path(root)

    def task_dir(self, task: str) -> Path:
        return self.root / task

    def load(self, task: str) -> tuple[int, list[str], list[Path]]:
        """(t, ids, folders) of the task's record now (under the lock: no half-appended record is seen)."""
        d = self.task_dir(task)
        with locked(d):
            recs = _records(d)
        return len(recs), [r.name for r in recs], recs

    def stage_snapshot(self, task: str, dest: Path, skip_keep: bool = True) -> tuple[int, list[str]]:
        """Copy the task's record folders (without keep/) into dest/<id>/ (for upload). Returns (t, ids)."""
        d = self.task_dir(task)
        dest.mkdir(parents=True, exist_ok=True)
        with locked(d):
            recs = _records(d)
            for r in recs:
                shutil.copytree(r, dest / r.name, dirs_exist_ok=True,
                                ignore=(lambda src, names, r=r: ["keep"] if Path(src) == r and skip_keep else []))
        return len(recs), [r.name for r in recs]

    def append(self, task: str, record_dir: Path, trial: str, t: int | None) -> dict | None:
        """Append one finished experiment's record folder (record.json + code + keep + submission). Returns the
        stored record.json (None if the id is already there)."""
        rec = json.loads((record_dir / "record.json").read_text())
        rid = rec.get("id")
        if not rid:
            raise ValueError(f"{record_dir}: record without id")
        d = self.task_dir(task)
        d.mkdir(parents=True, exist_ok=True)
        if (d / rid).exists():
            return None
        tmp = d / f".{rid}.tmp-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(record_dir, tmp)  # the copy is outside the lock: concurrent visits contend only for the rename
        with locked(d):
            if (d / rid).exists():
                shutil.rmtree(tmp, ignore_errors=True)
                return None
            try:
                seq = int((d / "seq").read_text().strip())
            except Exception:
                seq = max([0] + [int(json.loads((r / "record.json").read_text()).get("seq") or 0) for r in _records(d)])
            seq += 1
            rec.update(seq=seq, trial=rec.get("trial") or trial, t=t, merged_at=round(time.time(), 1))
            f = tmp / "record.json"
            f.unlink()
            f.write_text(json.dumps(rec, indent=1))
            subprocess.run(["chmod", "-R", "a+rX,go-w", str(tmp)], check=False)
            os.replace(tmp, d / rid)
            sq = d / ".seq.tmp"
            sq.write_text(str(seq))
            os.replace(sq, d / "seq")
        return rec

    def retract(self, task: str, trial: str) -> list[str]:
        """Remove the records a trial appended (task groups: a cancelled straggler is never in the lab record; the
        agent of a cancelled trial appends nothing, so this covers only a record appended just before the cancel).
        Under the lock; returns the removed ids. seq is not rewound (ids and seqs stay unique)."""
        d = self.task_dir(task)
        if not d.is_dir():
            return []
        gone = []
        with locked(d):
            for r in _records(d):
                try:
                    if json.loads((r / "record.json").read_text()).get("trial") != trial:
                        continue
                except Exception:
                    continue
                tmp = d / f".{r.name}.retracted-{os.getpid()}"
                os.replace(r, tmp)          # out of the record at once (a loader never sees half a record)
                shutil.rmtree(tmp, ignore_errors=True)
                gone.append(r.name)
        return gone
