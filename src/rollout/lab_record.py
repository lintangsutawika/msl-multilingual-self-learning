"""The persistent per-task lab record (docs/accum/DESIGN.md §2), kept by the dispatcher on the client node.

    runs/<rollout run>/records/<task>/
        <id>/record.json + code/ + keep/ + <submission>   one folder per experiment (never modified once written)
        seq                                               last assigned seq
        private.json                                      {id: {t, test_score, test_valid, trial, reward: {val, test},
                                                          ...}}: never shown to agents
        .lock                                             flock for snapshot / merge

Asynchronous lab: one experiment per trial. snapshot(): before a trial starts, hard-link copy (cp -al: no data copied) of the record folders into
runs/<run>/record_snapshots/<trial>/, bind-mounted read-only into the round's sandbox at /var/lib/msl-lab/archive.
Record files are never rewritten in place (merge writes new folders and renames), so a snapshot stays as it was even
while other rounds of the task merge.
The snapshot's record count is the experiment's index t(e) (the dispatcher keeps it in runs/<run>/lab_index/<trial>.json).
merge(): as soon as the trial ends, its record (synced back in <trial dir>/*/agent/records/<id>/) is copied in, numbered
(seq assigned at merge) and its t, test-split score and the verifier's reward per split (grade.json "experiments")
stored in private.json. A trial that made model calls but left no record (crashed, or stopped by SIGTERM before its logs came
back) gets a stub `no-submission` record. Concurrent merges of one task are serialised by the lock.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

WARN_GB = float(os.environ.get("LAB_ARCHIVE_WARN_GB", "5"))


@contextmanager
def locked(archive: Path):
    archive.mkdir(parents=True, exist_ok=True)
    with open(archive / ".lock", "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _records(archive: Path) -> list[Path]:
    return sorted(p.parent for p in archive.glob("*/record.json") if not p.parent.name.startswith("."))


def snapshot(archive: Path, snap: Path) -> int:
    """Hard-link snapshot of archive's record folders into snap (created, world-readable). Returns the record count."""
    snap.mkdir(parents=True, exist_ok=True)
    os.chmod(snap, 0o755)
    with locked(archive):
        recs = _records(archive)
        if recs:
            subprocess.run(["cp", "-al", *[str(r) for r in recs], str(snap)], check=True)
    return len(recs)


def _write_json(f: Path, obj) -> None:
    tmp = f.with_name(f".{f.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, f)


def size_bytes(archive: Path) -> int:
    return sum(p.stat().st_size for p in archive.rglob("*") if p.is_file() and not p.is_symlink())


def merge(archive: Path, trial_dir: Path, trial: str, log=print, t: int | None = None, stub: bool = False) -> dict:
    """Merge a finished trial's record(s) (trial_dir/*/agent/records/<id>/) into archive. Idempotent (ids already in
    the archive are skipped; a stub is written once per trial). stub=True: write a `no-submission` record if the trial
    left none. Returns {"merged": n, "records": total, "bytes": archive size}."""
    import time as _time
    found = sorted({p.parent for p in trial_dir.glob("*/agent/records/*/record.json")})
    grades = {}
    for g in trial_dir.glob("*/verifier/grade.json"):
        try:
            grades = json.loads(g.read_text()).get("experiments") or {}
        except Exception:
            pass
    news = []
    for d in found:
        try:
            news.append((json.loads((d / "record.json").read_text()), d))
        except Exception as e:
            log(f"record merge {trial}: unreadable {d}: {e}")
    news.sort(key=lambda x: (x[0].get("seq") or 0, x[0].get("id")))
    merged = 0
    with locked(archive):
        if not news and stub and not any(json.loads((r / "record.json").read_text()).get("trial") == trial
                                         for r in _records(archive)):
            sd = archive / f".stub-{trial}"
            shutil.rmtree(sd, ignore_errors=True)
            sd.mkdir(parents=True)
            rid = "s" + __import__("hashlib").sha1(trial.encode()).hexdigest()[:10]
            (sd / "record.json").write_text(json.dumps({
                "id": rid, "status": "no-submission", "score": None, "signed": None, "tags": [], "system_tags": [],
                "hypothesis": "", "details": "", "conclusion": "", "code": [], "kept": [], "trial": trial,
                "summary": "No submission: the experiment was stopped before it finished; nothing of it was kept."}))
            news.append((json.loads((sd / "record.json").read_text()), sd))
        try:
            seq = int((archive / "seq").read_text().strip())
        except Exception:
            seq = max([0] + [int(json.loads((r / "record.json").read_text()).get("seq") or 0) for r in _records(archive)])
        try:
            private = json.loads((archive / "private.json").read_text())
        except Exception:
            private = {}
        for rec, d in news:
            rid = rec.get("id")
            if not rid or (archive / rid).exists():
                continue
            tmp = archive / f".{rid}.tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(d, tmp)
            seq += 1
            rec.update(seq=seq, trial=rec.get("trial") or trial, t=t, merged_at=round(_time.time(), 1))
            (tmp / "record.json").unlink()
            _write_json(tmp / "record.json", rec)
            subprocess.run(["chmod", "-R", "a+rX,go-w", str(tmp)], check=False)
            os.replace(tmp, archive / rid)
            g = grades.get(rec.get("tag") or "") if rec.get("status") == "submitted" else None
            private[rid] = {"trial": rec["trial"], "t": t, "seq": seq, "status": rec.get("status"),
                            "test_score": (g or {}).get("score"), "test_valid": bool((g or {}).get("valid")),
                            "val_score": rec.get("score"), "sha256": rec.get("sha256")}
            if g is not None and "reward" in g:  # the task's verifier's rewards per split (grade_experiments.py)
                private[rid].update(reward=g["reward"], verifier_val_score=g.get("val_score"),
                                    verifier_val_valid=bool(g.get("val_valid")))
            merged += 1
        (archive / "seq").write_text(str(seq))
        _write_json(archive / "private.json", private)
        os.chmod(archive / "private.json", 0o600)
        n = len(_records(archive))
        for sd in archive.glob(".stub-*"):
            shutil.rmtree(sd, ignore_errors=True)
    b = size_bytes(archive)
    log(f"record {archive.name}: merged {merged} record(s) from {trial}; {n} records, {b / 1e9:.2f} GB"
        + (f"  WARNING: over {WARN_GB:g} GB" if b > WARN_GB * 1e9 else ""))
    return {"merged": merged, "records": n, "bytes": b}
