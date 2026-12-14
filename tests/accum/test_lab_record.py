"""lab_record: snapshot (hard links, unaffected by later merges), merge (seq at merge, t, private test scores,
idempotent), stub no-submission record for a stopped experiment."""
import json
from pathlib import Path

from src.rollout import lab_record


def trial_dir(tmp, trial, rid, status="submitted", grade=0.8, records=True):
    t = tmp / "trials" / trial / "t1"
    if records:
        d = t / "agent" / "records" / rid
        (d / "code").mkdir(parents=True)
        (d / "code" / "a.py").write_text("print(1)")
        (d / "record.json").write_text(json.dumps({"id": rid, "tag": "exp", "status": status, "score": 0.5,
                                                   "sha256": "h" + rid, "trial": trial}))
    (t / "verifier").mkdir(parents=True)
    (t / "verifier" / "grade.json").write_text(json.dumps({"experiments": {"exp": {"score": grade, "valid": True}}}))
    return tmp / "trials" / trial


def test_merge_snapshot_stub(tmp_path):
    arch = tmp_path / "records" / "task"
    q = lambda m: None
    assert lab_record.merge(arch, trial_dir(tmp_path, "task__1", "ea"), "task__1", log=q, t=0)["merged"] == 1
    ra = json.loads((arch / "ea" / "record.json").read_text())
    assert ra["seq"] == 1 and ra["t"] == 0 and ra["trial"] == "task__1"
    priv = json.loads((arch / "private.json").read_text())
    assert priv["ea"]["test_score"] == 0.8 and priv["ea"]["t"] == 0
    assert lab_record.merge(arch, trial_dir(tmp_path, "task__1b", "ea"), "task__1b", log=q, t=0)["merged"] == 0
    snap = tmp_path / "snap"
    assert lab_record.snapshot(arch, snap) == 1
    assert not (snap / "private.json").exists()
    assert (snap / "ea" / "code" / "a.py").stat().st_ino == (arch / "ea" / "code" / "a.py").stat().st_ino
    lab_record.merge(arch, trial_dir(tmp_path, "task__2", "eb", status="no-submission"), "task__2", log=q, t=1)
    assert json.loads((arch / "eb" / "record.json").read_text())["seq"] == 2 and not (snap / "eb").exists()
    # a stopped experiment without records: stub once (if it made calls), never twice
    td = trial_dir(tmp_path, "task__3", None, records=False)
    assert lab_record.merge(arch, td, "task__3", log=q, t=2, stub=False)["merged"] == 0
    assert lab_record.merge(arch, td, "task__3", log=q, t=2, stub=True)["merged"] == 1
    assert lab_record.merge(arch, td, "task__3", log=q, t=2, stub=True)["merged"] == 0
    stub = [json.loads(p.read_text()) for p in arch.glob("s*/record.json")]
    assert len(stub) == 1 and stub[0]["status"] == "no-submission" and stub[0]["t"] == 2 and stub[0]["seq"] == 3
    assert not list(arch.glob(".stub-*"))


def test_no_test_score_reaches_the_sandbox(tmp_path):
    """Merge, snapshot and the install's root copy: test scores live only in private.json (600, never snapshotted)."""
    import os, subprocess
    arch = tmp_path / "records" / "task"
    lab_record.merge(arch, trial_dir(tmp_path, "task__1", "ea", grade=0.913579), "task__1", log=lambda m: None, t=0)
    assert oct(os.stat(arch / "private.json").st_mode)[-3:] == "600"
    assert "0.913579" in (arch / "private.json").read_text()
    snap = tmp_path / "snap"
    lab_record.snapshot(arch, snap)
    copy = tmp_path / "sandbox_archive"; copy.mkdir()
    subprocess.run(["cp", "-a", f"{snap}/.", str(copy)], check=True)          # what the agent install does
    for root in (snap, copy, arch / "ea"):
        for f in root.rglob("*"):
            if f.is_file():
                text = f.read_text(errors="replace")
                assert "0.913579" not in text and "test_score" not in text, f
