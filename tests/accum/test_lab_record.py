"""lab_record: snapshot (hard links, unaffected by later merges), merge (seq at merge, private test scores, idempotent)."""
import json
from pathlib import Path

from src.rollout import lab_record


def round_dir(tmp, trial, recs, grades):
    t = tmp / "trials" / trial / "t1"
    for i, (rid, tag, status) in enumerate(recs):
        d = t / "agent" / "records" / rid
        (d / "code").mkdir(parents=True)
        (d / "code" / "a.py").write_text("print(1)")
        (d / "record.json").write_text(json.dumps({"id": rid, "tag": tag, "status": status, "seq": 10 + i,
                                                   "score": 0.5, "sha256": "h" + rid}))
    (t / "verifier").mkdir(parents=True)
    (t / "verifier" / "grade.json").write_text(json.dumps({"experiments": grades}))
    return tmp / "trials" / trial


def test_merge_and_snapshot(tmp_path):
    arch = tmp_path / "records" / "task"
    r1 = round_dir(tmp_path, "task__1", [("ea", "p1e1", "submitted"), ("eb", "p1e2", "no-submission")],
                   {"p1e1": {"score": 0.8, "valid": True}})
    out = lab_record.merge(arch, r1, "task__1", log=lambda m: None)
    assert out["merged"] == 2 and out["records"] == 2
    ra = json.loads((arch / "ea" / "record.json").read_text())
    assert ra["seq"] == 1 and ra["round_seq"] == 10 and ra["round"] == "task__1"
    priv = json.loads((arch / "private.json").read_text())
    assert priv["ea"]["test_score"] == 0.8 and priv["ea"]["test_valid"] and not priv["eb"]["test_valid"]
    assert lab_record.merge(arch, r1, "task__1", log=lambda m: None)["merged"] == 0  # idempotent
    snap = tmp_path / "snap"
    assert lab_record.snapshot(arch, snap) == 2
    assert not (snap / "private.json").exists() and not (snap / "seq").exists()
    assert (snap / "ea" / "code" / "a.py").stat().st_ino == (arch / "ea" / "code" / "a.py").stat().st_ino
    r2 = round_dir(tmp_path, "task__2", [("ec", "p1e1", "submitted")], {"p1e1": {"score": 0.9, "valid": True}})
    lab_record.merge(arch, r2, "task__2", log=lambda m: None)
    assert json.loads((arch / "ec" / "record.json").read_text())["seq"] == 3
    assert not (snap / "ec").exists()  # the snapshot did not change
    assert json.loads((snap / "ea" / "record.json").read_text())["seq"] == 1
