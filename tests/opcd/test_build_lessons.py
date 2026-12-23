"""scripts/opcd/build_lessons.py on a synthetic run: finished trials only, holdout runs left out, banned text never in a
lesson, test scores never read, and its output loads in ContextDistill's LessonStore with the manifest."""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.lab_credit import opcd as C  # noqa: E402

spec = importlib.util.spec_from_file_location("build_lessons", REPO / "scripts/opcd/build_lessons.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def trial(run: Path, name: str, recs: list[dict], finished=True, lower=False):
    t = run / "trials" / name
    (t / "x" / "verifier").mkdir(parents=True)
    (t / "result.json").write_text(json.dumps({"finished_at": "2026" if finished else None}))
    (t / "x" / "verifier" / "grade.json").write_text(json.dumps({"is_lower_better": lower, "score": 0.123456789}))
    for r in recs:
        d = t / "x" / "agent" / "records" / r["id"]
        d.mkdir(parents=True)
        d.joinpath("record.json").write_text(json.dumps(r))


def rec(i, score, status="submitted", **kw):
    return {"id": f"e{i:03d}", "status": status, "score": score, "validated": status == "submitted",
            "tags": ["lightgbm", "cv5"], "hypothesis": f"hyp {i}.", "summary": f"summary {i}.",
            "conclusion": f"concl {i}. The test_score was 0.9 per grade.json. Next steps: try stacking.", **kw}


def test_build(tmp_path):
    run = tmp_path / "run"
    trial(run, "taskA__1r0", [rec(1, 0.5), rec(2, 0.9), rec(3, None, status="no-submission")])
    trial(run, "taskA__1r1", [rec(4, 0.7)])
    trial(run, "taskA__1r2", [rec(5, 0.99)])  # holdout
    trial(run, "taskB__1r0", [rec(6, 0.3)], finished=False)
    out = tmp_path / "L"
    assert B.main(["--runs", str(run), "--out", str(out), "--holdout-runs", "r2"]) == 0
    a = json.loads((out / "tasks" / "taskA.json").read_text())
    assert not (out / "tasks" / "taskB.json").exists()  # unfinished
    assert "e005" not in a["sources"] and "0.99" not in a["text"]  # holdout
    assert a["sources"][0] == "e002"  # best first (higher is better)
    for bad in ("test_score", "grade.json", "0.123456789"):
        assert bad not in a["text"]
    assert a["id"] == C.lessons_hash(a["text"].strip())
    m = json.loads((out / "manifest.json").read_text())
    assert "taskA__1r2" in m["built_from"]["holdout"] and "taskB__1r0" in m["built_from"]["skipped_unfinished"]
    o = C.ContextDistillOptions(teacher="sglang", teacher_url="u", lessons_dir=str(out), lessons_scope="task")
    store = C.LessonStore(o)
    assert store.get("taskA").id == a["id"]
    dom = a["domain"]
    od = C.ContextDistillOptions(teacher="sglang", teacher_url="u", lessons_dir=str(out), lessons_scope="domain",
                                 domain_index=str(tmp_path / "idx.jsonl"))
    (tmp_path / "idx.jsonl").write_text(json.dumps({"task_id": "taskA", "domain": dom}) + "\n")
    assert C.LessonStore(od).get("taskA").scope == "domain"
