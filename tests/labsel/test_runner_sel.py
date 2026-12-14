"""lab_runner and the selector: the {judged_note} placeholder in both modes, the selector prompt, run_selector (skip
with < 2 candidates; nomination ends it; selection.json), the eval's final-selection files (predictions.csv = nominee,
predictions_bestval.csv = best-val pick; fallback), and the continuous budget reservation."""
import importlib.util, json, os, threading, time, types
from pathlib import Path

import pytest

from tests.accum.test_lab_runner import SRC, FakeConv, stub_openhands

INSTR = """# Task

Predict y for each row.

# Metric direction

Higher is better.

# Dataset

train.csv and test.csv.

# Workflow

single agent workflow

# Rules
- Only the submitted `predictions.csv` is graded.
"""


@pytest.fixture
def lr(tmp_path, monkeypatch):
    stub_openhands()
    lab = tmp_path / "lab"; (lab / "store").mkdir(parents=True)
    monkeypatch.setenv("LAB_DIR", str(lab)); monkeypatch.setenv("LAB_CLI", str(SRC / "experiments_cli.py"))
    for k in ("LAB_CONTINUOUS", "LAB_SELECTOR", "LAB_SEL_MAX_ITER", "LAB_SEL_MAX_SECONDS", "LAB_EXP", "LAB_STAGE", "LAB_SEL_DIR"):
        monkeypatch.delenv(k, raising=False)
    spec = importlib.util.spec_from_file_location("lab_runner_sel", SRC / "lab_runner.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    (lab / "config.json").write_text(json.dumps({"min_field_chars": 10, "sel_top_m": 5}))
    return m, lab, tmp_path


def store_rec(lab, rid, score, seq, status="submitted"):
    d = lab / "store" / rid; d.mkdir(parents=True)
    (d / "p.csv").write_text(f"id,y\n1,{rid}\n")
    (d / "record.json").write_text(json.dumps({"id": rid, "seq": seq, "status": status, "score": score,
                                               "submission": "p.csv", "hypothesis": "h", "summary": "s",
                                               "details": "d", "conclusion": "c"}))


# --- prompt placeholder (E2) ----------------------------------------------------------------------------------------
def test_judged_note_training_and_eval(lr, monkeypatch):
    m, lab, tmp = lr
    p = m.lab_prompt(INSTR, Path("/workspace/exp_x"), 3600)
    assert "Your experiment is judged on the validation score of the file you submit** (the score `validate` reports)." in p
    assert "test rows" not in p and "{judged_note}" not in p
    monkeypatch.setenv("LAB_CONTINUOUS", "1")
    p = m.lab_prompt(INSTR, Path("/workspace/exp_x"), 3600)
    assert ("The lab's final answer is chosen from the submitted experiments and graded on held-out test rows no one "
            "sees** — submit the version you expect to generalize best.") in p
    assert "judged on the validation score" not in p


def test_submit_help_follows_mode(lr, monkeypatch, capsys):
    m, lab, tmp = lr
    spec = importlib.util.spec_from_file_location("cli_h", SRC / "experiments_cli.py")
    for cont, want in ((False, "judged on the validation score of this file"), (True, "held-out test rows no")):
        (lab / "config.json").write_text(json.dumps({"continuous": cont}))
        cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
        with pytest.raises(SystemExit):
            cli.main(["submit", "--help"])
        assert want in capsys.readouterr().out


def test_selector_prompt(lr, monkeypatch):
    m, lab, tmp = lr
    monkeypatch.setenv("LAB_SEL_TOP_M", "5")
    p = m.selector_prompt(INSTR, 4, 900, 25)
    assert "Predict y for each row." in p and "Higher is better." in p and "train.csv and test.csv" in p
    assert "single agent workflow" not in p and "Only the submitted" not in p          # no Workflow / Rules
    assert "held-out test rows that no one has seen" in p and "experiments nominate ID --reason" in p
    assert "4 candidates" in p and "15 minutes and 25 steps" in p and "{" not in p


# --- run_selector -------------------------------------------------------------------------------------------------
def test_selector_skipped_with_one_candidate(lr):
    m, lab, tmp = lr
    store_rec(lab, "e1", 0.8, 1); store_rec(lab, "e2", None, 2, status="no-submission")
    sel = m.run_selector(INSTR, "m", "k", "u", tmp / "logs0")
    assert sel["skipped"] and sel["nominee"] is None and sel["best_val"] == "e1"
    assert json.loads((tmp / "logs0" / "selection.json").read_text())["skipped"]


def _nominates(rid):
    def fn(ws):
        os.environ["LAB_SEL_DIR"] = str(ws)
        spec = importlib.util.spec_from_file_location("cli_sel_agent", SRC / "experiments_cli.py")
        cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
        try:
            assert cli.main(["nominate", rid, "--reason", "its CV agrees with validate"]) == 0
        finally:
            os.environ.pop("LAB_SEL_DIR", None)
    return fn


def test_selector_nominates(lr, monkeypatch):
    m, lab, tmp = lr
    for i, s in enumerate([0.7, 0.9, 0.8]):
        store_rec(lab, f"e{i}", s, i + 1)
    FakeConv.behaviour["fn"] = _nominates("e2")
    t0 = time.time()
    sel = m.run_selector(INSTR, "m", "k", "u", tmp / "logs", max_seconds=8, d=tmp / "ws" / "sel_x")
    assert time.time() - t0 < 6                                   # ended by the nomination watcher
    assert sel["nominee"] == "e2" and sel["best_val"] == "e1" and sel["ended_by"] == "nominate"
    assert [c["id"] for c in sel["candidates"]] == ["e1", "e2", "e0"]
    assert json.loads((tmp / "logs" / "selection.json").read_text())["nominee"] == "e2"


# --- eval final selection -----------------------------------------------------------------------------------------
def test_final_files(lr):
    m, lab, tmp = lr
    for i, s in enumerate([0.7, 0.9, 0.8]):
        store_rec(lab, f"e{i}", s, i + 1)
    store = m._read_records(lab / "store")
    final, bv = tmp / "predictions.csv", tmp / "predictions_bestval.csv"
    f = m.choose_final(store, nominee="e2", dest=str(final), bestval_dest=str(bv), bestval_id="e1")
    assert f["id"] == "e2" and f["bestval"]["id"] == "e1" and f["how"] == "selector's nominee"
    assert final.read_text() == "id,y\n1,e2\n" and bv.read_text() == "id,y\n1,e1\n"
    f = m.choose_final(store, nominee=None, dest=str(final), bestval_dest=str(bv))           # no nomination: fallback
    assert f["id"] == "e1" and final.read_text() == bv.read_text() == "id,y\n1,e1\n"
    f = m.choose_final(store, nominee="ezz", dest=str(final), bestval_dest=str(bv))
    assert f["id"] == "e1" and "nominee ezz" in f["how"]


def test_continuous_reserves_selector_budget(lr, monkeypatch):
    m, lab, tmp = lr
    monkeypatch.setenv("LAB_TOTAL_SECONDS", "2400"); monkeypatch.setenv("LAB_TOTAL_STEPS", "300")
    c = m.continuous_cfg()
    assert (c["total_seconds"], c["total_steps"]) == (2400.0, 300)
    monkeypatch.setenv("LAB_SELECTOR", "1")
    c = m.continuous_cfg()
    assert (c["total_seconds"], c["total_steps"]) == (1500.0, 275)
    monkeypatch.setenv("LAB_SEL_MAX_SECONDS", "600"); monkeypatch.setenv("LAB_SEL_MAX_ITER", "10")
    c = m.continuous_cfg()
    assert (c["total_seconds"], c["total_steps"]) == (1800.0, 290)
