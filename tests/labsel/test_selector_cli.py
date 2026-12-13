"""experiments candidates / nominate (the selector's CLI): top-M ranking, nomination checks and the marker, refusals in
the wrong terminal, --help, and that no test score ever reaches the output."""
import importlib.util, json, os
from pathlib import Path

import pytest

CLI = Path(__file__).resolve().parents[2] / "src" / "rollout" / "experiments_cli.py"
LONG = "because its 5-fold CV agrees with validate"
TEST_SCORES = ("0.123456789", "0.987654321")  # sentinel test scores: must never be printed


def rec(lab, rid, seq, score, status="submitted", **extra):
    d = lab / "archive" / rid
    (d / "code").mkdir(parents=True)
    (d / "code" / "train.py").write_text("import lightgbm\n")
    (d / "sub.csv").write_text("id,y\n1,0\n")
    r = {"id": rid, "seq": seq, "status": status, "score": score, "signed": f"score={score} sig=0123456789abcdef",
         "submission": "sub.csv", "entry": "train.py", "code": ["train.py"], "tags": ["gbdt"], "system_tags": ["cpu"],
         "hypothesis": f"hypothesis of {rid}", "summary": f"summary of {rid}", "details": f"details of {rid} 5-fold CV",
         "conclusion": f"conclusion of {rid}", **extra}
    (d / "record.json").write_text(json.dumps(r))
    return r


def load(monkeypatch, tmp_path, selector=True, top_m=3, n=5, lower=False):
    lab = tmp_path / "lab"
    (lab / "store").mkdir(parents=True, exist_ok=True)
    (lab / "config.json").write_text(json.dumps({"min_field_chars": 20, "sel_top_m": top_m, "lower_is_better": lower}))
    scores = [0.70, 0.90, 0.80, 0.60, 0.85][:n]
    for i, s in enumerate(scores):
        # a stray test score in a record (must never be shown) and the archive's private.json (never snapshotted,
        # but even if it were there it must not be read)
        rec(lab, f"e{i}", i + 1, s, test_score=float(TEST_SCORES[i % 2]), private={"test": TEST_SCORES[0]})
    rec(lab, "enosub", 9, None, status="no-submission")
    (lab / "archive" / "private.json").write_text(json.dumps({"e0": {"test_score": float(TEST_SCORES[1])}}))
    sd = tmp_path / "ws" / "sel_x"
    sd.mkdir(parents=True)
    for k in ("LAB_EXP", "LAB_STAGE", "LAB_SEL_DIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LAB_DIR", str(lab))
    if selector:
        monkeypatch.setenv("LAB_SEL_DIR", str(sd))
    else:
        d = tmp_path / "ws" / "exp_a"; (d / ".records").mkdir(parents=True)
        monkeypatch.setenv("LAB_EXP", "exp_a"); monkeypatch.setenv("LAB_STAGE", str(d / ".records"))
    spec = importlib.util.spec_from_file_location("experiments_cli_sel", CLI)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    monkeypatch.chdir(sd)
    return m, lab, sd


def test_candidates_top_m_order(monkeypatch, tmp_path, capsys):
    m, lab, sd = load(monkeypatch, tmp_path)
    assert [r["id"] for r in m.candidates()] == ["e1", "e4", "e2"]   # top 3 by validation score
    assert m.main(["candidates"]) == 0
    out = capsys.readouterr().out
    assert "3 candidate(s): the top 3 of 5 submitted" in out
    assert out.index("e1") < out.index("e4") < out.index("e2") and "enosub" not in out and "e3 " not in out
    for f in ("hypothesis of e1", "summary of e1", "details of e1", "conclusion of e1"):
        assert f in out
    assert str(lab / "archive" / "e1" / "code" / "train.py") in out and str(lab / "archive" / "e1" / "sub.csv") in out


def test_candidates_lower_is_better_and_ties(monkeypatch, tmp_path):
    m, lab, sd = load(monkeypatch, tmp_path, lower=True, top_m=5)
    assert [r["id"] for r in m.candidates()] == ["e3", "e0", "e2", "e4", "e1"]
    rec(lab, "etie", 10, 0.60)  # ties the best (0.60): the earlier record (lower seq) stays first
    assert [r["id"] for r in m.candidates()][:2] == ["e3", "etie"]


def test_nominate_checks_and_marker(monkeypatch, tmp_path, capsys):
    m, lab, sd = load(monkeypatch, tmp_path)
    assert m.main(["nominate", "e3", "--reason", LONG]) == 2                     # submitted, but not in the top 3
    err = capsys.readouterr().err
    assert "e3 is not a candidate (it is not among the top 3" in err and "e1, e4, e2" in err
    assert m.main(["nominate", "enosub", "--reason", LONG]) == 2
    assert "not a submitted experiment" in capsys.readouterr().err
    assert m.main(["nominate", "ezzz", "--reason", LONG]) == 2
    assert "no experiment has this id" in capsys.readouterr().err
    assert m.main(["nominate", "e4", "--reason", "short"]) == 2
    assert "--reason is 5 chars; write at least 20" in capsys.readouterr().err
    assert not (sd / ".nominated").exists()
    assert m.main(["nominate", "e4", "--reason", LONG]) == 0
    assert "Nominated e4" in capsys.readouterr().out
    assert json.loads((sd / ".nominated").read_text())["id"] == "e4"
    assert m.main(["nominate", "e1", "--reason", LONG]) == 2                    # once
    assert "already nominated e4" in capsys.readouterr().err
    assert json.loads((sd / ".nominated").read_text())["id"] == "e4"


def test_selector_cannot_submit_or_validate(monkeypatch, tmp_path, capsys):
    m, lab, sd = load(monkeypatch, tmp_path)
    (sd / "p.csv").write_text("id,y\n1,0\n"); (sd / "t.py").write_text("x=1\n")
    assert m.main(["submit", "p.csv", "--entry", "t.py", "--hypothesis", LONG, "--summary", LONG, "--details", LONG,
                   "--conclusion", LONG]) == 2
    assert "not available to the selector" in capsys.readouterr().err
    assert m.main(["validate", "p.csv"]) == 2
    assert "not available to the selector" in capsys.readouterr().err


def test_experiment_cannot_nominate(monkeypatch, tmp_path, capsys):
    m, lab, sd = load(monkeypatch, tmp_path, selector=False)
    assert m.main(["nominate", "e1", "--reason", LONG]) == 2
    assert "only the selector can nominate" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        m.main(["--help"])
    out = capsys.readouterr().out
    assert "nominate" not in out and "candidates" not in out and "submit" in out


def test_help(monkeypatch, tmp_path, capsys):
    m, lab, sd = load(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        m.main(["--help"])
    out = capsys.readouterr().out
    assert "candidates" in out and "nominate" in out and "  submit" not in out
    with pytest.raises(SystemExit):
        m.main(["nominate", "--help"])
    out = capsys.readouterr().out
    assert "--reason" in out and "example:" in out and "held-out test rows" in out
    with pytest.raises(SystemExit):
        m.main(["nominate", "e1"])  # --reason missing: usage error with a pointer to --help
    assert "see `experiments nominate --help`" in capsys.readouterr().err


def test_no_test_score_leak(monkeypatch, tmp_path, capsys):
    m, lab, sd = load(monkeypatch, tmp_path, top_m=5)
    for argv in (["candidates"], ["show", "e0"], ["show", "e1"], ["list"], ["best"], ["tags"]):
        m.main(argv)
    cap = capsys.readouterr()
    text = cap.out + cap.err
    for s in TEST_SCORES:
        assert s not in text
    assert '"test_score"' not in text and '"private"' not in text and "private.json" not in text
