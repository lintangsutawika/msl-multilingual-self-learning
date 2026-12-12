"""experiments_cli: submit once, field lengths, --entry/--keep, code capture rules, list/sort/tag filtering, tags."""
import importlib.util, json, os, stat
from pathlib import Path

import pytest

CLI = Path(__file__).resolve().parents[2] / "src" / "rollout" / "experiments_cli.py"
LONG = "x" * 25


def load(monkeypatch, tmp_path, exp="exp_abc"):
    lab = tmp_path / "lab"
    (lab / "store").mkdir(parents=True, exist_ok=True)
    d = tmp_path / "ws" / exp
    (d / ".records").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LAB_DIR", str(lab))
    monkeypatch.setenv("LAB_EXP", exp)
    monkeypatch.setenv("LAB_STAGE", str(d / ".records"))
    pub = tmp_path / "public"; pub.mkdir(exist_ok=True)
    (pub / "sample_submission.csv").write_text("id,pred\n1,0\n")
    monkeypatch.setenv("LAB_PUBLIC", str(pub))
    # fake grader on PATH: a valid signed score unless the file name contains "bad"
    b = tmp_path / "bin"; b.mkdir(exist_ok=True)
    v = b / "validate"
    v.write_text('#!/bin/sh\ncase "$1" in *bad*) echo "validate: invalid submission" >&2; exit 1;; esac\n'
                 'echo "score=$(cat "$1" | tail -1 | cut -d, -f2) sig=0123456789abcdef"\n')
    v.chmod(0o755)
    monkeypatch.setenv("PATH", f"{b}:{os.environ['PATH']}")
    (lab / "config.json").write_text(json.dumps({"min_field_chars": 20, "keep_max_mb": 1.0, "code_max_mb": 0.05,
                                                 "code_file_max_mb": 0.02}))
    spec = importlib.util.spec_from_file_location("experiments_cli_t", CLI)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    monkeypatch.chdir(d)
    return m, lab, d


def submit_args(f="sub.csv", entry="train.py", **kw):
    a = ["submit", f, "--entry", entry, "--hypothesis", kw.get("h", LONG), "--summary", kw.get("s", LONG),
         "--details", kw.get("d", LONG), "--conclusion", kw.get("c", LONG)]
    if "tags" in kw:
        a += ["--tags", kw["tags"]]
    for k in kw.get("keep", []):
        a += ["--keep", k]
    return a


def write_exp(d, score="0.75"):
    (d / "train.py").write_text("import lightgbm as lgb\nfrom sklearn.model_selection import KFold\nimport pandas\n")
    (d / "sub.csv").write_text(f"id,pred\n1,{score}\n")


def test_submit_once_and_marker(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    write_exp(d)
    assert m.main(submit_args(tags="LightGBM, Target Encoding,lightgbm")) == 0
    assert (d / ".submitted").exists()
    recs = list((d / ".records").glob("*/record.json"))
    assert len(recs) == 1
    r = json.loads(recs[0].read_text())
    assert r["status"] == "submitted" and r["score"] == 0.75 and r["signed"].startswith("score=0.75 sig=")
    assert r["tags"] == ["lightgbm", "target-encoding"]
    assert r["system_tags"] == ["lightgbm", "sklearn", "cpu"]
    assert r["entry"] == "train.py" and "train.py" in r["code"]
    assert (recs[0].parent / "sub.csv").is_file() and len(r["sha256"]) == 64
    assert "finished" in capsys.readouterr().out
    rid = recs[0].parent.name
    assert m.main(submit_args()) == 2  # second submit refused
    assert f"already submitted (record ID {rid}); an experiment submits once" in capsys.readouterr().err
    assert len(list((d / ".records").glob("*/record.json"))) == 1


def test_min_field_lengths_and_entry(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    write_exp(d)
    assert m.main(submit_args(c="learned a lot")) == 2
    assert "--conclusion is 13 chars; write at least 20: what you learned and what to try next" in capsys.readouterr().err
    assert m.main(submit_args(entry="missing.py")) == 2
    assert m.main(submit_args(entry="../../etc.py")) == 2
    assert not (d / ".submitted").exists() and not list((d / ".records").glob("*"))


def test_invalid_file_not_recorded(monkeypatch, tmp_path):
    m, lab, d = load(monkeypatch, tmp_path)
    write_exp(d)
    (d / "bad.csv").write_text("id,pred\n1,0.1\n")
    assert m.main(submit_args(f="bad.csv")) == 1
    assert not (d / ".submitted").exists()
    assert m.main(submit_args()) == 0  # can still submit a valid file


def test_file_outside_folder_refused(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    write_exp(d)
    other = tmp_path / "ws" / "exp_other"; other.mkdir()
    (other / "s.csv").write_text("id,pred\n1,0.9\n")
    assert m.main(submit_args(f=str(other / "s.csv"))) == 2
    assert f"is in another experiment's folder (exp_other); submit a file from {d}" in capsys.readouterr().err


def test_keep_and_cap(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    write_exp(d)
    (d / "feats").mkdir(); (d / "feats" / "emb.npy").write_bytes(b"0" * 1000)
    (d / "big.npy").write_bytes(b"0" * 2_000_000)
    assert m.main(submit_args(keep=["big.npy"])) == 2
    assert "a record keeps at most 1 MB" in capsys.readouterr().err
    assert m.main(submit_args(keep=["feats"])) == 0
    rd = next((d / ".records").glob("*/record.json")).parent
    r = json.loads((rd / "record.json").read_text())
    assert r["kept"] == ["feats"] and (rd / "keep" / "feats" / "emb.npy").is_file()


def test_capture_rules(monkeypatch, tmp_path):
    m, lab, d = load(monkeypatch, tmp_path)
    (d / "a.py").write_text("print(1)\n")
    (d / "sub" / "deep").mkdir(parents=True); (d / "sub" / "deep" / "b.sh").write_text("echo\n")
    (d / "notes.md").write_text("n\n"); (d / "cfg.yaml").write_text("k: 1\n")
    for skip in ("data.csv", "x.parquet", "m.pkl", "w.pt", "img.png"):
        (d / skip).write_text("x")
    (d / ".tmp" / "t.py").parent.mkdir(exist_ok=True); (d / ".tmp" / "t.py").write_text("x")
    (d / "__pycache__").mkdir(); (d / "__pycache__" / "c.py").write_text("x")
    (d / "huge.py").write_text("#" * 30_000)          # over the 0.02 MB per-file cap
    for i in range(5):
        (d / f"out{i}.json").write_text("{}" + " " * 15_000)  # fill the 0.05 MB record cap
    kept, skipped = m.capture_code(d, tmp_path / "code", 0.02, 0.05, entry="a.py")
    assert {"a.py", "sub/deep/b.sh", "notes.md", "cfg.yaml"} <= set(kept)
    assert not any(k.endswith((".csv", ".parquet", ".pkl", ".pt", ".png")) or k.startswith((".tmp", "__pycache__"))
                   for k in kept)
    assert any(s.startswith("huge.py (over") for s in skipped)
    assert any("record code cap" in s for s in skipped)  # some out*.json dropped
    assert (tmp_path / "code" / "sub" / "deep" / "b.sh").is_file()


def _rec(lab, rid, seq, score, tags=(), sys_tags=("cpu",), status="submitted", where="store"):
    rd = lab / where / rid; rd.mkdir(parents=True)
    (rd / "record.json").write_text(json.dumps({"id": rid, "seq": seq, "score": score, "status": status,
                                                "tags": list(tags), "system_tags": list(sys_tags),
                                                "hypothesis": f"h{rid}", "conclusion": "c", "summary": "s",
                                                "signed": "score=1 sig=0123456789abcdef", "phase": 1, "tag": "p1e1",
                                                "round": "secret-round", "test_score": 9.9}))


def test_list_sort_limit_tag(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    _rec(lab, "ea", 1, 0.5, tags=["lightgbm"], where="archive")
    _rec(lab, "eb", 2, 0.9, tags=["xgboost"])
    _rec(lab, "ec", 3, None, status="no-submission")
    _rec(lab, "ed", 4, 0.7, tags=["lightgbm", "stacking"])
    capsys.readouterr()
    m.main(["list"]); out = capsys.readouterr().out.splitlines()
    assert [l.split()[1] for l in out[1:]] == ["eb", "ed", "ea", "ec"]
    m.main(["list", "--sort", "recent", "--limit", "2"]); out = capsys.readouterr().out.splitlines()
    assert [l.split()[1] for l in out[1:]] == ["ed", "ec"] and "showing 2" in out[0]
    m.main(["list", "--sort", "best"]); out = capsys.readouterr().out.splitlines()
    assert [l.split()[1] for l in out[1:]] == ["eb", "ed", "ea", "ec"]
    m.main(["list", "--tag", "LightGBM"]); out = capsys.readouterr().out.splitlines()
    assert [l.split()[1] for l in out[1:]] == ["ed", "ea"]
    m.main(["list", "--tag", "lightgbm", "--tag", "stacking"]); out = capsys.readouterr().out.splitlines()
    assert [l.split()[1] for l in out[1:]] == ["ed"]
    assert "[no-submission]" in next(m._line(r) for r in m.records() if r["id"] == "ec")


def test_lower_is_better(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    cfg = json.loads((lab / "config.json").read_text()); cfg["lower_is_better"] = True
    (lab / "config.json").write_text(json.dumps(cfg))
    _rec(lab, "ea", 1, 0.5); _rec(lab, "eb", 2, 0.2)
    capsys.readouterr(); m.main(["best"])
    assert '"id": "eb"' in capsys.readouterr().out


def test_show_hides_private_fields_and_tags(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    _rec(lab, "ea", 1, 0.5, tags=["lightgbm"], sys_tags=["lightgbm", "cpu"], where="archive")
    _rec(lab, "eb", 2, 0.9, tags=["xgboost"])
    capsys.readouterr()
    m.main(["show", "ea"]); out = capsys.readouterr().out
    for hidden in ("signed", "sig=", "phase", "p1e1", "secret-round", "test_score", "9.9"):
        assert hidden not in out
    assert "record folder:" in out
    m.main(["tags"]); out = capsys.readouterr().out
    assert "lightgbm" in out and "cpu" in out
    line = next(l for l in out.splitlines() if l.strip().startswith("cpu"))
    assert line.split()[1] == "2" and "best=0.9" in line


def test_validate_records_nothing_and_cap(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    write_exp(d)
    assert m.main(["validate", "sub.csv"]) == 0
    out = capsys.readouterr().out
    assert "score=0.75" in out
    assert out.strip().splitlines()[-1].startswith("(feedback only — nothing recorded; submit once with: experiments submit FILE --entry")
    assert not list((d / ".records").glob("*")) and not list((lab / "store").glob("*"))
    assert len(m.validations(d)) == 1
    cfg = json.loads((lab / "config.json").read_text()); cfg["validate_cap"] = 2
    (lab / "config.json").write_text(json.dumps(cfg))
    assert m.main(["validate", "sub.csv"]) == 0
    capsys.readouterr()
    assert m.main(["validate", "sub.csv"]) == 2
    err = capsys.readouterr().err
    assert "at most 2 validations per experiment" in err and "`experiments submit` is still available" in err
    assert m.main(submit_args()) == 0                                   # submit still works after the cap


def test_nosub_record(monkeypatch, tmp_path):
    m, lab, d = load(monkeypatch, tmp_path)
    write_exp(d)
    m.main(["validate", "sub.csv"])
    r = m.nosub_record(d, d / ".records", calls=12, seconds=600)
    assert r["status"] == "no-submission" and r["score"] is None
    assert "12 model calls" in r["summary"] and "last validation score 0.75" in r["summary"]
    assert "train.py" in r["code"]


def test_rows_check(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    write_exp(d)
    (tmp_path / "public" / "sample_submission.csv").write_text("id,pred\n1,0\n2,0\n3,0\n")
    assert m.main(submit_args()) == 2
    assert "sub.csv has 1 rows, sample_submission.csv has 3 (one per test row): predict every row of test.csv" in capsys.readouterr().err


def test_help_documents_everything(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        m.main(["--help"])
    top = capsys.readouterr().out
    for c in ("submit", "validate", "list", "show", "best", "tags"):
        assert f"e.g. experiments {c}" in top
    with pytest.raises(SystemExit):
        m.main(["submit", "--help"])
    h = " ".join(capsys.readouterr().out.split())
    for flag in ("--entry", "--hypothesis", "--summary", "--details", "--conclusion", "--tags", "--keep"):
        assert f"e.g. {flag}" in h, flag
    for phrase in ("ENDS your experiment", "every row of /workspace/public/test.csv", "sample_submission.csv",
                   "own experiment folder", "at least 20", "relative to your experiment folder", "at most 1 MB",
                   "example:"):
        assert phrase in h, phrase
    for c, flags in (("list", ("--sort", "--limit", "--tag")), ("show", ("ID",)), ("validate", ("FILE",)),
                     ("best", ()), ("tags", ())):
        with pytest.raises(SystemExit):
            m.main([c, "--help"])
        h = capsys.readouterr().out
        assert "example" in h and all(f in h for f in flags)


def test_missing_flag_points_to_help(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        m.main(["submit", "sub.csv", "--hypothesis", LONG])
    err = capsys.readouterr().err
    assert "--entry" in err and "experiments submit --help" in err


def novalidate(lab):
    cfg = json.loads((lab / "config.json").read_text()); cfg["validate"] = False
    (lab / "config.json").write_text(json.dumps(cfg))


def test_validate_off(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    novalidate(lab)
    write_exp(d)
    assert m.main(["validate", "sub.csv"]) == 2
    assert "not available in this lab" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        m.main(submit_args())                                     # --self-score is required
    assert "--self-score" in capsys.readouterr().err
    assert m.main(submit_args() + ["--self-score", "abc"]) == 2
    assert "--self-score is required here" in capsys.readouterr().err
    (tmp_path / "bin" / "validate").write_text("#!/bin/sh\nexit 99\n")  # the oracle must not be called
    assert m.main(submit_args() + ["--self-score", "0.81"]) == 0
    r = json.loads(next((d / ".records").glob("*/record.json")).read_text())
    assert r["score"] is None and r["signed"] is None and r["self_score"] == 0.81 and r["validated"] is False
    rd = next((d / ".records").glob("*")); (lab / "store" / rd.name).parent.mkdir(exist_ok=True)
    import shutil; shutil.move(str(rd), str(lab / "store" / rd.name))
    capsys.readouterr()
    m.main(["list"]); out = capsys.readouterr().out
    assert "self-reported validation score (unverified)" in out and "self-score=0.81" in out
    m.main(["show", rd.name]); out = capsys.readouterr().out
    assert "0.81 (self-reported, unverified)" in out
    with pytest.raises(SystemExit):
        m.main(["--help"])
    top = capsys.readouterr().out
    assert "e.g. experiments validate" not in top and "validate  " not in top
    with pytest.raises(SystemExit):
        m.main(["submit", "--help"])
    h = " ".join(capsys.readouterr().out.split())
    assert "e.g. --self-score" in h and "no validation service" in h


def test_public_view_never_has_test_scores(monkeypatch, tmp_path, capsys):
    m, lab, d = load(monkeypatch, tmp_path)
    rd = lab / "archive" / "ex"; rd.mkdir(parents=True)
    (rd / "record.json").write_text(json.dumps({"id": "ex", "seq": 1, "score": 0.5, "status": "submitted",
                                                "test_score": 0.987654, "test_valid": True, "t": 3, "trial": "x__1"}))
    capsys.readouterr()
    for cmd in (["list"], ["show", "ex"], ["best"], ["tags"]):
        m.main(cmd)
    out = capsys.readouterr().out
    assert "0.987654" not in out and "test_score" not in out and "x__1" not in out
    assert not {"test_score", "test_valid", "t", "trial"} & set(m.public(json.loads((rd / "record.json").read_text())))
