"""SPOOL_REWARD=lab_accum on synthetic rounds: R from test scores, leave-one-out advantage per phase, copy guard,
frontier bonus, no-submission value, and the full _lab_accum_eligible path from spool files."""
import hashlib, hmac, importlib, json, os, sys
from pathlib import Path

import pytest

COMP = "toytask"
KEY = b"k3y"


def sign(v):
    return f"score={v} sig=" + hmac.new(KEY, f"{COMP}:{v}".encode(), hashlib.sha256).hexdigest()[:16]


@pytest.fixture
def sr(tmp_path, monkeypatch):
    root = tmp_path / "rollout"
    (root / "spool").mkdir(parents=True); (root / "trials").mkdir()
    tasks = tmp_path / "tasks"
    (tasks / COMP / "environment").mkdir(parents=True)
    (tasks / COMP / "environment" / "score_key").write_bytes(KEY)
    (tasks / COMP / "environment" / "leaderboard.csv").write_text("score\n" + "\n".join(str(i / 10) for i in range(10)))
    (tmp_path / "dirs.json").write_text(json.dumps({COMP: "higher"}))
    for k, v in dict(SPOOL_DIR=root / "spool", SPOOL_TRIALS_DIR=root / "trials", SPOOL_REWARD="lab_accum",
                     SPOOL_STATE=tmp_path / "consumed.json", SPOOL_OWN_SCORES=tmp_path / "own.json",
                     SPOOL_TASKS_DIR=tasks, SCORE_KEYS_DIR=tasks, METRIC_DIRECTIONS=tmp_path / "dirs.json",
                     SPOOL_SATURATED="", SPOOL_LAB_FRONTIER_BONUS="0").items():
        monkeypatch.setenv(k, str(v))
    sys.modules.pop("src.trainer.spool_rollout", None)
    m = importlib.import_module("src.trainer.spool_rollout")
    m._root = root
    return m


def traj(store, archive=(), phases=2, k=2):
    exps = {f"p{p}e{e}": {"phase": p} for p in range(1, phases + 1) for e in range(1, k + 1)}
    return {"experiments": exps, "store": store, "archive": list(archive)}


def rec(tag, seq, val, sha=None, status="submitted"):
    return {"id": "e" + tag, "tag": tag, "seq": seq, "score": val, "status": status, "sha256": sha or ("h" + tag),
            "signed": sign(val) if status == "submitted" else None}


BOARD = [i / 10 for i in range(10)]


def test_rewards_loo(sr):
    store = [rec("p1e1", 1, 0.5), rec("p1e2", 2, 0.3), rec("p2e1", 3, 0.6), rec("p2e2", 4, None, status="no-submission")]
    grade = {"experiments": {"p1e1": {"score": 0.55, "valid": True}, "p1e2": {"score": 0.25, "valid": True},
                             "p2e1": {"score": 0.95, "valid": True}}}
    res = sr.accum_rewards(COMP, traj(store), grade, {}, BOARD, False, "b")
    q = lambda s: sr._percentile(BOARD, s, False)
    assert res["p1e1"]["R"] == pytest.approx(q(0.55)) and res["p1e2"]["R"] == pytest.approx(q(0.25))
    assert res["p1e1"]["A"] == pytest.approx(q(0.55) - q(0.25))
    assert res["p1e2"]["A"] == pytest.approx(q(0.25) - q(0.55))
    assert res["p2e2"]["R"] == sr.LAB_NOVAL_R and res["p2e2"]["why"] == "no submission"
    assert res["p2e1"]["A"] == pytest.approx(q(0.95) - sr.LAB_NOVAL_R)


def test_invalid_unsigned_copy(sr):
    bad = rec("p1e2", 2, 0.3); bad["signed"] = "score=0.3 sig=0000000000000000"
    store = [rec("p1e1", 1, 0.5), bad, rec("p2e1", 3, 0.7, sha="hp1e1"), rec("p2e2", 4, 0.5)]
    grade = {"experiments": {"p1e1": {"score": 0.55, "valid": True}, "p1e2": {"score": 0.3, "valid": True},
                             "p2e1": {"score": 0.55, "valid": True}, "p2e2": {"score": 0.55, "valid": True}}}
    res = sr.accum_rewards(COMP, traj(store), grade, {}, BOARD, False)
    assert res["p1e2"]["why"] == "unverified signature"
    assert res["p2e1"]["why"] == "copy of an earlier record"          # same sha256
    assert res["p2e2"]["why"] == "copy of an earlier record"          # same val AND test score as p1e1
    assert res["p1e1"]["why"] == ""                                   # the original keeps its reward
    grade["experiments"]["p1e1"] = {"score": None, "valid": False}
    assert sr.accum_rewards(COMP, traj(store), grade, {}, BOARD, False)["p1e1"]["why"] == "invalid on test"


def test_archive_copy_and_frontier(sr, monkeypatch):
    archive = [{"id": "eold", "seq": 1, "score": 0.4, "sha256": "hold", "status": "submitted"}]
    private = {"eold": {"test_score": 0.65, "test_valid": True}}
    store = [rec("p1e1", 2, 0.5, sha="hold"), rec("p1e2", 3, 0.6)]
    grade = {"experiments": {"p1e1": {"score": 0.65, "valid": True}, "p1e2": {"score": 0.85, "valid": True}}}
    monkeypatch.setattr(sr, "FRONTIER_BONUS", 0.1)
    res = sr.accum_rewards(COMP, traj(store, archive, phases=1), grade, private, BOARD, False)
    assert res["p1e1"]["why"] == "copy of an earlier record"
    assert res["p1e2"]["frontier"] and res["p1e2"]["R"] == pytest.approx(sr._percentile(BOARD, 0.85, False) + 0.1)


def _calls(trial, n, v=0):
    out, prompt = [], [1, 2, 3]
    for i in range(n):
        out.append({"id": f"{trial}-{i}", "trial": trial, "ts": i, "prompt_token_ids": list(prompt),
                    "response_token_ids": [10 + i], "response_logprobs": [-0.1], "ids_logprobs_aligned": True,
                    "weight_version": v})
        prompt = prompt + [10 + i, 99]
    return out


def test_eligible_end_to_end(sr):
    root = sr._root
    base = f"{COMP}__1211000000r0"
    store = [rec("p1e1", 1, 0.5), rec("p1e2", 2, 0.3), rec("p2e1", 3, 0.6), rec("p2e2", 4, 0.2)]
    grade = {"score": 0.5, "valid_submission": True,
             "experiments": {"p1e1": {"score": 0.55, "valid": True}, "p1e2": {"score": 0.25, "valid": True},
                             "p2e1": {"score": 0.95, "valid": True}, "p2e2": {"score": 0.15, "valid": True}}}
    t = root / "trials" / base / "t1"
    (t / "agent").mkdir(parents=True); (t / "verifier").mkdir()
    (t / "agent" / "trajectory.json").write_text(json.dumps(traj(store)))
    (t / "verifier" / "grade.json").write_text(json.dumps(grade))
    for tag in ("p1e1", "p1e2", "p2e1", "p2e2"):
        with open(root / "spool" / f"{base}-{tag}.jsonl", "w") as fh:
            for c in _calls(f"{base}-{tag}", 3):
                fh.write(json.dumps(c) + "\n")
    assert sr._lab_accum_eligible(set(), 0) == []  # no result.json yet: round still running
    (t / "result.json").write_text("{}")
    out = sr._lab_accum_eligible(set(), 0)
    assert len(out) == 4  # one segment per experiment (3 extending calls)
    advs = sorted(round(a, 6) for _, a in out)
    q = lambda s: sr._percentile(BOARD, s, False)
    want = sorted(round(x, 6) for x in (q(.55) - q(.25), q(.25) - q(.55), q(.95) - q(.15), q(.15) - q(.95)))
    assert advs == want
    assert sum(a for _, a in out) == pytest.approx(0.0)
