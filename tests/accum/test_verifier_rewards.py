"""Task-owned rewards (src/rollout/accum_verifier/grade_experiments.py): the verifier's reward per split equals the
trainer's former option-3 mapping (_task_reward) for every non-saturated task, on many synthetic scores, boards and
directions, invalid and missing cases; the verifier end to end (both splits graded, rewards written); the task-variant
builder (reward.json, validation answers, unchanged environment); private.json keeps the rewards."""
import bisect, importlib, json, math, os, random, subprocess, sys
from pathlib import Path

import pytest

from src.rollout.accum_verifier import grade_experiments as V

REPO = Path(__file__).resolve().parents[2]


# --- the former trainer mapping, frozen (src/trainer/spool_rollout.py @ 2db6dde: _to_score, _leaderboard,
# _percentile, _task_reward without saturated tasks) ---------------------------------------------------------------
def old_to_score(raw):
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def old_percentile(board, score, lower_is_better):
    below, above = bisect.bisect_left(board, score), bisect.bisect_right(board, score)
    beaten = len(board) - above if lower_is_better else below
    return (beaten + 0.5 * (above - below)) / len(board)


def old_task_reward(score, board, lower_is_better, noval=-0.1):
    if score is None:
        return noval
    return old_percentile(board, score, lower_is_better) if board else 0.0


def old_reward_of_grade(score, valid, board, low):
    """How the trainer turned a grade into R: invalid / unparsable -> no score -> LAB_NOVAL_R."""
    return old_task_reward(old_to_score(score) if valid else None, board, low)


def _boards(rng):
    yield None                                                       # no leaderboard
    yield [0.5]                                                      # one entry
    yield sorted(rng.uniform(-3, 3) for _ in range(50))
    yield sorted(round(rng.uniform(0, 1), 2) for _ in range(300))     # many ties
    yield sorted(rng.choice([0.1, 0.2, 0.2, 0.9]) for _ in range(20))
    yield sorted(10 ** rng.uniform(-6, 6) for _ in range(1000))


def test_split_reward_equals_former_task_reward():
    rng = random.Random(0)
    n = 0
    for board in _boards(rng):
        pts = list(board or [0.0]) + [b + d for b in (board or [0.0])[:20] for d in (-1e-9, 1e-9)]
        pts += [rng.uniform(-5, 5) for _ in range(200)] + [-1e300, 1e300]
        for low in (False, True):
            for x in pts:
                for valid in (True, False):
                    assert V.split_reward(x, valid, board, low) == old_reward_of_grade(x, valid, board, low)
                    assert V.split_reward(str(x), valid, board, low) == old_reward_of_grade(str(x), valid, board, low)
                    n += 2
            for bad in (None, "", "nan", float("nan"), float("inf"), "-inf", "abc", [1]):
                assert V.split_reward(bad, True, board, low) == old_reward_of_grade(bad, True, board, low) == -0.1
                n += 1
    assert n > 10000


def test_split_reward_equals_legacy_module_function(tmp_path, monkeypatch):
    """The legacy SPOOL_REWARD=lab mode still has _task_reward; for a non-saturated task it is the verifier's mapping."""
    monkeypatch.setenv("SPOOL_DIR", str(tmp_path / "spool")); monkeypatch.setenv("SPOOL_SATURATED", "")
    monkeypatch.setenv("SPOOL_OWN_SCORES", str(tmp_path / "own.json"))
    sys.modules.pop("src.trainer.spool_rollout", None)
    sr = importlib.import_module("src.trainer.spool_rollout")
    rng = random.Random(1)
    for board in _boards(rng):
        for low in (False, True):
            for x in [None] + [rng.uniform(-4, 4) for _ in range(300)] + list(board or [])[:30]:
                assert V.split_reward(x, x is not None, board, low, sr.LAB_NOVAL_R) == \
                    sr._task_reward("not-saturated", x, board, low)
    sys.modules.pop("src.trainer.spool_rollout", None)


def test_leaderboard_parse_matches_trainer(tmp_path):
    f = tmp_path / "lb.csv"
    f.write_text("teamName,score,hasScore\na,0.3,True\nb,,True\nc,0.1,False\nd,0.2,True\ne,0.25,\n")
    assert V.read_leaderboard(f) == [0.2, 0.25, 0.3]
    f.write_text("teamName,score\na,x\n")
    assert V.read_leaderboard(f) is None                             # unparsable -> no board (reward 0.0)
    assert V.read_leaderboard(tmp_path / "missing.csv") is None


def test_experiment_entry():
    board = [0.1, 0.2, 0.3, 0.4]
    e = V.experiment_entry({"score": 0.35, "valid": True}, {"score": 0.25, "valid": True}, board, False)
    assert e["test_valid"] and e["val_valid"] and e["score"] == 0.35 and e["valid"]
    assert e["reward"] == {"test": old_percentile(board, 0.35, False), "val": old_percentile(board, 0.25, False)}
    e = V.experiment_entry({"score": 0.35, "valid": True}, {"score": None, "valid": False, "error": "bad"}, board, True)
    assert e["reward"]["val"] == -0.1 and e["reward"]["test"] == old_percentile(board, 0.35, True)
    e = V.experiment_entry({"score": float("nan"), "valid": True}, None, board, False)
    assert not e["test_valid"] and not e["valid"] and e["reward"] == {"val": -0.1, "test": -0.1}
    assert "reward" not in V.experiment_entry({"score": 0.3, "valid": True}, None, board, None)  # no direction


# --- the verifier end to end ---------------------------------------------------------------------------------------
GRADE_CLI = """import argparse, json
ap = argparse.ArgumentParser()
for k in ("--grader-dir", "--answers", "--submission", "--leaderboard", "--id-column"):
    ap.add_argument(k)
a = ap.parse_args()
x = open(a.submission).read().strip()
if x == "bad":
    print(json.dumps({"valid": False, "score": None, "error": "wrong columns"}))
else:
    off = float(open(a.answers).read().strip())   # the split's answers shift the score (tells the splits apart)
    print(json.dumps({"valid": True, "score": float(x) + off}))
"""


def make_tests_dir(root: Path, lower: bool | None, board=(0.1, 0.2, 0.3, 0.4, 0.5)):
    T = root / "tests"
    (T / "grader").mkdir(parents=True)
    (T / "grader" / "grade_cli.py").write_text(GRADE_CLI)
    (T / "private").mkdir()
    (T / "private" / "answers.csv").write_text("0.0")
    (T / "private_val").mkdir()
    (T / "private_val" / "answers.csv").write_text("0.05")
    (T / "leaderboard.csv").write_text("score\n" + "\n".join(map(str, board)))
    if lower is not None:
        (T / "reward.json").write_text(json.dumps({"lower_is_better": lower, "noval_reward": -0.1}))
    subs = root / "subs"
    subs.mkdir()
    (subs / "exp.csv").write_text("0.33")
    (subs / "exp2.csv").write_text("bad")
    out = root / "verifier"
    out.mkdir()
    (out / "grade.json").write_text(json.dumps({"score": 0.3, "valid_submission": True}))
    return T, subs, out


@pytest.mark.parametrize("lower", [False, True])
def test_verifier_writes_rewards(tmp_path, lower):
    T, subs, out = make_tests_dir(tmp_path, lower)
    r = subprocess.run([sys.executable, "-I", str(REPO / "src/rollout/accum_verifier/grade_experiments.py"),
                        "--tests", str(T), "--subs", str(subs), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    g = json.loads((out / "grade.json").read_text())
    board = [0.1, 0.2, 0.3, 0.4, 0.5]
    e = g["experiments"]["exp"]
    assert e["test_score"] == pytest.approx(0.33) and e["val_score"] == pytest.approx(0.38)
    assert e["reward"]["test"] == old_task_reward(0.33, board, lower)
    assert e["reward"]["val"] == old_task_reward(e["val_score"], board, lower)
    assert e["score"] == e["test_score"] and e["valid"]                 # the fields lab_record reads
    bad = g["experiments"]["exp2"]
    assert not bad["valid"] and bad["reward"] == {"val": -0.1, "test": -0.1}
    assert g["reward_spec"] == {"kind": "leaderboard_percentile", "version": 1, "lower_is_better": lower,
                                "noval_reward": -0.1, "leaderboard_size": 5}
    assert g["score"] == 0.3                                             # the final-submission grade is kept
    assert json.loads((out / "experiments.json").read_text()) == g["experiments"]
    assert "0.05" not in r.stdout                                        # answers are never printed


def test_verifier_without_reward_rule_writes_scores_only(tmp_path):
    T, subs, out = make_tests_dir(tmp_path, None)
    subprocess.run([sys.executable, "-I", str(REPO / "src/rollout/accum_verifier/grade_experiments.py"),
                    "--tests", str(T), "--subs", str(subs), "--out", str(out)], check=True, capture_output=True)
    g = json.loads((out / "grade.json").read_text())
    assert "reward_spec" not in g and "reward" not in g["experiments"]["exp"]
    assert g["experiments"]["exp"]["score"] == pytest.approx(0.33)


# --- the task-variant builder ----------------------------------------------------------------------------------------
def make_src_task(src: Path, name: str, hib: bool):
    t = src / name
    (t / "environment" / "private_val").mkdir(parents=True)
    (t / "environment" / "private_val" / "answers.csv").write_text("id,y\n1,0\n")
    (t / "environment" / "Dockerfile").write_text("FROM python:3.12\nWORKDIR /workspace\n")
    (t / "tests").mkdir()
    (t / "tests" / "test.sh").write_text("#!/bin/bash\necho final\n")
    (t / "task.toml").write_text(f'[metadata]\nhigher_is_better = {"true" if hib else "false"}\nid_column = "id"\n\n'
                                 '[verifier]\ntimeout_sec = 600.0\n')
    return t


def test_make_accum_tasks(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_src_task(src, "up", True); make_src_task(src, "down", False); make_src_task(src, "wrong", True)
    dirs = tmp_path / "dirs.json"
    dirs.write_text(json.dumps({"up": "higher", "down": "lower", "wrong": "lower"}))
    r = subprocess.run([sys.executable, str(REPO / "scripts/port/make_accum_tasks.py"), "--src", str(src),
                        "--dst", str(dst), "--directions", str(dirs)], capture_output=True, text=True)
    assert r.returncode == 1 and "wrong: task.toml says" in r.stderr     # direction disagreement: refused
    assert not (dst / "wrong").exists()
    for name, low in (("up", False), ("down", True)):
        d = dst / name
        assert json.loads((d / "tests" / "reward.json").read_text())["lower_is_better"] is low
        va, sva = d / "tests" / "private_val" / "answers.csv", src / name / "environment" / "private_val" / "answers.csv"
        assert va.stat().st_ino == sva.stat().st_ino                     # hard link, not a copy
        df = d / "environment" / "Dockerfile"
        assert df.stat().st_ino == (src / name / "environment" / "Dockerfile").stat().st_ino   # environment unchanged
        assert (d / "tests" / "test_final.sh").read_text() == "#!/bin/bash\necho final\n"
        assert "grade_experiments.py --id-column 'id'" in (d / "tests" / "test.sh").read_text()
        assert (d / "tests" / "grade_experiments.py").read_text() == \
            (REPO / "src/rollout/accum_verifier/grade_experiments.py").read_text()
        assert "timeout_sec = 3600.0" in (d / "task.toml").read_text()
        assert "timeout_sec = 600.0" in (src / name / "task.toml").read_text()   # source untouched


def test_private_json_keeps_verifier_rewards(tmp_path):
    from src.rollout import lab_record
    t = tmp_path / "trials" / "task__1" / "t1"
    d = t / "agent" / "records" / "ea"
    d.mkdir(parents=True)
    (d / "record.json").write_text(json.dumps({"id": "ea", "tag": "exp", "status": "submitted", "score": 0.25,
                                               "sha256": "h", "trial": "task__1"}))
    (t / "verifier").mkdir(parents=True)
    entry = V.experiment_entry({"score": 0.35, "valid": True}, {"score": 0.25, "valid": True}, [0.1, 0.3], False)
    (t / "verifier" / "grade.json").write_text(json.dumps({"experiments": {"exp": entry}}))
    arch = tmp_path / "records" / "task"
    lab_record.merge(arch, tmp_path / "trials" / "task__1", "task__1", log=lambda m: None, t=0)
    p = json.loads((arch / "private.json").read_text())["ea"]
    assert p["reward"] == entry["reward"] and p["test_score"] == 0.35 and p["verifier_val_valid"]
