#!/usr/bin/env python3
"""Accumulating lab verifier step (root, after the task's own test.sh, now test_final.sh). The task owns the reward:
for EVERY experiment's submitted file (the lab runner saves each to /logs/agent/submissions/<tag>.csv) it writes into
/logs/verifier/grade.json "experiments" (also alone to /logs/verifier/experiments.json):

    {tag: {"test_score", "test_valid", "test_error",     the file graded on the TEST split (/tests/private/answers.csv)
           "val_score", "val_valid", "val_error",        the file graded on the VALIDATION split (the rows `validate`
                                                         scores: /tests/private_val/answers.csv, else
                                                         /workspace/private_val/answers.csv)
           "reward": {"val": R, "test": R},              the reward of each split (below)
           "score", "valid", "error"}}                   = the test fields (the format before rewards, still read by
                                                         src/rollout/lab_record.py)

and the reward rule as "reward_spec". The reward of a split is the leaderboard percentile of the file's score on that
split: the fraction of the Kaggle leaderboard (/tests/leaderboard.csv) it beats, ties counting half, in the task's
metric direction; NOVAL_REWARD (-0.1) if the file is invalid on that split; 0.0 if the task has no usable leaderboard.
This is the trainer's former option-3 mapping (`_task_reward`) for every task that is not saturated (saturated tasks
are not trained on). The direction and the invalid value come from /tests/reward.json (written by
scripts/port/make_accum_tasks.py); without it no rewards are written (the scores still are).

Agents never see any of this: /tests and /logs/verifier exist only after the agent has stopped. The trainer
(src/lab_credit, SPOOL_REWARD=lab_accum) reads the rewards; the copy guard, the no-submission value and the
advantages stay on its side. Never fails the verifier.

    python3 -I grade_experiments.py [--id-column COL] [--jobs N]

Importable: the pure reward functions (read_leaderboard, percentile, split_reward, experiment_entry) are the single
source of truth for the reward mapping, also used to fill in rewards of runs graded before this step wrote them.
"""
import argparse
import bisect
import concurrent.futures as cf
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

REWARD_KIND = "leaderboard_percentile"
REWARD_VERSION = 1
NOVAL_REWARD = -0.1


def to_score(raw):
    """A finite float, or None."""
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def read_leaderboard(path) -> list | None:
    """Sorted leaderboard scores (rows with a score, hasScore not False), or None if unreadable or empty."""
    try:
        with open(path) as f:
            rows = csv.DictReader(f)
            scores = sorted(float(r["score"]) for r in rows
                            if r.get("score") not in (None, "") and r.get("hasScore", "True") != "False")
    except (OSError, ValueError, KeyError):
        return None
    return scores or None


def percentile(board: list, score: float, lower_is_better: bool) -> float:
    """Fraction of the leaderboard a score beats (ties count half): 0 = last, 1 = first."""
    below, above = bisect.bisect_left(board, score), bisect.bisect_right(board, score)
    beaten = len(board) - above if lower_is_better else below
    return (beaten + 0.5 * (above - below)) / len(board)


def split_reward(score, valid: bool, board, lower_is_better: bool, noval: float = NOVAL_REWARD) -> float:
    """The reward of one split's grade: leaderboard percentile; `noval` if invalid; 0.0 without a leaderboard."""
    x = to_score(score) if valid else None
    if x is None:
        return noval
    return percentile(board, x, lower_is_better) if board else 0.0


def experiment_entry(test: dict, val: dict | None, board, lower_is_better: bool | None,
                     noval: float = NOVAL_REWARD) -> dict:
    """One experiment's grade.json entry from its test and validation grades ({score, valid, error}); rewards only if
    the direction is known (lower_is_better not None)."""
    tv = bool(test.get("valid")) and to_score(test.get("score")) is not None
    vv = val is not None and bool(val.get("valid")) and to_score(val.get("score")) is not None
    out = {"score": test.get("score") if tv else None, "valid": tv, "error": test.get("error"),
           "test_score": test.get("score") if tv else None, "test_valid": tv, "test_error": test.get("error"),
           "val_score": val.get("score") if vv else None, "val_valid": vv,
           "val_error": (val or {}).get("error") if val is not None else "not graded"}
    if lower_is_better is not None:
        out["reward"] = {"val": split_reward(out["val_score"], vv, board, lower_is_better, noval),
                         "test": split_reward(out["test_score"], tv, board, lower_is_better, noval)}
    return out


def reward_spec(board, lower_is_better: bool, noval: float) -> dict:
    return {"kind": REWARD_KIND, "version": REWARD_VERSION, "lower_is_better": lower_is_better,
            "noval_reward": noval, "leaderboard_size": len(board) if board else 0}


def _grade_cli(T: Path, sub: Path, answers: Path, id_column: str | None, leaderboard: bool) -> dict:
    cmd = [sys.executable, "-I", str(T / "grader" / "grade_cli.py"), "--grader-dir", str(T / "grader"),
           "--answers", str(answers), "--submission", str(sub)]
    if leaderboard and (T / "leaderboard.csv").exists():
        cmd += ["--leaderboard", str(T / "leaderboard.csv")]
    if id_column:
        cmd += ["--id-column", id_column]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        g = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:
        return {"score": None, "valid": False, "error": f"grader crashed: {type(e).__name__}: {e}"[:300]}
    return {"score": g.get("score") if g.get("valid") else None, "valid": bool(g.get("valid")),
            "error": (str(g.get("error"))[:300] if g.get("error") else None)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id-column")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--subs", default="/logs/agent/submissions")
    ap.add_argument("--tests", default="/tests")
    ap.add_argument("--out", default="/logs/verifier")
    ap.add_argument("--val-answers", default="", help="default: <tests>/private_val/answers.csv, else "
                                                      "/workspace/private_val/answers.csv")
    a = ap.parse_args()
    T, out = Path(a.tests), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    val_answers = next((p for p in (Path(a.val_answers) if a.val_answers else None,
                                    T / "private_val" / "answers.csv", Path("/workspace/private_val/answers.csv"))
                        if p is not None and p.is_file()), None)
    try:
        spec = json.loads((T / "reward.json").read_text())
        lower, noval = bool(spec["lower_is_better"]), float(spec.get("noval_reward", NOVAL_REWARD))
    except Exception:
        lower, noval = None, NOVAL_REWARD  # no reward rule: scores only
    board = read_leaderboard(T / "leaderboard.csv")

    def grade(f: Path) -> dict:
        test = _grade_cli(T, f, T / "private" / "answers.csv", a.id_column, leaderboard=True)
        val = (_grade_cli(T, f, val_answers, a.id_column, leaderboard=False) if val_answers is not None
               else {"score": None, "valid": False, "error": "no validation answers"})
        return experiment_entry(test, val, board, lower, noval)

    subs = sorted(Path(a.subs).glob("*.csv"))
    with cf.ThreadPoolExecutor(max(1, a.jobs)) as ex:
        res = dict(zip((f.stem for f in subs), ex.map(grade, subs)))
    (out / "experiments.json").write_text(json.dumps(res, indent=1))
    gf = out / "grade.json"
    try:
        g = json.loads(gf.read_text())
    except Exception:
        g = {"score": None, "valid_submission": False, "reward": 0.0}
    g["experiments"] = res
    if lower is not None:
        g["reward_spec"] = reward_spec(board, lower, noval)
    gf.write_text(json.dumps(g, indent=1))
    # Scores only (never answers); the agent has stopped when this runs.
    print(f"experiments graded on the test and validation splits: {len(res)} ("
          + ", ".join(f"{t}: test={v['test_score'] if v['test_valid'] else 'invalid'} "
                      f"val={v['val_score'] if v['val_valid'] else 'invalid'}"
                      + (f" R(val)={v['reward']['val']:.4f} R(test)={v['reward']['test']:.4f}" if "reward" in v else "")
                      for t, v in res.items()) + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
