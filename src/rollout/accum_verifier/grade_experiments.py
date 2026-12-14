#!/usr/bin/env python3
"""Accumulating lab verifier step (root, after the task's own test.sh, now test_final.sh): grade EVERY experiment's
submitted file (the lab runner saves each to /logs/agent/submissions/<tag>.csv) on the TEST split
(/tests/private/answers.csv, never visible to agents) and add {tag: {score, valid, error}} as "experiments" to
/logs/verifier/grade.json (also written alone to /logs/verifier/experiments.json). The trainer's SPOOL_REWARD=lab_accum
reads it. Never fails the verifier.

    python3 -I grade_experiments.py [--id-column COL] [--jobs N]
"""
import argparse, concurrent.futures as cf, json, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--id-column")
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--subs", default="/logs/agent/submissions")
ap.add_argument("--tests", default="/tests")
ap.add_argument("--out", default="/logs/verifier")
a = ap.parse_args()
T, out = Path(a.tests), Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def grade(f: Path) -> dict:
    cmd = [sys.executable, "-I", str(T / "grader" / "grade_cli.py"), "--grader-dir", str(T / "grader"),
           "--answers", str(T / "private" / "answers.csv"), "--submission", str(f)]
    if (T / "leaderboard.csv").exists():
        cmd += ["--leaderboard", str(T / "leaderboard.csv")]
    if a.id_column:
        cmd += ["--id-column", a.id_column]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        g = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:
        return {"score": None, "valid": False, "error": f"grader crashed: {type(e).__name__}: {e}"[:300]}
    return {"score": g.get("score") if g.get("valid") else None, "valid": bool(g.get("valid")),
            "error": (str(g.get("error"))[:300] if g.get("error") else None)}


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
gf.write_text(json.dumps(g, indent=1))
print(f"experiments graded on the test split: {len(res)} ("
      + ", ".join(f"{t}={v['score']}" if v["valid"] else f"{t}=invalid" for t, v in res.items()) + ")")
