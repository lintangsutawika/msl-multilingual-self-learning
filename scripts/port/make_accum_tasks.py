"""Accumulating-lab copy of the MLE-Dojo training tasks (docs/accum/DESIGN.md §3): the verifier also grades every
experiment's submitted file on the TEST split.

    python3 scripts/port/make_accum_tasks.py [--src DIR] [--dst DIR] [--force]

The shared task tree (--src) stays untouched. Each task is hard-link copied (cp -al: no data duplicated) to --dst/<task>;
in the copy only directory entries change or new files are written (so no shared inode is modified):
  tests/test.sh      -> renamed tests/test_final.sh (the original verifier: final predictions, grade.json)
  tests/test.sh         new: runs test_final.sh, then tests/grade_experiments.py (src/rollout/accum_verifier/), which
                        grades /logs/agent/submissions/<tag>.csv on tests/private/answers.csv into grade.json "experiments"
  task.toml             new file: [verifier] timeout_sec raised to --verifier-timeout (default 3600: up to 2 x LAB_K
                        extra test gradings)
The environment (Dockerfile, data, score_key, leaderboard) is unchanged, so prepared images and score keys still match.
"""
import argparse, re, shutil, subprocess, sys, tomllib
from pathlib import Path

G = "/groups/gai51740/aci18914wh/msl/data"
REPO = Path(__file__).resolve().parents[2]
TEST_SH = """#!/usr/bin/env bash
# Accumulating lab verifier (scripts/port/make_accum_tasks.py): the task's own verifier (final predictions), then the
# test-split grade of every experiment's submitted file (grade.json "experiments").
bash /tests/test_final.sh
rc=$?
python3 -I /tests/grade_experiments.py {idarg} --jobs 4 || echo "grade_experiments failed"
exit $rc
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{G}/mle-dojo-harbor-tasks-v2-nokaggle/tasks")
    ap.add_argument("--dst", default=f"{G}/mle-dojo-harbor-tasks-v2-nokaggle-accum/tasks")
    ap.add_argument("--verifier-timeout", type=float, default=3600.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for t in sorted(p for p in src.iterdir() if (p / "task.toml").is_file()):
        out = dst / t.name
        if out.exists() and a.force:
            subprocess.run(["rm", "-rf", str(out)], check=True)
        if out.exists():
            continue
        subprocess.run(["cp", "-al", str(t), str(out)], check=True)
        (out / "tests" / "test.sh").rename(out / "tests" / "test_final.sh")
        meta = tomllib.loads((t / "task.toml").read_text()).get("metadata") or {}
        idc = meta.get("id_column")
        (out / "tests" / "test.sh").write_text(TEST_SH.replace("{idarg}", f"--id-column '{idc}'" if idc else ""))
        (out / "tests" / "test.sh").chmod(0o755)
        shutil.copy(REPO / "src/rollout/accum_verifier/grade_experiments.py", out / "tests" / "grade_experiments.py")
        toml = (t / "task.toml").read_text()
        new, k = re.subn(r"(?ms)(^\[verifier\]\s*\ntimeout_sec\s*=\s*)[0-9.]+", rf"\g<1>{a.verifier_timeout}", toml)
        if k != 1:
            print(f"{t.name}: no [verifier] timeout_sec; left as is", file=sys.stderr)
        (out / "task.toml").unlink()
        (out / "task.toml").write_text(new)
        n += 1
    print(f"{n} task(s) written to {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
