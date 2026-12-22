"""Accumulating-lab copy of the MLE-Dojo training tasks (docs/accum/DESIGN.md §3): the verifier also grades every
experiment's submitted file on the TEST and VALIDATION splits and writes each split's REWARD (the task owns the reward:
leaderboard percentile in the task's direction, -0.1 if invalid; src/rollout/accum_verifier/grade_experiments.py).

    python3 scripts/port/make_accum_tasks.py [--src DIR] [--dst DIR] [--directions FILE] [--noval-reward R] [--force]

The shared task tree (--src) stays untouched. Each task is hard-link copied (cp -al: no data duplicated) to --dst/<task>;
in the copy only directory entries change or new files are written (so no shared inode is modified):
  tests/test.sh      -> renamed tests/test_final.sh (the original verifier: final predictions, grade.json)
  tests/test.sh         new: runs test_final.sh, then tests/grade_experiments.py (src/rollout/accum_verifier/), which
                        grades /logs/agent/submissions/<tag>.csv on both splits into grade.json "experiments"
  tests/reward.json     new: the reward rule's inputs: metric direction (task.toml higher_is_better, checked against
                        --directions) and the invalid-file reward (--noval-reward)
  tests/private_val/answers.csv  new hard link of environment/private_val/answers.csv (the validation answers;
                        /tests is only present while the verifier runs, never to the agent)
  task.toml             new file: [verifier] timeout_sec raised to --verifier-timeout (default 3600: up to 2 x LAB_K
                        extra test gradings)
The environment (Dockerfile, data, score_key, leaderboard) is unchanged, so prepared images and score keys still match.
Build new trees in NEW directories (the default --dst is the reward variant); never rebuild a tree a run is using.
"""
import argparse, json, os, re, shutil, subprocess, sys, tomllib
from pathlib import Path

G = "/groups/gai51740/aci18914wh/msl"
REPO = Path(__file__).resolve().parents[2]
TEST_SH = """#!/usr/bin/env bash
# Accumulating lab verifier (scripts/port/make_accum_tasks.py): the task's own verifier (final predictions), then the
# test- and validation-split grades and rewards of every experiment's submitted file (grade.json "experiments").
bash /tests/test_final.sh
rc=$?
python3 -I /tests/grade_experiments.py {idarg} --jobs 4 || echo "grade_experiments failed"
exit $rc
"""


def direction_of(task_toml: dict) -> bool | None:
    """lower_is_better from task.toml [metadata] higher_is_better, or None if absent."""
    hib = (task_toml.get("metadata") or {}).get("higher_is_better")
    return None if hib is None else not bool(hib)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle/tasks")
    ap.add_argument("--dst", default=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle-accum-reward/tasks")
    ap.add_argument("--directions", default=f"{G}/base/metric_directions_dojo_v2.json",
                    help="the trainer's METRIC_DIRECTIONS; must agree with task.toml ('' = skip the check)")
    ap.add_argument("--noval-reward", type=float, default=-0.1, help="reward of a file invalid on a split")
    ap.add_argument("--verifier-timeout", type=float, default=3600.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dirs = json.loads(Path(a.directions).read_text()) if a.directions else {}
    dst.mkdir(parents=True, exist_ok=True)
    n, bad = 0, []
    for t in sorted(p for p in src.iterdir() if (p / "task.toml").is_file()):
        meta_all = tomllib.loads((t / "task.toml").read_text())
        lower = direction_of(meta_all)
        if lower is None:
            bad.append(f"{t.name}: no [metadata] higher_is_better")
            continue
        if dirs and t.name in dirs and (dirs[t.name] == "lower") != lower:
            bad.append(f"{t.name}: task.toml says lower_is_better={lower}, {a.directions} says {dirs[t.name]}")
            continue
        out = dst / t.name
        if out.exists() and a.force:
            subprocess.run(["rm", "-rf", str(out)], check=True)
        if out.exists():
            continue
        subprocess.run(["cp", "-al", str(t), str(out)], check=True)
        (out / "tests" / "test.sh").rename(out / "tests" / "test_final.sh")
        idc = (meta_all.get("metadata") or {}).get("id_column")
        (out / "tests" / "test.sh").write_text(TEST_SH.replace("{idarg}", f"--id-column '{idc}'" if idc else ""))
        (out / "tests" / "test.sh").chmod(0o755)
        shutil.copy(REPO / "src/rollout/accum_verifier/grade_experiments.py", out / "tests" / "grade_experiments.py")
        (out / "tests" / "reward.json").write_text(json.dumps(
            {"kind": "leaderboard_percentile", "lower_is_better": lower, "noval_reward": a.noval_reward}, indent=1))
        va = t / "environment" / "private_val" / "answers.csv"
        if va.is_file():
            (out / "tests" / "private_val").mkdir()
            os.link(va, out / "tests" / "private_val" / "answers.csv")
        else:
            print(f"{t.name}: no environment/private_val/answers.csv; the verifier falls back to "
                  "/workspace/private_val/answers.csv", file=sys.stderr)
        toml = (t / "task.toml").read_text()
        new, k = re.subn(r"(?ms)(^\[verifier\]\s*\ntimeout_sec\s*=\s*)[0-9.]+", rf"\g<1>{a.verifier_timeout}", toml)
        if k != 1:
            print(f"{t.name}: no [verifier] timeout_sec; left as is", file=sys.stderr)
        (out / "task.toml").unlink()
        (out / "task.toml").write_text(new)
        n += 1
    for b in bad:
        print(f"SKIPPED {b}", file=sys.stderr)
    print(f"{n} task(s) written to {dst}; {len(bad)} skipped")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
