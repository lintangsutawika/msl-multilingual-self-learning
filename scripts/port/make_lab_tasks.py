"""Lab-eval copy of the MLE-bench split suite (73 tasks: low 20, medium 38, high 15) + its metric directions.

    python3 scripts/port/make_lab_tasks.py [--src DIR] [--dst DIR] [--oracle DIR] [--force]

The shared task tree (--src, default /groups/.../msl/data/mlebench-tasks/mlebench-{low,medium,high}-split) stays
untouched. Each task is hard-link copied (cp -al: no data duplicated) to --dst/mlebench-<tier>-split/<task>, and only
environment/startup.sh is replaced (a new file, so the original's inode is not modified):

  * public data: the original copied /workspace/public (the read-only bind mount of task.toml metadata.public_data,
    up to 420 GB) into mlebench's registry dir (/root/.cache/mle-bench/.../prepared/public) with shutil.copytree. Here
    that dir becomes a symlink to /workspace/public, so the data is read in place (sandboxes stay at 16 GB). Grading
    does not need it: mlebench grade only checks the private dir (is_dataset_prepared(grading_only=True)), and
    `validate` grades on the client host (validate_host.py).
  * the original's Python heredoc is quoted (<<'PY'), so it looked up the literal competition "$COMPETITION", raised,
    and `set -e` ended startup.sh there (no copy, no in-sandbox validate server). The competition is now passed as
    argv[1].

Also written: --dst/all/<task> -> ../mlebench-<tier>-split/<task> (one flat dir for the dispatcher's --tasks-dir),
--dst/tiers.json {task: tier}, --dst/metric_directions.json {task: "lower"|"higher"} (LAB_DIRECTIONS): from the
oracle smoke's grade.json is_lower_better (--oracle), else from the leaderboard order (best entries first).
"""
import argparse, csv, glob, json, os, subprocess, sys
from pathlib import Path

G = "/groups/gai51740/aci18914wh/msl"
OLD = """if pathlib.Path('/workspace/public').exists():
    pub.mkdir(parents=True, exist_ok=True)
    shutil.copytree('/workspace/public', pub, dirs_exist_ok=True)
"""
NEW = """if pathlib.Path('/workspace/public').exists():
    # MSL lab eval: read the public data in place (read-only bind mount, up to 420 GB); never copy it.
    pub.parent.mkdir(parents=True, exist_ok=True)
    if pub.is_symlink():
        pub.unlink()
    if not pub.exists():
        pub.symlink_to('/workspace/public', target_is_directory=True)
"""
HEREDOC_OLD = 'python3 - <<\'PY\'\nfrom mlebench.registry import registry\nimport shutil, pathlib\ncomp = registry.get_competition("$COMPETITION")\n'
HEREDOC_NEW = 'python3 - "$COMPETITION" <<\'PY\'\nfrom mlebench.registry import registry\nimport shutil, pathlib, sys\ncomp = registry.get_competition(sys.argv[1])\n'


def patch_startup(text: str) -> str:
    for old, new in ((OLD, NEW), (HEREDOC_OLD, HEREDOC_NEW)):
        if text.count(old) != 1:
            raise ValueError(f"startup.sh: expected exactly one {old.splitlines()[0]!r} block")
        text = text.replace(old, new)
    return text.replace("placing baked data for $COMPETITION (no Kaggle)",
                        "placing data for $COMPETITION (public: symlink to the /workspace/public mount, no copy)")


def direction(task_dir: Path, oracle: Path) -> tuple[str, str]:
    for g in glob.glob(f"{oracle}/oracle-{task_dir.name}/*/verifier/grade.json"):
        lo = json.load(open(g)).get("is_lower_better")
        if lo is not None:
            return ("lower" if lo else "higher"), "oracle grade.json"
    rows = list(csv.DictReader(open(task_dir / "environment" / "leaderboard.csv")))
    sc = [float(r["score"]) for r in rows if r.get("score") not in (None, "")]
    k = max(1, len(sc) // 10)
    return ("lower" if sum(sc[:k]) / k < sum(sc[-k:]) / k else "higher"), "leaderboard order"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{G}/data/mlebench-tasks")
    ap.add_argument("--dst", default=f"{G}/data/mlebench-tasks-lab")
    ap.add_argument("--oracle", default=f"{G}/runs/oracle-suite/full1/jobs")
    ap.add_argument("--force", action="store_true", help="re-copy tasks that already exist in --dst")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    os.umask(0o027)
    (dst / "all").mkdir(parents=True, exist_ok=True)
    tiers, dirs, how = {}, {}, {}
    for tier in ("low", "medium", "high"):
        sd, dd = src / f"mlebench-{tier}-split", dst / f"mlebench-{tier}-split"
        dd.mkdir(parents=True, exist_ok=True)
        for t in sorted(p for p in sd.iterdir() if (p / "task.toml").is_file()):
            out = dd / t.name
            if out.exists() and a.force:
                subprocess.run(["rm", "-rf", str(out)], check=True)
            if not out.exists():
                subprocess.run(["cp", "-al", str(t), str(out)], check=True)
                st = out / "environment" / "startup.sh"
                text = patch_startup((t / "environment" / "startup.sh").read_text())
                st.unlink()  # break the hard link: the shared original stays as it was
                st.write_text(text)
                st.chmod(0o755)
            link = dst / "all" / t.name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(f"../mlebench-{tier}-split/{t.name}")
            tiers[t.name] = tier
            dirs[t.name], how[t.name] = direction(t, Path(a.oracle))
    (dst / "tiers.json").write_text(json.dumps(tiers, indent=1) + "\n")
    (dst / "metric_directions.json").write_text(json.dumps(dirs, indent=1, sort_keys=True) + "\n")
    n = {x: sum(v == x for v in tiers.values()) for x in ("low", "medium", "high")}
    print(f"{len(tiers)} tasks {n} -> {dst}")
    for t, h in how.items():
        if h != "oracle grade.json":
            print(f"  {t}: direction {dirs[t]} from the {h}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
