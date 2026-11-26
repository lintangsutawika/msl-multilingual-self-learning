"""Build the prepared hpc-sandbox images for MSL tasks: one SIF per distinct set of leading RUN steps
(base image + apt/pip installs), so trials replay only their cheap task-specific steps (COPY, useradd).

    python scripts/hpcsb/build_prepared.py --tasks-dir DIR [--tasks-dir DIR ...] [--out DIR] [--list]

Run in a CPU job (qsub rt_HC): singularity build --fakeroot in node-local scratch, then copy to --out.
Output: <out>/<signature>.sif (signature = src.sandbox.hpc_sandbox_env.prepared_signature) + <out>/index.json.
"""
import argparse, json, os, shlex, shutil, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.sandbox.hpc_sandbox_env import DockerfileInfo, prepared_signature  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tasks-dir", action="append", required=True)
ap.add_argument("--out", default="/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared")
ap.add_argument("--list", action="store_true", help="only list the distinct signatures")
a = ap.parse_args()
groups: dict[str, dict] = {}
for td in a.tasks_dir:
    for t in sorted(Path(td).iterdir()):
        df = t / "environment" / "Dockerfile"
        if not df.is_file():
            continue
        info = DockerfileInfo(df)
        sig = prepared_signature(info.steps, info.image)
        if sig is None:
            continue
        g = groups.setdefault(sig[0], {"image": info.image, "steps": info.steps[:sig[1]], "tasks": []})
        g["tasks"].append(t.name)
for sig, g in groups.items():
    print(f"{sig}: FROM {g['image']}, {len(g['steps'])} RUN steps, {len(g['tasks'])} tasks (e.g. {g['tasks'][:3]})")
if a.list:
    sys.exit(0)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
scratch = Path(os.environ.get("PBS_LOCALDIR") or tempfile.gettempdir())
if len(str(scratch)) < 2 or not os.access(scratch, os.W_OK) or shutil.disk_usage(scratch).free < 20e9:
    scratch = Path(f"/dev/shm/msl-prep-{os.getpid()}")
scratch.mkdir(parents=True, exist_ok=True)
index = json.loads((out / "index.json").read_text()) if (out / "index.json").is_file() else {}
for sig, g in groups.items():
    target = out / f"{sig}.sif"
    if target.is_file():
        print(f"{sig}: exists"); continue
    lines = []
    for s in g["steps"]:
        for k, v in sorted(s.env.items()):
            lines.append(f"export {k}={shlex.quote(v)}")
        lines.append(f"mkdir -p {shlex.quote(s.workdir or '/')} && cd {shlex.quote(s.workdir or '/')}")
        lines.append(s.args)
    deffile = scratch / f"{sig}.def"
    deffile.write_text(f"Bootstrap: docker\nFrom: {g['image']}\n\n%post\nset -e\n" + "\n".join(lines) + "\n")
    built = scratch / f"{sig}.sif"
    t0 = time.time()
    r = subprocess.run(["singularity", "build", "--fakeroot", "--force", str(built), str(deffile)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"{sig}: BUILD FAILED\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"); continue
    shutil.copyfile(built, str(target) + ".tmp"); os.replace(str(target) + ".tmp", target); built.unlink()
    index[sig] = {"image": g["image"], "steps": [s.args[:200] for s in g["steps"]], "tasks": g["tasks"],
                  "built": time.strftime("%Y-%m-%d %H:%M"), "build_s": round(time.time() - t0)}
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{sig}: built in {time.time() - t0:.0f}s -> {target}")
