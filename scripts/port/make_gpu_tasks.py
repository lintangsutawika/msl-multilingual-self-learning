"""GPU-pool variant of the accumulating-lab training tasks (docs/labsel/DESIGN.md §8, mixed GPU/CPU sandboxes).

    python3 scripts/port/make_gpu_tasks.py [--src DIR] [--dst DIR] [--gpu-tasks base/gpu_tasks_dojo.json]
        [--share 4] [--cpus 5] [--memory-gb 55] [--force]

For each task of --gpu-tasks ({task: reason}), --src/<task> (the accum tree, scripts/port/make_accum_tasks.py) is
hard-link copied (cp -al) to --dst/<task>; the files that differ are written as NEW files (unlink first), so no inode
of the source tree is modified:
  environment/Dockerfile  one RUN step after the image's install steps (make_lite_tasks.TORCH_STEP: CUDA PyTorch +
                          torchvision + torchaudio, the Lite eval's GPU stack), so the prepared image
                          (scripts/hpcsb/build_prepared.py --tasks-dir <dst>, e.g. scripts/port/build_lite_image.sh)
                          has them. Every GPU task shares one prepared image (same leading RUN steps).
  instruction.md          the "- Compute:" rules line states the shared H200 as the Lite lab eval's ACCUM_RESOURCES
                          does (~141/share GB GPU memory, n_jobs=cpus); lab_runner.lab_prompt still rewrites its
                          "N CPUs" / "N GB RAM" / "N hours in total" from LAB_CPUS / LAB_MEMORY_MB / the time limit.
  task.toml               [environment] cpus / memory_mb = --cpus / --memory-gb (the dispatcher overrides them anyway).
Score keys, data, verifier (tests/: rewards per split) and metadata are the same inodes as the accum tree, so the
trainer's SPOOL_TASKS_DIR / SCORE_KEYS_DIR can stay the CPU tree. Defaults: the reward variant trees
(make_accum_tasks.py's default --dst -> ...-accum-reward-gpu).
"""
import argparse, json, re, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_lite_tasks import TORCH_STEP, put  # noqa: E402

G = "/groups/gai51740/aci18914wh/msl"
CPU_LINE = "- Compute: 4 CPUs, 16 GB RAM, no GPU, 2 hours in total."


def gpu_line(share: int, cpus: int, memory_gb: int, hours: str = "2 hours") -> str:
    return (f"- Compute: {cpus} CPUs, {memory_gb} GB RAM and one NVIDIA H200 GPU (141 GB) shared with up to {share - 1} "
            f"other experiments running at the same time on the SAME GPU: keep your GPU memory to about 1/{share} of it "
            f"(~{141 // share} GB) and your CPU use to n_jobs={cpus} (num_workers<={cpus}). PyTorch / torchvision / "
            f"torchaudio with CUDA are installed. {hours} in total.")


def render_instruction(text: str, share: int, cpus: int, memory_gb: int) -> str:
    m = re.search(r"(?m)^- Compute: \d+ CPUs?, \d+ ?GB RAM, no GPU, (\d+ hours?) in total\.$", text)
    if not m:
        raise ValueError(f"no '{CPU_LINE}' line")
    return text[:m.start()] + gpu_line(share, cpus, memory_gb, m.group(1)) + text[m.end():]


def render_toml(text: str, cpus: int, memory_gb: int) -> str:
    out, n1 = re.subn(r"(?m)^cpus = .*$", f"cpus = {cpus}", text, count=1)
    out, n2 = re.subn(r"(?m)^memory_mb = .*$", f"memory_mb = {memory_gb * 1024}", out, count=1)
    if (n1, n2) != (1, 1):
        raise ValueError("task.toml: no [environment] cpus / memory_mb")
    return out


def render_dockerfile(text: str) -> str:
    anchor = "\nWORKDIR /workspace\n"
    if text.count(anchor) != 1:
        raise ValueError("Dockerfile: no single 'WORKDIR /workspace' after the install steps")
    return text.replace(anchor, f"\n{TORCH_STEP}{anchor}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle-accum-reward/tasks")
    ap.add_argument("--dst", default=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle-accum-reward-gpu/tasks")
    ap.add_argument("--gpu-tasks", default=f"{G}/base/gpu_tasks_dojo.json")
    ap.add_argument("--share", type=int, default=4, help="experiments per GPU (LAB_GPU_SHARE)")
    ap.add_argument("--cpus", type=int, default=5, help="CPUs per GPU sandbox (LAB_GPU_CPUS)")
    ap.add_argument("--memory-gb", type=int, default=55, help="RAM per GPU sandbox (LAB_GPU_MEMORY_MB / 1024)")
    ap.add_argument("--force", action="store_true", help="rebuild tasks that exist")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    tasks = sorted(k for k in json.loads(Path(a.gpu_tasks).read_text()) if not k.startswith("_"))
    missing = [t for t in tasks if not (src / t / "task.toml").is_file()]
    if missing:
        sys.exit(f"not in {src}: {missing}")
    params = {"src": str(src), "share": a.share, "cpus": a.cpus, "memory_gb": a.memory_gb, "torch_step": TORCH_STEP}
    vj = dst.parent / "variant.json"
    if vj.is_file() and json.loads(vj.read_text()).get("params") != params and not a.force:
        sys.exit(f"{dst} was built with other parameters; pass --force to rebuild it")
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for t in tasks:
        s, d = src / t, dst / t
        if d.exists() and a.force:
            subprocess.run(["rm", "-rf", str(d)], check=True)
        if d.exists():
            continue
        subprocess.run(["cp", "-al", str(s), str(d)], check=True)
        put(d / "environment" / "Dockerfile", render_dockerfile((s / "environment" / "Dockerfile").read_text()))
        put(d / "instruction.md", render_instruction((s / "instruction.md").read_text(), a.share, a.cpus, a.memory_gb))
        put(d / "task.toml", render_toml((s / "task.toml").read_text(), a.cpus, a.memory_gb))
        n += 1
    vj.write_text(json.dumps({"params": params, "tasks": tasks}, indent=1))
    print(f"{n} task(s) written to {dst} ({len(tasks)} listed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
