"""Survey a Harbor task set (tbs-harder-1) for MSL sandbox compatibility, without reading answers.

    python scripts/opcd/task_survey.py [--root DIR] [--index FILE] [--out FILE.json]

Per task: domain, task.toml fields (schema, timeouts, cpus/mem/gpus, network, verifier mode, users, artifacts),
the agent and verifier Dockerfiles' FROM and instructions (and whether hpc_sandbox_env can replay them), whether
an oracle (solution/solve.sh) ships, the reward file the grader writes (reward.json / reward.txt, from a grep of
the grader's source), and the index's calibration fields. Prints aggregate tables; --out keeps the per-task rows.
Never prints instruction text, truth files, solutions or grader internals.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
try:
    from src.sandbox.hpc_sandbox_env import DockerfileInfo, UnsupportedStep, copy_plan  # noqa: E402
except Exception:  # noqa: BLE001 - survey still runs without it
    DockerfileInfo = None

D = "/groups/gai51740/aci18914wh/msl/data/science-rl"
REPLAYABLE = {"RUN", "COPY", "ADD"}


def dockerfile(path: Path) -> dict:
    if not path.is_file():
        return {"present": False}
    text = path.read_text(errors="replace")
    froms = re.findall(r"^\s*FROM\s+(\S+)", text, re.M | re.I)
    ins = collections.Counter(m.upper() for m in re.findall(r"^\s*([A-Za-z]+)\s", text, re.M))
    out = {"present": True, "from": froms[-1] if froms else None, "stages": len(froms), "instructions": dict(ins),
           "gpu_hint": bool(re.search(r"cuda|nvidia|torch.*cu1", text, re.I)), "replay_problem": None,
           "pip_lines": len(re.findall(r"pip3? install", text)), "apt": "apt-get install" in text}
    if DockerfileInfo is not None:
        info = DockerfileInfo(path)
        for s in info.steps:
            if s.ins not in REPLAYABLE:
                out["replay_problem"] = f"{s.ins} not replayable"
                break
            if s.ins in ("COPY", "ADD"):
                try:
                    copy_plan(s.args, path.parent, s.workdir)
                except UnsupportedStep as exc:
                    out["replay_problem"] = str(exc)[:120]
                    break
    return out


def reward_kind(tests: Path) -> str:
    kinds = set()
    for f in list(tests.rglob("*.py")) + list(tests.rglob("*.sh")):
        try:
            t = f.read_text(errors="replace")
        except OSError:
            continue
        if "reward.json" in t:
            kinds.add("json")
        if "reward.txt" in t:
            kinds.add("txt")
    return "+".join(sorted(kinds)) or "none"


def survey(task: Path) -> dict:
    cfg = tomllib.loads((task / "task.toml").read_text())
    env, ver, ag = cfg.get("environment", {}), cfg.get("verifier", {}), cfg.get("agent", {})
    venv = ver.get("environment", {}) or {}
    tests = task / "tests"
    files_mb = sum(f.stat().st_size for f in (task / "environment").rglob("*") if f.is_file()) / 1e6
    return {
        "task": task.name, "schema": cfg.get("schema_version") or cfg.get("version"),
        "agent_timeout": ag.get("timeout_sec"), "agent_user": ag.get("user"),
        "verifier_timeout": ver.get("timeout_sec"), "verifier_mode": ver.get("environment_mode"),
        "verifier_user": ver.get("user"), "build_timeout": env.get("build_timeout_sec"),
        "cpus": env.get("cpus"), "mem_mb": env.get("memory_mb"), "gpus": env.get("gpus") or 0,
        "storage_mb": env.get("storage_mb"), "network": env.get("network_mode") or env.get("allow_internet"),
        "docker_image": env.get("docker_image"), "v_cpus": venv.get("cpus"), "v_mem_mb": venv.get("memory_mb"),
        "v_gpus": venv.get("gpus") or 0, "v_network": venv.get("network_mode"),
        "artifacts": cfg.get("artifacts") or [], "env_files_mb": round(files_mb, 2),
        "agent_df": dockerfile(task / "environment" / "Dockerfile"), "verifier_df": dockerfile(tests / "Dockerfile"),
        "oracle": (task / "solution" / "solve.sh").is_file(), "reward": reward_kind(tests),
        "public_dev_labels": any(re.search(r"(truth|expected|answer|label|reference)", f.name, re.I)
                                 for f in (task / "environment" / "files").rglob("*") if f.is_file()),
        "public_examples_dir": (task / "environment" / "files" / "examples").is_dir(),
        "rerun_heldout": bool(re.search(r"re-?run|held-?out|hidden", (task / "instruction.md").read_text(errors="replace"), re.I))
                         if (task / "instruction.md").is_file() else None,
        "grader_harness": (tests / "trusted" / "submission_harness.py").is_file(),
        "runtime_namespaces": (json.loads((tests / "runtime.json").read_text()).get("namespaces")
                               if (tests / "runtime.json").is_file() else None),
    }


def table(title: str, counter: collections.Counter, n: int = 12) -> None:
    print(f"\n## {title}")
    for k, v in counter.most_common(n):
        print(f"  {v:4d}  {k}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=f"{D}/tasks/tbs-harder-1")
    ap.add_argument("--index", default=f"{D}/data/tbs-harder-1.jsonl")
    ap.add_argument("--out")
    a = ap.parse_args()
    index = {}
    for line in Path(a.index).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            index[r["task_id"]] = {k: r.get(k) for k in ("domain", "calibration_model", "calibration_trials",
                                                          "calibration_passes", "calibration_failures", "source_url")}
    rows = []
    for t in sorted(Path(a.root).iterdir()):
        if (t / "task.toml").is_file():
            row = survey(t)
            row.update(index.get(t.name, {"domain": None}))
            rows.append(row)
    print(f"# {len(rows)} tasks under {a.root} ({len(index)} in the index)")
    C = collections.Counter
    keys = ["domain", "schema", "agent_timeout", "verifier_timeout", "verifier_mode", "agent_user", "verifier_user",
            "cpus", "mem_mb", "gpus", "network", "v_network", "v_cpus", "v_mem_mb", "v_gpus", "oracle", "reward",
            "runtime_namespaces", "docker_image", "build_timeout",
            "public_dev_labels", "public_examples_dir", "rerun_heldout", "grader_harness"]
    for k in keys:
        table(k, C(str(r.get(k)) for r in rows))
    table("agent FROM", C(r["agent_df"].get("from") for r in rows))
    table("verifier FROM", C(r["verifier_df"].get("from") for r in rows))
    table("agent Dockerfile instructions", C(k for r in rows for k in r["agent_df"].get("instructions", {})))
    table("verifier Dockerfile instructions", C(k for r in rows for k in r["verifier_df"].get("instructions", {})))
    table("agent replay problem", C(str(r["agent_df"].get("replay_problem")) for r in rows))
    table("verifier replay problem", C(str(r["verifier_df"].get("replay_problem")) for r in rows))
    table("agent multi-stage", C(r["agent_df"].get("stages") for r in rows))
    table("gpu hint in Dockerfiles", C((r["agent_df"].get("gpu_hint"), r["verifier_df"].get("gpu_hint")) for r in rows))
    table("artifacts", C(len(r["artifacts"]) for r in rows))
    sizes = sorted(r["env_files_mb"] for r in rows)
    print(f"\n## environment/ size MB: median {sizes[len(sizes)//2]}, p90 {sizes[int(len(sizes)*.9)]}, max {sizes[-1]}")
    # calibration per domain
    print("\n## calibration (passes of 5 per task) by domain")
    by = collections.defaultdict(list)
    for r in rows:
        if r.get("calibration_trials"):
            by[r["domain"]].append(r["calibration_passes"] / r["calibration_trials"])
    for dom, v in sorted(by.items()):
        hist = C(round(x * 5) for x in v)
        print(f"  {dom:24s} n={len(v):3d} mean pass@1={sum(v)/len(v):.3f}  passes-of-5 hist "
              + " ".join(f"{k}:{hist.get(k, 0)}" for k in range(6)))
    allv = [x for v in by.values() for x in v]
    print(f"  {'ALL':24s} n={len(allv):3d} mean pass@1={sum(allv)/max(len(allv),1):.3f}")
    print("\n## calibration model:", C(str(r.get("calibration_model")) for r in rows).most_common(3))
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
        print(f"\nrows -> {a.out}")


if __name__ == "__main__":
    main()
