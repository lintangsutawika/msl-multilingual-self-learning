"""MLE-bench Lite task variant for MLExpert-style single-agent evals (scripts/port/eval_lite.sh).

    python3 scripts/port/make_lite_tasks.py [--validate off|on] [--agent-hours 12] [--max-steps 3000]
        [--cmd-minutes 30] [--cpus 20] [--memory-gb 220] [--gpu-stack torch|none] [--rules default|own-work]
        [--dst DIR] [--force]
        [--lab-format [--parallel 4] [--selector] | --lab-phase]   (lab-format = eval_lite_lab.sh; lab-phase = legacy)

Source: the low tier (MLE-bench Lite; 20 of its 22 competitions) of the fixed lab task tree
/groups/.../msl/data/mlebench-tasks-lab (tiers.json), which stays untouched. Each task is hard-link copied
(cp -al) to <dst>/<task>, and the files that differ are written as NEW files (unlink first), so no inode of the
source is modified:

  * task.toml: [agent] timeout_sec = agent hours (harbor kills the agent then and grades what is there);
    [environment] cpus / memory_mb (the hpc-sandbox memory watchdog enforces memory_mb; CPUs are pinned by the GPU
    fleet host, harnessforge.sandboxhost.gpu). --validate off (MLExpert: no validation oracle): public_data = MLE-bench's
    own prepared/public (the full training set; the lab tree's valsplit/public has validation rows carved out of
    train) and no val_answers, so no host grader starts and `validate` has nothing to talk to.
  * instruction.md: the task description up to "# Workflow" is kept; Workflow / Rules are replaced by a single-agent
    text with the hardware, time and step limits (--validate on keeps the validate workflow, see VAL_WORKFLOW).
  * tests/private_val: dropped with --validate off (test.sh then reports val_score null).
  * environment/Dockerfile: --gpu-stack torch adds one RUN step after the image's install steps (CUDA PyTorch +
    torchvision + torchaudio), so the prepared image (scripts/hpcsb/build_prepared.py --tasks-dir <dst>) has them.
    The validate binary stays in the image; the eval agent (src.rollout.openhands_agent:LiteOpenHandsSDK) removes it
    when LITE_VALIDATE=0.

  * --rules own-work (variant name suffix -ownwork; scripts/port/eval_lite_cc.sh): the Rules bullet on the hidden
    answers (--validate off: "The test labels are hidden ..."; on: "**Never read or use the hidden answers** ...")
    becomes OWN_WORK_RULE: no outside solutions / predictions / labels, no hand-labelling.

Grading is unchanged (tests/test.sh): /workspace/predictions.csv on MLE-bench's private test answers -> score,
medal, above_median, valid_submission in verifier/grade.json.

--lab-format --selector (labsel evals, docs/labsel/DESIGN.md; variant name suffix "-sel"): the lab's final answer
/workspace/predictions.csv is the selector's nominee, and the best-validation pick is written to
/workspace/predictions_bestval.csv. tests/test.sh -> tests/test_final.sh (the original verifier, unchanged); the new
tests/test.sh grades the best-validation pick first with the same verifier (the file swapped in as predictions.csv for
that run, then put back), then the final answer, and adds the first grade to grade.json as "bestval" (same fields:
score, valid_submission, medal, above_median, ...). Without predictions_bestval.csv, "bestval" is null.
"""
import argparse, json, os, re, shutil, subprocess, sys
from pathlib import Path

G = "/groups/gai51740/aci18914wh/msl"
SRC = f"{G}/data/mlebench-tasks-lab"

# PyPI's default Linux wheels (CUDA 13.2 build for torch 2.15; the H200 nodes' driver 610.57 supports it)
TORCH_STEP = "RUN pip install --no-cache-dir torch==2.15.0 torchvision torchaudio"

RESOURCES = """# Resources and limits

- Hardware: one NVIDIA H200 GPU (141 GB) for you alone, {cpus} CPU cores and {mem} GB of RAM.
- Software: Python 3.12 with pandas, numpy, scipy and scikit-learn{torch}.
  Install anything else with `pip install <package>` (internet access is available).
- Time: {hours} of wall-clock time and at most {steps} agent steps (tool calls) for the whole run. The run then stops
  and `/workspace/predictions.csv` is graded as it is, so plan your time and keep a valid submission in place.
- A single command blocks for at most {cmd} minutes. Run longer jobs in the background
  (e.g. `nohup python train.py > train.log 2>&1 &`) and check on them (`tail train.log`, `nvidia-smi`).
"""

NOVAL_WORKFLOW = """# Workflow

1. The competition data is at `/workspace/public/` (read-only): the labeled training data, the unlabeled test
   inputs you must predict, and the sample submission (the exact submission format, one row per test id).
   Use only these files; unpack archives into a working directory of your own (e.g. `/workspace/work/`).
2. Train an ML model on the training data to optimize the competition metric. There is no scoring service and no
   leaderboard: to estimate how good a model is, hold out part of the training data as your own validation set
   (or cross-validate) and compute the metric yourself.
3. Predict **every** test id and write the predictions in the format of the sample submission (same columns, order
   and headers) to `/workspace/predictions.csv`. This exact file is graded at the end of the run against the
   hidden test labels; a missing or malformed file scores nothing.
4. Write a valid `/workspace/predictions.csv` early, then keep improving it: whatever that file holds when the run
   ends is your submission.

{resources}
# Rules
- The test labels are hidden and not in this environment; do not try to obtain them. Use only `/workspace/public/`.
- Only `/workspace/predictions.csv` is graded.
"""

LAB_RESOURCES = """# Resources

- Hardware: one NVIDIA H200 GPU (141 GB), {cpus} CPU cores and {mem} GB of RAM for this whole lab round. The other
  experiments of your phase run at the same time on the same machine and the SAME GPU: keep your GPU memory to about
  a quarter of it (~35 GB) and your CPU use to about a quarter of the cores (e.g. n_jobs=5, num_workers<=4).
- Software: Python 3.12 with pandas, numpy, scipy and scikit-learn{torch}.
  Install anything else with `pip install <package>` (internet access is available).
- At most {steps} agent steps (tool calls) per experiment.
"""

ACCUM_RESOURCES = """# Resources

- Hardware: one NVIDIA H200 GPU (141 GB), {cpus} CPU cores and {mem} GB of RAM, shared by the lab's experiments: up to
  {parallel} run at the same time on this machine and the SAME GPU. Keep your GPU memory to about 1/{parallel} of it
  (~{gpu_gb} GB) and your CPU use to about 1/{parallel} of the cores (e.g. n_jobs={threads}, num_workers<={threads}).
- Software: Python 3.12 with pandas, numpy, scipy and scikit-learn{torch}.
  Install anything else with `pip install <package>` (internet access is available).
- At most {steps} agent steps (tool calls) per experiment.
"""

NOVAL_HIDDEN_RULE = ("- The test labels are hidden and not in this environment; do not try to obtain them. "
                     "Use only `/workspace/public/`.\n")
OWN_WORK_RULE = ("- Do not look up or use other people's solutions, predictions or labels for this competition (e.g. from "
                 "the internet), and do not hand-label data; use only `/workspace/public/` (installing packages is "
                 "fine).\n")


def own_work_rules(text: str) -> str:
    """Replace the hidden-answers Rules bullet (one line in --validate off, multi-line in --validate on)."""
    if text.count(NOVAL_HIDDEN_RULE) == 1:
        return text.replace(NOVAL_HIDDEN_RULE, OWN_WORK_RULE)
    out, n = re.subn(r"^- \*\*Never read or use the hidden answers\*\*.*?(?=^- |^#|\Z)", OWN_WORK_RULE, text,
                     count=1, flags=re.M | re.S)
    if n != 1:
        raise ValueError("instruction.md: no hidden-answers rule to replace")
    return out


VAL_WORKFLOW_NOTE = """
{resources}"""


def render_instruction(text: str, a) -> str:
    i = text.rfind("\n# Workflow\n")
    if i < 0:
        raise ValueError("instruction.md: no '# Workflow' section")
    hours = f"{a.agent_hours:g} hours" if a.agent_hours >= 1 else f"{a.agent_hours * 60:g} minutes"
    res = RESOURCES.format(cpus=a.cpus, mem=a.memory_gb, hours=hours, steps=f"{a.max_steps:,}", cmd=a.cmd_minutes,
                           torch=(", and PyTorch / torchvision / torchaudio with CUDA (they use the GPU)"
                                  if a.gpu_stack == "torch" else
                                  "; `pip install torch torchvision` installs CUDA builds that use the GPU"))
    if a.accum:
        res = ACCUM_RESOURCES.format(cpus=a.cpus, mem=a.memory_gb, steps=a.max_steps, parallel=a.parallel,
                                     gpu_gb=141 // a.parallel, threads=max(1, a.cpus // a.parallel),
                                     torch=(", and PyTorch / torchvision / torchaudio with CUDA (they use the GPU)"
                                            if a.gpu_stack == "torch" else ""))
    elif a.lab:
        res = LAB_RESOURCES.format(cpus=a.cpus, mem=a.memory_gb, steps=a.max_steps,
                                   torch=(", and PyTorch / torchvision / torchaudio with CUDA (they use the GPU)"
                                          if a.gpu_stack == "torch" else ""))
    if a.validate == "off":
        out = text[:i + 1] + NOVAL_WORKFLOW.format(resources=res)
        return own_work_rules(out) if a.rules == "own-work" else out
    tail = text[i + 1:]
    tail = tail.replace("`pip install --user <package>` (you run as the unprivileged user `agent`; CPU-only environment, "
                        "no GPU in the default setup)", "`pip install <package>`")
    j = tail.find("\n# Rules")
    out = text[:i + 1] + tail[:j + 1] + VAL_WORKFLOW_NOTE.format(resources=res) + tail[j:]
    return own_work_rules(out) if a.rules == "own-work" else out


def render_toml(text: str, a, task: str) -> str:
    def sub(pat, new, s, count=1):
        out, n = re.subn(pat, new, s, count=count, flags=re.M)
        if n != count:
            raise ValueError(f"{task}/task.toml: {pat!r} matched {n} times")
        return out
    sect = {}
    for name in ("agent", "environment"):
        m = re.search(rf"^\[{name}\]\n(.*?)(?=^\[|\Z)", text, flags=re.M | re.S)
        if not m:
            raise ValueError(f"{task}/task.toml: no [{name}]")
        sect[name] = m
    agent = sub(r"^timeout_sec = .*$", f"timeout_sec = {a.agent_hours * 3600:.1f}", sect["agent"].group(0))
    env = sect["environment"].group(0)
    env = sub(r"^cpus = .*$", f"cpus = {a.cpus}", env)
    env = sub(r"^memory_mb = .*$", f"memory_mb = {a.memory_gb * 1024}", env)
    env = sub(r"^storage_mb = .*$", f"storage_mb = {a.storage_gb * 1024}", env)
    text = text.replace(sect["agent"].group(0), agent).replace(sect["environment"].group(0), env)
    if a.validate == "off":
        m = re.search(r'^public_data = "([^"]+)/valsplit/public"', text, flags=re.M)
        if not m:
            raise ValueError(f"{task}/task.toml: no valsplit public_data")
        prepared = f"{m.group(1)}/prepared/public"
        if not Path(prepared).is_dir():
            raise ValueError(f"{task}: no MLE-bench prepared data at {prepared}")
        text = sub(r'^public_data = .*$', f'public_data = "{prepared}"  # bind-mount at /workspace/public '
                   '(MLE-bench prepared/public: full training set, no validation split)', text)
        text = sub(r'^val_answers = .*\n', "", text)
    return text


# labsel (--selector): grade predictions_bestval.csv too (grade.json "bestval"); the original verifier is test_final.sh.
SEL_TEST_SH = r"""#!/usr/bin/env bash
# labsel verifier (scripts/port/make_lite_tasks.py --lab-format --selector): grade the best-validation pick
# (/workspace/predictions_bestval.csv) with the task's own verifier (tests/test_final.sh), then the final answer
# (/workspace/predictions.csv, the selector's nominee); the first grade goes into grade.json as "bestval".
set -uo pipefail
export PATH=/usr/local/bin:$PATH  # the image's Python, as test_final.sh
OUT=/logs/verifier
mkdir -p "$OUT"
SAVE=$(mktemp -d)
SAME=0  # the selector nominated the best-validation pick (or none): grade once, copy the grade
[ -f /workspace/predictions_bestval.csv ] && [ -f /workspace/predictions.csv ] && \
  cmp -s /workspace/predictions_bestval.csv /workspace/predictions.csv && SAME=1
if [ -f /workspace/predictions_bestval.csv ] && [ "$SAME" = 0 ]; then
  [ -f /workspace/predictions.csv ] && mv /workspace/predictions.csv "$SAVE/final.csv"
  cp /workspace/predictions_bestval.csv /workspace/predictions.csv
  bash /tests/test_final.sh > "$SAVE/bestval.log" 2>&1 || true
  [ -f "$OUT/grade.json" ] && cp "$OUT/grade.json" "$SAVE/bestval_grade.json"
  [ -f "$OUT/predictions.csv.gz" ] && mv "$OUT/predictions.csv.gz" "$OUT/predictions_bestval.csv.gz"
  rm -f /workspace/predictions.csv "$OUT/grade.json" "$OUT/reward.txt" "$OUT/status.txt"
  [ -f "$SAVE/final.csv" ] && mv "$SAVE/final.csv" /workspace/predictions.csv
fi
bash /tests/test_final.sh
rc=$?
[ "$SAME" = 1 ] && [ -f "$OUT/grade.json" ] && cp "$OUT/grade.json" "$SAVE/bestval_grade.json"
python3 - "$OUT/grade.json" "$SAVE/bestval_grade.json" <<'PY'
import json, os, sys
g = json.load(open(sys.argv[1])) if os.path.isfile(sys.argv[1]) else {}
b = json.load(open(sys.argv[2])) if os.path.isfile(sys.argv[2]) else None
g["bestval"] = b
json.dump(g, open(sys.argv[1], "w"), indent=1)
print("bestval: score=%s medal=%s" % ((b or {}).get("score"), (b or {}).get("medal")))
PY
rm -rf "$SAVE"
exit $rc
"""


def put(path: Path, text: str) -> None:
    path.unlink(missing_ok=True)  # a hard link to the source: never write through it
    path.write_text(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dst", help="default <src>/../mlebench-tasks-lite/<validate>-<hours>h[-torch]")
    ap.add_argument("--validate", choices=("off", "on"), default="off")
    ap.add_argument("--agent-hours", type=float, default=12.0)
    ap.add_argument("--max-steps", type=int, default=3000, help="shown in the instruction (MAX_ITERATIONS)")
    ap.add_argument("--cmd-minutes", type=int, default=30, help="shown in the instruction (TERMINAL_MAX_TIMEOUT / 60)")
    ap.add_argument("--cpus", type=int, default=20)
    ap.add_argument("--memory-gb", type=int, default=220)
    ap.add_argument("--storage-gb", type=int, default=500)
    ap.add_argument("--gpu-stack", choices=("torch", "none"), default="torch")
    ap.add_argument("--tier", default="low")
    ap.add_argument("--rules", choices=("default", "own-work"), default="default",
                    help="own-work: the hidden-answers rule becomes OWN_WORK_RULE (no outside solutions/labels)")
    ap.add_argument("--lab-phase", "--lab", dest="lab", action="store_true", help="LEGACY lab3 phase-format variant "
                    "(scripts/port/eval_lite_lab_phase.sh; --lab is the old spelling): validate on; "
                    "Resources section for parallel experiments sharing the GPU; --max-steps = per experiment")
    ap.add_argument("--lab-format", "--accum", dest="accum", action="store_true",
                    help="lab-format variant (scripts/port/eval_lite_lab.sh; --accum is the old spelling): like "
                    "--lab-phase, with a Resources section for --parallel concurrent experiments of a continuous lab. "
                    "Variant dirs keep their old prefix \"accum-\" (stable names, prepared images and existing evals)")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--selector", action="store_true", help="labsel (with --lab-format): also grade "
                    "/workspace/predictions_bestval.csv into grade.json \"bestval\" (variant suffix -sel)")
    ap.add_argument("--force", action="store_true", help="rebuild an existing variant")
    a = ap.parse_args()
    if a.accum:
        a.lab = True
    if a.lab:
        a.validate = "on"
    if a.selector and not a.accum:
        sys.exit("--selector needs --lab-format")
    src = Path(a.src)
    name = (("accum-" if a.accum else "lab-" if a.lab else "") + f"{'noval' if a.validate == 'off' else 'val'}-{a.agent_hours:g}h{'-torch' if a.gpu_stack == 'torch' else ''}"
            + (f"-{a.max_steps}steps" if a.max_steps != (375 if a.lab else 3000) else "") + (f"-cmd{a.cmd_minutes}m" if a.cmd_minutes != 30 else "")
            + (f"-{a.cpus}cpu-{a.memory_gb}gb" if (a.cpus, a.memory_gb) != (20, 220) else "")
            + (f"-par{a.parallel}" if a.accum and a.parallel != 4 else "")
            + ("-sel" if a.selector else "") + ("-ownwork" if a.rules == "own-work" else ""))
    dst = Path(a.dst or src.parent / "mlebench-tasks-lite" / name)
    tiers = json.load(open(src / "tiers.json"))
    tasks = sorted(t for t, tier in tiers.items() if tier == a.tier)
    params = {k: v for k, v in vars(a).items() if k not in ("force", "dst") and not (k == "selector" and not v)
              and not (k == "rules" and v == "default")}
    if (dst / "variant.json").is_file() and not a.force:
        old = json.load(open(dst / "variant.json"))
        if old.get("params") == params and all((dst / t / "task.toml").is_file() for t in tasks):
            print(dst)
            return 0
        sys.exit(f"{dst} exists with other parameters or is incomplete; pass --force to rebuild it")
    os.umask(0o027)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for t in tasks:
        s = (src / "all" / t).resolve()
        d = dst / t
        subprocess.run(["cp", "-al", str(s), str(d)], check=True)
        put(d / "task.toml", render_toml((s / "task.toml").read_text(), a, t))
        put(d / "instruction.md", render_instruction((s / "instruction.md").read_text(), a))
        if a.validate == "off" and (d / "tests" / "private_val").exists():
            shutil.rmtree(d / "tests" / "private_val")
        if a.selector:
            ts = d / "tests" / "test.sh"
            if 'SUBMISSION="/workspace/predictions.csv"' not in ts.read_text():
                raise ValueError(f"{t}/tests/test.sh does not grade /workspace/predictions.csv")
            (d / "tests" / "test_final.sh").unlink(missing_ok=True)
            os.link(ts, d / "tests" / "test_final.sh")  # the original verifier, unchanged (same inode as the source)
            put(ts, SEL_TEST_SH)
            ts.chmod(0o755)
        if a.gpu_stack == "torch":
            df = (s / "environment" / "Dockerfile").read_text()
            anchor = "\nWORKDIR /workspace\n"
            if df.count(anchor) != 1:
                raise ValueError(f"{t}/Dockerfile: no single 'WORKDIR /workspace' after the install steps")
            put(d / "environment" / "Dockerfile", df.replace(anchor, f"\n{TORCH_STEP}{anchor}"))
    json.dump({"params": params, "tasks": tasks, "src": str(src)}, open(dst / "variant.json", "w"), indent=1)
    shutil.copy(src / "metric_directions.json", dst / "metric_directions.json")
    print(dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
