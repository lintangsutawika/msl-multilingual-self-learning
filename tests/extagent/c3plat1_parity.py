"""Stage 0(b) on a real run: the trainer's output from the spool vs from the same calls as external-agent trajectories.

    python tests/extagent/c3plat1_parity.py [--run /groups/.../runs/rollout-c3plat1] [--out OUT.json]

Converts every spool file of the run (read only) into an ATIF conversation trajectory (src/lab_credit/trials.py
to_trajectory) in a temp tree that mirrors the run's trial dirs (result.json, verifier/, agent/trajectory.json
symlinked), then runs the lab credit layer twice with the same configuration -- source "spool" on the run, source
"trials" on the converted tree -- and checks, at several (step, now) polls:
  - the per-segment facts of every episode (first call id, calls, [first id, aligned, seq len, min version]);
  - the eligible list: (first call id, length, advantage), in order;
  - the datums: SpoolWorkflow vs TrialWorkflow claims (dict form, experiment loss norm off), byte-equal JSON.
Prints a summary (no answers, no keys); exit 1 on any difference. State goes to a temp dir, never the run dir.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
G = "/groups/gai51740/aci18914wh/msl"

ap = argparse.ArgumentParser()
ap.add_argument("--run", default=f"{G}/runs/rollout-c3plat1")
ap.add_argument("--out", default="")
ap.add_argument("--tasks", default=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle/tasks")
ap.add_argument("--directions", default=f"{G}/base/metric_directions_dojo_v2.json")
a = ap.parse_args()
run = Path(a.run)
tmp = Path(tempfile.mkdtemp(prefix="extparity_", dir=os.environ.get("TMPDIR") or "/tmp"))

from src.lab_credit.spool import read_calls  # noqa: E402
from src.lab_credit.trials import to_trajectory  # noqa: E402

# --- convert ---------------------------------------------------------------------------------------------------------
t0 = time.time()
conv = tmp / "trials"
n_files = n_calls = 0
for f in sorted((run / "spool").glob("*.jsonl")):
    trial = f.stem
    src_dirs = sorted(p for p in (run / "trials" / trial).glob("*") if p.is_dir())
    hdir = src_dirs[0].name if src_dirs else "x"
    dst = conv / trial / hdir
    (dst / "agent" / "trajectories").mkdir(parents=True, exist_ok=True)
    if src_dirs:
        s = src_dirs[0]
        for name in ("result.json", "verifier", "infra_failure.json"):
            if (s / name).exists():
                os.symlink(s / name, dst / name)
        for name in ("trajectory.json", "selection.json"):
            if (s / "agent" / name).exists():
                os.symlink(s / "agent" / name, dst / "agent" / name)
    tag = "selector" if "sel" in trial.split("__")[-1] else "exp"
    recs = read_calls(f)
    n_calls += sum(1 for r in recs if not r.get("capture_gap"))
    (dst / "agent" / "trajectories" / f"{tag}.json").write_text(json.dumps(to_trajectory(recs, trial, tag)))
    n_files += 1
for d in (run / "trials").iterdir():  # trials without a spool file (never called the model) exist in both trees
    if d.is_dir() and not (conv / d.name).exists():
        os.symlink(d, conv / d.name)
print(f"converted {n_files} spool files ({n_calls} calls) in {time.time() - t0:.0f}s -> {conv}", flush=True)

# --- the two credit layers ---------------------------------------------------------------------------------------------
base = dict(SPOOL_DIR=str(run / "spool"), SPOOL_TRIALS_DIR=str(run / "trials"), SPOOL_RECORDS_DIR=str(run / "records"),
            SPOOL_LAB_INDEX_DIR=str(run / "lab_index"), SPOOL_SEL_DIR=str(run / "selections"),
            SPOOL_TASKS_DIR=a.tasks, SCORE_KEYS_DIR=a.tasks, METRIC_DIRECTIONS=a.directions, SPOOL_REWARD="lab",
            SPOOL_MAX_STALENESS="4", SPOOL_LAB_MIN_PEERS="2", SPOOL_LAB_PEER_TIMEOUT="10800", LAB_VALIDATE="on",
            SPOOL_LAB_REWARD_SPLIT="val", SPOOL_LAB_ALPHA="0.5", SPOOL_LAB_FRONTIER_REF="topk", SPOOL_LAB_FRONTIER_K="5",
            SPOOL_LAB_NORMALIZE="1", SPOOL_LAB_SELECTOR="1", SPOOL_SEL_WEIGHT="1", SPOOL_SEL_NONOM_A="-0.1",
            SPOOL_MAX_TOKENS="131072", SPOOL_VERSION_SHIFT="-1", SPOOL_LOSS_NORM="platoon")
for k in list(os.environ):
    if k.startswith(("SPOOL_", "LAB_")):
        del os.environ[k]

from src.lab_credit import LabConfig, LabCredit  # noqa: E402
from src.platoon_spool.workflow import SpoolWorkflow, TrialWorkflow  # noqa: E402


def make(source: str):
    env = dict(base, SPOOL_STATE=f"{tmp}/{source}/consumed.json", SPOOL_LAB_FIXED=f"{tmp}/{source}/fixed.json",
               SPOOL_SEG_INDEX=f"{tmp}/{source}/seg_index.jsonl", SPOOL_SOURCE=source)
    if source == "trials":
        env["SPOOL_TRIALS_DIR"] = str(conv)
    (tmp / source).mkdir(exist_ok=True)
    return LabCredit(LabConfig.from_env(env), log=lambda m: None)


diffs, report = [], {"run": str(run), "files": n_files, "calls": n_calls, "polls": []}
mt = max(f.stat().st_mtime for f in (run / "spool").glob("*.jsonl"))
polls = [(0, mt + 60), (3, mt + 60), (8, mt + 3600 * 6), (20, mt + 3600 * 24)]
for step, now in polls:
    ls, lt = make("spool"), make("trials")
    os.environ["SPOOL_NOW"] = str(now)
    es, et = ls.eligible(set(), step, now=now), lt.eligible(set(), step, now=now)
    keys = sorted(set(ls.scan.meta) | set(lt.scan.meta))
    for k in keys:
        fs = (ls.scan.meta.get(k) or (None, None))[1]
        ft = (lt.scan.meta.get(k) or (None, None))[1]
        if fs != ft:
            diffs.append(f"step {step}: facts of {k} differ: {str(fs)[:300]} vs {str(ft)[:300]}")
    sig = lambda el: [(s[0]["id"], len(s), round(adv, 12)) for s, adv in el]
    if sig(es) != sig(et):
        diffs.append(f"step {step}: eligible lists differ ({len(es)} vs {len(et)})")
    ws = SpoolWorkflow(lab=ls, persist=False, datum_form="dict")
    wt = TrialWorkflow(lab=lt, persist=False, datum_form="dict")
    ws.version = wt.version = step
    n = nbytes = 0
    while True:
        cs, ct = ws.claim_datum(), wt.claim_datum()
        if (cs is None) != (ct is None):
            diffs.append(f"step {step}: claim {n}: one workflow ran out first")
            break
        if cs is None:
            break
        bs, bt = json.dumps(cs[2], sort_keys=True).encode(), json.dumps(ct[2], sort_keys=True).encode()
        if bs != bt or cs[1] != ct[1]:
            diffs.append(f"step {step}: datum {n} ({cs[0][0]['id']}) differs")
        n += 1
        nbytes += len(bs)
    segs = sum(len(m[1]["segs"]) for m in ls.scan.meta.values() if m[1])
    report["polls"].append({"step": step, "now": now, "episodes": len(keys), "segments": segs,
                            "eligible": len(es), "datums": n, "datum_bytes": nbytes})
    print(f"step {step}: {len(keys)} episodes, {segs} segments, {len(es)} eligible, {n} datums byte-equal "
          f"({nbytes / 1e6:.1f} MB)", flush=True)
report["diffs"] = diffs
print("RESULT:", "PASS" if not diffs else f"FAIL ({len(diffs)} differences)")
for d in diffs[:20]:
    print("  ", d)
if a.out:
    Path(a.out).write_text(json.dumps(report, indent=1))
shutil.rmtree(tmp, ignore_errors=True)
sys.exit(1 if diffs else 0)
