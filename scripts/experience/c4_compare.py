"""E3 / C4 comparison of the two arms (scripts/experience/c4_arm.sh): per step and overall.

    python scripts/experience/c4_compare.py [--a c4-A] [--b c4-B] [--out c4.json]

From each arm's frontend.log (platoon's per-step stats; both arms run a platoon frontend on the same Trainer):
  own reward (batch/own_reward on A; B: the mean outcome reward of the step's experiences from the pipeline log),
  trainer-vs-sampler mismatch (optim/kl_sample_train_v1, v2), KL to the reference (optim/kl_ref_token_mean),
  grad norm, rows (optim/num_datums), action tokens, stale datums, clip fractions;
from the trial dirs / spool: segments per experiment and tokens per row; from pipeline_report.py: the instrumentation
rows (B; A has the Trainer rows). Evals at fixed steps (hf/step_5, 10, 20) run separately with the usual eval
launcher (scripts/port/eval_lite_lab.sh, one eval at a time) and are joined from --evals JSON files if given.
Verdict lines: B within noise of A on own reward (paired by step: mean difference vs its standard error) and on the
mismatch metric (exact tokens on both: |v1| < 0.05 each step), rows/experiment and tokens/row within 10%.
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_gates import steps_of  # noqa: E402

S = Path("/groups/gai51740/aci18914wh/msl/runs")
KEYS = ("batch/own_reward", "optim/kl_sample_train_v1", "optim/kl_sample_train_v2", "optim/kl_ref_token_mean",
        "optim/grad_norm", "optim/num_datums", "workload/training_batch/total_action_tokens", "batch/stale_datums",
        "optim/clip_frac_total", "policy/version")


def arm(name: str) -> dict:
    td, rd = S / f"trainer-{name}", S / f"rollout-{name}"
    st = steps_of(td / "frontend.log") if (td / "frontend.log").exists() else {}
    rows = {k: {key: v.get(key) for key in KEYS} for k, v in sorted(st.items())}
    pipe = [json.loads(l) for f in glob.glob(str(td / "backend" / "platoon" / "**" / "experience_pipeline.jsonl"),
                                             recursive=True) for l in open(f) if l.strip()]
    if pipe:  # B: per-step own reward from the experiences each step trained (by policy version at claim)
        by_v: dict = {}
        for r in pipe:
            by_v.setdefault(r.get("policy_version"), []).append(r)
        for k, v in rows.items():
            got = by_v.get((v.get("policy/version") or k) - 1) or []
            rew = [((r.get("reward") if r.get("reward") is not None else None)) for r in got]
            rew = [x for x in rew if x is not None]
            if v.get("batch/own_reward") is None and rew:
                v["batch/own_reward"] = sum(rew) / len(rew)
        seg = [r.get("rows") or 0 for r in pipe if r.get("kind") == "experiment"]
        tok = sum(r.get("action_tokens") or 0 for r in pipe)
        shape = {"rows_per_experiment": sum(seg) / len(seg) if seg else None,
                 "action_tokens_per_row": tok / max(1, sum(r.get("rows_out") or 0 for r in pipe))}
    else:  # A: segments per experiment from the run's spool (lab_credit's rule)
        from src.lab_credit.spool import read_calls, segments
        n_seg = n_exp = 0
        for f in sorted((rd / "spool").glob("*.jsonl"))[:400]:
            calls = sorted((c for c in read_calls(f) if not c.get("capture_gap")), key=lambda c: c.get("ts", 0))
            if calls:
                n_seg += len(segments(calls))
                n_exp += 1
        acts = [v.get("workload/training_batch/total_action_tokens") for v in rows.values()]
        dat = [v.get("optim/num_datums") for v in rows.values()]
        shape = {"rows_per_experiment": n_seg / n_exp if n_exp else None,
                 "action_tokens_per_row": (sum(x for x in acts if x) / max(1, sum(x for x in dat if x)))
                 if any(acts) else None}
    return {"name": name, "steps": rows, "shape": shape}


def paired(a: dict, b: dict, key: str) -> dict:
    d = [b["steps"][k][key] - a["steps"][k][key] for k in a["steps"] if k in b["steps"]
         and a["steps"][k].get(key) is not None and b["steps"][k].get(key) is not None]
    if len(d) < 2:
        return {"n": len(d)}
    m = sum(d) / len(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
    return {"n": len(d), "mean_diff": m, "se": se, "within_2se": abs(m) <= 2 * se}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="c4-A")
    ap.add_argument("--b", default="c4-B")
    ap.add_argument("--evals", nargs="*", default=[])
    ap.add_argument("--out", default="")
    x = ap.parse_args()
    A, B = arm(x.a), arm(x.b)
    rep = {"A": A, "B": B, "paired": {k: paired(A, B, k) for k in ("batch/own_reward", "optim/kl_ref_token_mean")}}
    mm = [v.get("optim/kl_sample_train_v1") for arm_ in (A, B) for v in arm_["steps"].values()]
    rep["verdict"] = {
        "own_reward_within_noise": rep["paired"]["batch/own_reward"].get("within_2se"),
        "mismatch_small_both": all(m is not None and abs(m) < 0.05 for m in mm) if mm else None,
        "shape_within_10pct": {k: (A["shape"][k] and B["shape"][k] and abs(B["shape"][k] / A["shape"][k] - 1) <= 0.1)
                               for k in A["shape"]},
    }
    rep["evals"] = {Path(f).stem: json.load(open(f)) for f in x.evals}
    txt = json.dumps(rep, indent=1, default=str)
    print(txt)
    if x.out:
        Path(x.out).write_text(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
