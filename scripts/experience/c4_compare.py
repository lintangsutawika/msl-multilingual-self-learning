"""E3 / C4 comparison of the two arms (scripts/experience/c4_arm.sh; ~/exp-jobs/c4_chain.sh runs it at the end).

    python scripts/experience/c4_compare.py [--a c4-A] [--b c4-B] [--out c4.json] [--md c4.md]

Both arms run platoon's frontend on the same Trainer, so their frontend.log step blocks are comparable:
  per step   grad norm, server loss, entropy, kl_sample_train_v1/v2 (sampler vs trainer logprobs: exact tokens),
             kl_ref_token_mean, rows (optim/num_datums), tokens (optim/num_tokens, action tokens), stale datums,
             wall time per step ("Batch time"); arm B adds the credit (credit/lab/A, R, cases) and experience/* stats
  credit     the advantage distribution per credit case: arm A from its lab credit log lines ("accum exp / sel ...
             case=... A=..."), arm B from the experience service's credit log (the store, read only)
  rewards    eval-free sanity: R(e) of the finished experiments by hour of the run, both arms, under the same rule
             (c4-B.yaml's credit options; today's accum_raw -> experiment_reward), and the selector share
  pipeline   pipeline_report.py rows (Trainer busy fraction, weight-push pauses, call latency; arm B also the service
             and frontend rows: staleness histogram, claim round trip, ...)

What PASS looks like (written before the run):
  * both arms train 20 steps; kl_sample_train_v1 small (< 0.05) on every step of both (exact tokens);
  * grad norm, loss, entropy and KL-to-reference within each other's step-to-step range (no systematic divergence:
    the paired mean difference over steps within 2 standard errors, or explained);
  * rows per step and action tokens per step within ~20% (A: 128 segments; B: 49 experiences ~ 128 rows);
  * the advantage distributions per case similar (means within noise), the same cases present, selector share similar;
  * R(e) by hour: the same trend (no arm flat or falling while the other rises beyond noise);
  * nothing suspicious: no failed groups, no stale datums beyond the bound, no early-fallback cases in B.
"""
import argparse
import glob
import json
import math
import re
import sqlite3
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_gates import steps_of  # noqa: E402

S = Path("/groups/gai51740/aci18914wh/msl/runs")
STORE = Path("/groups/gai51740/aci18914wh/msl/experience")
KEYS = ("optim/grad_norm", "optim/server_loss", "optim/entropy", "optim/kl_sample_train_v1", "optim/kl_sample_train_v2",
        "optim/kl_ref_token_mean", "optim/num_datums", "optim/num_tokens", "workload/training_batch/total_action_tokens",
        "batch/stale_datums", "policy/version", "credit/lab/A", "credit/lab/R", "credit/lab/F", "credit/lab/peers",
        "experience/zero_adv_token_frac", "experience/staleness_mean", "experience/claim_rtt_s",
        "batch/task_reward/avg")
BATCH = re.compile(r"Step (\d+)/\d+ \| .*Batch time: ([0-9.]+)s")
LAB = re.compile(r"accum (exp|sel) (\S+) .*?case=(\S+) .*?A=([-+0-9.]+)")


def q(xs):
    xs = sorted(x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x)))
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 5), "sd": round(statistics.pstdev(xs), 5),
            "min": round(xs[0], 5), "p50": round(xs[len(xs) // 2], 5), "max": round(xs[-1], 5)}


def arm_steps(name: str) -> dict:
    log = S / f"trainer-{name}" / "frontend.log"
    if not log.exists():
        return {}
    st = steps_of(log)
    wall = {int(m.group(1)): float(m.group(2)) for m in map(BATCH.search, open(log, errors="replace")) if m}
    return {k: {**{key: v.get(key) for key in KEYS}, "wall_s": wall.get(k),
                "cases": {key[len("credit/lab/case/"):]: v[key] for key in v if key.startswith("credit/lab/case/")}}
            for k, v in sorted(st.items())}


def credit_a(name: str) -> list[tuple[str, str, float]]:
    """(kind, case, A) from today's lab credit log lines (the first line per trial: its frozen advantage)."""
    seen, out = set(), []
    log = S / f"trainer-{name}" / "frontend.log"
    for line in open(log, errors="replace") if log.exists() else []:
        m = LAB.search(line)
        if m and m.group(2) not in seen:
            seen.add(m.group(2))
            case = m.group(3) if m.group(1) == "exp" or m.group(3).startswith("sel-") else f"sel-{m.group(3)}"
            out.append(("sel" if m.group(1) == "sel" else "exp", case, float(m.group(4))))
    return out


def credit_b(name: str) -> list[tuple[str, str, float]]:
    db = STORE / name / "experience.sqlite"
    if not db.exists():
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = []
    for exp, rec in con.execute("SELECT exp, rec FROM credit_log WHERE run=?", (f"rollout-{name}",)):
        r = json.loads(rec)
        out.append(("sel" if r["case"].startswith("sel-") else "exp", r["case"], float(r["A"])))
    con.close()
    return out


def by_case(rows):
    d = defaultdict(list)
    for kind, case, a in rows:
        d[case].append(a)
    sel = sum(1 for k, _, _ in rows if k == "sel")
    return {"cases": {c: q(v) for c, v in sorted(d.items())}, "groups": len(rows),
            "selector_share": round(sel / len(rows), 4) if rows else None}


def rewards_by_hour(name: str, rule_cfg: Path) -> dict:
    """R(e) of every finished experiment of the run, under c4-B.yaml's rule, by hour since the first finish."""
    from src.experience import runconfig as RC
    from src.lab_credit import LabConfig, LabCredit
    from src.lab_credit.estimator import RewardShaper, LabCreditOptions

    rd = S / f"rollout-{name}"
    o = dict(RC.load(rule_cfg)["credit"]["options"])
    opts = LabCreditOptions(**o)
    env = {"SPOOL_DIR": str(rd / "spool"), "SPOOL_TRIALS_DIR": str(rd / "trials"), "SPOOL_RECORDS_DIR": str(rd / "records"),
           "SPOOL_LAB_INDEX_DIR": str(rd / "lab_index"), "SPOOL_SEL_DIR": str(rd / "selections"),
           "SPOOL_TASKS_DIR": o["tasks_dir"], "SCORE_KEYS_DIR": o["score_keys_dir"], "METRIC_DIRECTIONS": o["directions_file"],
           "SPOOL_LAB_REWARD_SPLIT": o["reward_split"], "LAB_VALIDATE": "on" if o["validate"] else "off",
           "SPOOL_SEG_INDEX": "off", "SPOOL_STATE": "/dev/null", "SPOOL_LAB_FIXED": "/nonexistent/fixed.json",
           # the external agent's run also keeps the forwarder's shadow spool: its trajectories decide the source
           "SPOOL_SOURCE": "trials" if next(iter((rd / "trials").glob("*/*/agent/trajectories/*.json")), None) else "spool"}
    lab = LabCredit(LabConfig.from_env(env), log=lambda m: None)
    shaper = RewardShaper(opts.rule(), opts.score_keys_dir, opts.tasks_dir, opts.directions_file)
    exps = lab.experiments()
    if not exps:
        return {}
    t0 = min(e["finished"] for e in exps)
    hours: dict[int, list[float]] = defaultdict(list)
    for e in exps:
        raw = shaper.raw(e["task"], lab.inputs.get(e["trial"]) or {})
        if raw is not None:
            hours[int((e["finished"] - t0) // 3600)].append(shaper.reward(raw))
    sels = len(list((rd / "selections").glob("*.json")))
    return {"by_hour": {h: q(v) for h, v in sorted(hours.items())}, "experiments": len(exps), "selector_trials": sels}


def paired(a: dict, b: dict, key: str) -> dict:
    d = [b[k][key] - a[k][key] for k in a if k in b and a[k].get(key) is not None and b[k].get(key) is not None]
    if len(d) < 2:
        return {"n": len(d)}
    m = sum(d) / len(d)
    se = statistics.stdev(d) / math.sqrt(len(d))
    return {"n": len(d), "mean_diff": round(m, 6), "se": round(se, 6), "within_2se": abs(m) <= 2 * se}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="c4-A")
    ap.add_argument("--b", default="c4-B")
    ap.add_argument("--rule", default=str(REPO / "configs/runs/c4-B.yaml"))
    ap.add_argument("--pipeline-dir", default=str(Path.home() / "wbq/lab/experience/c4"))
    ap.add_argument("--out", default="")
    x = ap.parse_args()
    A, B = arm_steps(x.a), arm_steps(x.b)
    rep: dict = {"arms": {"A": x.a, "B": x.b}, "steps": {"A": A, "B": B}}
    for tag, rows in (("A", A), ("B", B)):
        rep.setdefault("summary", {})[tag] = {k: q([r.get(k) for r in rows.values()]) for k in KEYS + ("wall_s",)}
    rep["paired"] = {k: paired(A, B, k) for k in ("optim/grad_norm", "optim/server_loss", "optim/entropy",
                                                  "optim/kl_ref_token_mean", "optim/num_datums",
                                                  "workload/training_batch/total_action_tokens", "wall_s")}
    rep["credit"] = {"A": by_case(credit_a(x.a)), "B": by_case(credit_b(x.b))}
    try:
        rep["rewards"] = {"A": rewards_by_hour(x.a, Path(x.rule)), "B": rewards_by_hour(x.b, Path(x.rule))}
    except Exception as e:  # noqa: BLE001
        rep["rewards"] = {"error": f"{type(e).__name__}: {e}"}
    rep["pipeline"] = {t: json.load(open(f)) for t, f in (("A", Path(x.pipeline_dir) / "pipeline_A.json"),
                                                         ("B", Path(x.pipeline_dir) / "pipeline_B.json")) if f.exists()}
    kl = [r.get("optim/kl_sample_train_v1") for arm in (A, B) for r in arm.values()]
    flags = []
    if len(A) < 20 or len(B) < 20:
        flags.append(f"steps: A {len(A)}, B {len(B)} (want 20 each)")
    if not kl or any(v is None or abs(v) >= 0.05 for v in kl):
        flags.append("kl_sample_train_v1 missing or >= 0.05 on some step")
    for k, p in rep["paired"].items():
        if p.get("within_2se") is False:
            flags.append(f"{k}: paired mean difference {p['mean_diff']} beyond 2 SE ({p['se']})")
    early = [c for c in rep["credit"]["B"]["cases"] if c.startswith("early")]
    if early:
        flags.append(f"arm B early-fallback cases: {early}")
    rep["verdict"] = {"flags": flags, "pass": not flags}
    txt = json.dumps(rep, indent=1, default=str)
    print(txt)
    if x.out:
        Path(x.out).write_text(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
