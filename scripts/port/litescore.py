"""MLE-bench Lite scorer in the layout of MLExpert's Table 1 (arXiv 2610.22344): single-agent evals from
~/msl-port-lite/scripts/port/eval_lite.sh.

    python3 ~/wbq/lab/litescore.py [--tasks] [--of 22] RUN [RUN ...]       RUN = eval name or runs/<name> dir

Per trial (runs/<RUN>/trials/<task>__<time>r<k>/, k = run index 0..R-1), from verifier/grade.json (MLE-bench grade
of the final /workspace/predictions.csv on the hidden test answers):
  valid   valid submission with a finite score;  med+  above median;  gold / silver / bronze / any  medal (valid only);
  rank    (N - #leaderboard entries strictly better) / N on the task's leaderboard (1 = top; invalid 0).
No valid submission = no medal (MLExpert). A task with no trial for run k counts as 0 for that run (MISSING).
Per run k: each column = mean over tasks (in %). Reported: mean +- SEM over the runs (SEM = sd(run means)/sqrt(R)),
as MLExpert's "mean +- SEM over 3 runs". Denominator: the tasks in spec/tasks.txt (20; MLE-bench Lite has 22 -- two
Kaggle competitions could not be downloaded); --of 22 also prints the 22-task view (missing tasks = no medal).

labsel evals (scripts/port/eval_lite_accum.sh with LAB_SELECTOR=1): the final answer is the selector's nominee, and
grade.json also holds "bestval" (the best-validation pick graded the same way). Such a run gets TWO rows: "<run>" (the
selector's final answer) and "<run> [bestval]" (a trial without "bestval" counts as no valid submission in that row).
They are separate arms, never combined (no max). --which final|bestval|both (default both) picks the rows.
"""
import argparse, csv, glob, json, math, os, re, statistics as st

RUNS = "/groups/gai51740/aci18914wh/msl/runs/"
TL = "/groups/gai51740/aci18914wh/msl/data/mlebench-tasks-lab/"
DIRS = json.load(open(TL + "metric_directions.json"))
COLS = ("valid", "med", "bronze", "silver", "gold", "any", "rank")
HEAD = {"valid": "Valid", "med": "Med+", "bronze": "Bronze", "silver": "Silver", "gold": "Gold", "any": "AnyMedal",
        "rank": "LB rank"}
_LB = {}


def board(t):
    if t not in _LB:
        rows = csv.DictReader(open(f"{TL}all/{t}/environment/leaderboard.csv"))
        _LB[t] = [float(r["score"]) for r in rows if r.get("score") not in (None, "") and r.get("hasScore", "True") != "False"]
    return _LB[t]


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def trial_metrics(t, tdir, which="final"):
    g = glob.glob(tdir + "*/verifier/grade.json")
    d = {}
    if g:
        try:
            d = json.load(open(g[0]))
        except ValueError:
            pass
    if which == "bestval":  # the best-validation pick of a labsel run (grade.json "bestval"; null = none)
        d = d.get("bestval") or {}
    s = num(d.get("score"))
    valid = bool(d.get("valid_submission")) and s is not None
    medal = d.get("medal") if valid else "none"
    lo = d["is_lower_better"] if d.get("is_lower_better") is not None else DIRS.get(t) == "lower"
    b = board(t)
    rank = (len(b) - sum((x < s) if lo else (x > s) for x in b)) / len(b) if valid and b else 0.0
    res = glob.glob(tdir + "*/result.json")
    steps = secs = None
    try:
        r = json.load(open(res[0])) if res else {}
        ar = r.get("agent_result") or {}
        steps = (ar.get("metadata") or {}).get("n_steps") if isinstance(ar.get("metadata"), dict) else None
        ae = r.get("agent_execution") or {}
        if ae.get("started_at") and ae.get("finished_at"):
            from datetime import datetime
            f = lambda x: datetime.fromisoformat(x.replace("Z", "+00:00"))
            secs = (f(ae["finished_at"]) - f(ae["started_at"])).total_seconds()
    except (ValueError, OSError, TypeError):
        pass
    return dict(score=s, valid=float(valid), med=float(valid and bool(d.get("above_median"))),
                gold=float(medal == "gold"), silver=float(medal == "silver"), bronze=float(medal == "bronze"),
                any=float(medal in ("gold", "silver", "bronze")), rank=rank, graded=bool(g), medal=medal or "none",
                infra=bool(glob.glob(tdir + "*/infra_failure.json")), agent_h=secs / 3600 if secs else None)


def has_bestval(run):
    rd = (run if run.startswith("/") else RUNS + run).rstrip("/")
    for g in glob.glob(rd + "/trials/*__*/*/verifier/grade.json"):
        try:
            if "bestval" in json.load(open(g)):
                return True
        except ValueError:
            pass
    return False


def load(run, which="final"):
    rd = (run if run.startswith("/") else RUNS + run).rstrip("/")
    per = {}
    for td in sorted(glob.glob(rd + "/trials/*__*/")):
        name = td.rstrip("/").split("/")[-1]
        t, rest = name.split("__", 1)
        m = re.search(r"r(\d+)(d\d+)?$", rest)
        if not m:
            continue
        per.setdefault(t, {})[int(m.group(1))] = trial_metrics(t, td, which)
    tasks = open(rd + "/spec/tasks.txt").read().split() if os.path.isfile(rd + "/spec/tasks.txt") else sorted(per)
    nruns = 0
    if os.path.isfile(rd + "/spec/runs"):
        nruns = int(open(rd + "/spec/runs").read().strip())
    nruns = max([nruns] + [k + 1 for t in per for k in per[t]])
    return rd, tasks, per, nruns


def zero():
    return dict(score=None, valid=0.0, med=0.0, gold=0.0, silver=0.0, bronze=0.0, any=0.0, rank=0.0, graded=False,
                medal="none", infra=False, missing=True, agent_h=None)


def summary(tasks, per, nruns, denom):
    runs = []
    for k in range(nruns):
        rows = [per.get(t, {}).get(k) or zero() for t in tasks]
        runs.append({c: 100 * sum(r[c] for r in rows) / denom if c != "rank" else sum(r[c] for r in rows) / denom
                     for c in COLS})
    out = {}
    for c in COLS:
        v = [r[c] for r in runs]
        out[c] = (st.mean(v), st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else float("nan"))
    return out, runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tasks", action="store_true", help="also print every trial")
    ap.add_argument("--of", type=int, default=0, help="also report with this many tasks in the denominator (22 = Lite)")
    ap.add_argument("--which", choices=("final", "bestval", "both"), default="both",
                    help="labsel runs: the selector's final answer, the best-validation pick (grade.json bestval), or "
                         "both as separate rows (default)")
    a = ap.parse_args()
    print(f"{'run':28} {'tasks':>5} {'runs':>4} {'graded':>6}  " + "  ".join(f"{HEAD[c]:>13}" for c in COLS))
    arms = []
    for run in a.runs:
        hb = has_bestval(run)
        if a.which in ("final", "both") or not hb:
            arms.append((run, "final"))
        if hb and a.which in ("bestval", "both"):
            arms.append((run, "bestval"))
    for run, which in arms:
        rd, tasks, per, nruns = load(run, which)
        arm = " [bestval]" if which == "bestval" else ""
        graded = sum(r["graded"] for t in per for r in per[t].values())
        views = [(len(tasks), "")] + ([(a.of, f" (/{a.of})")] if a.of and a.of != len(tasks) else [])
        for denom, tag in views:
            out, runs = summary(tasks, per, nruns, denom)
            cells = [f"{out[c][0]:6.3f}±{out[c][1]:5.3f}" if c == "rank" else f"{out[c][0]:5.1f}±{out[c][1]:4.1f}%"
                     for c in COLS]
            print(f"{os.path.basename(rd)[:max(8, 28 - len(arm + tag))] + arm + tag:28} {len(tasks):5d} {nruns:4d} {graded:6d}  "
                  + "  ".join(f"{x:>13}" for x in cells))
        for k, r in enumerate(runs if a.tasks else []):
            print(f"    run {k}: " + "  ".join(f"{HEAD[c]} {r[c]:.3f}" if c == "rank" else f"{HEAD[c]} {r[c]:.1f}%"
                                              for c in COLS))
        if a.tasks:
            for t in tasks:
                for k in range(nruns):
                    r = per.get(t, {}).get(k) or zero()
                    s = "-" if r["score"] is None else f"{r['score']:.5g}"
                    flag = " MISSING" if r.get("missing") else (" INFRA" if r["infra"] else "")
                    h = "" if r["agent_h"] is None else f" agent {r['agent_h']:.2f} h"
                    print(f"    {t:48} r{k} score {s:>10} valid {int(r['valid'])} med+ {int(r['med'])} "
                          f"medal {r['medal']:6} rank {r['rank']:.3f}{h}{flag}")
    print("Columns: % of tasks (mean ± SEM over runs); Med+ = above the leaderboard median; LB rank = (N - #better)/N "
          "on the Kaggle leaderboard (1 = top). Invalid or missing submission = no medal, rank 0.")


if __name__ == "__main__":
    main()
