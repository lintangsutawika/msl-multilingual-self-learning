"""Lab-format eval scores, experiment endings and a noise check, for installed and external lab agents alike (read only).

    python scripts/port/lab_scores.py --of 22 [--endings] REF=litelab2-q36-deep EXT=litelab2-q36-deep-ext,litelab2-q36-deep-ext2

Each argument is GROUP=run[,run...] (run names under /groups/.../msl/runs, or paths). Per run and per group (runs
pooled): valid submission, above median, gold, any medal (% of tasks x runs, with --of N tasks in the denominator,
e.g. 22 for MLE-bench Lite whose 2 missing tasks count as failures), mean leaderboard rank percentile where the
grade has one; final answer and best-validation pick ("bestval"). Mean +- SE over runs (each run = one pass over the
tasks).

--endings: per run, how the experiments ended (from the lab's trajectory dict: the installed agent's
agent/trajectory.json or the external agent's root ATIF extra.lab), as the scorer's steps.jsonl grep counts them:
"ended by <x>", "auto-submitted", "watchdog <x>", "nudge <k>".

With two groups: a paired per-task comparison of any-medal rates (group B - group A), a sign test over the tasks
that differ and a permutation test of the pooled difference (labels of the runs shuffled within each task).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

RUNS = Path("/groups/gai51740/aci18914wh/msl/runs")
MEDALS = ("gold", "silver", "bronze")


def lab_dict(tdir: Path) -> dict:
    try:
        t = json.loads((tdir / "agent" / "trajectory.json").read_text())
    except Exception:
        return {}
    return ((t.get("extra") or {}).get("lab") or {}) if "schema_version" in t else t


def run_rows(run: str) -> list[dict]:
    root = Path(run) if "/" in run else RUNS / run
    rows = []
    for tdir in sorted(root.glob("trials/*/*")):
        if not tdir.is_dir():
            continue
        trial = tdir.parent.name
        try:
            g = json.loads((tdir / "verifier" / "grade.json").read_text())
        except Exception:
            g = {}
        rnd = trial.rsplit("r", 1)[-1] if "r" in trial.split("__")[-1] else "0"
        b = g.get("bestval") if isinstance(g.get("bestval"), dict) else None
        rows.append({"run": root.name, "task": trial.split("__")[0], "round": rnd, "grade": g, "bestval": b,
                     "lab": lab_dict(tdir)})
    return rows


def metrics(g: dict | None) -> dict:
    g = g or {}
    return {"valid": bool(g.get("valid_submission")), "above": bool(g.get("above_median")),
            "gold": g.get("medal") == "gold", "medal": g.get("medal") in MEDALS}


def run_score(rows: list[dict], of: int, which: str) -> dict:
    """% over (of or the tasks present) x 1 run."""
    n = of or len({r["task"] for r in rows})
    out = {}
    for k in ("valid", "above", "gold", "medal"):
        out[k] = 100.0 * sum(metrics(r["grade"] if which == "final" else r["bestval"])[k] for r in rows) / n
    return out


def split_passes(rows: list[dict]) -> list[list[dict]]:
    """One list per pass over the tasks (the dispatcher's round r0 / r1 / r2)."""
    by = defaultdict(list)
    for r in rows:
        by[r["round"]].append(r)
    return [by[k] for k in sorted(by)]


def fmt(vals: list[float]) -> str:
    if len(vals) < 2:
        return f"{vals[0]:.1f}" if vals else "-"
    return f"{st.mean(vals):.1f}+-{st.stdev(vals) / math.sqrt(len(vals)):.1f}"


def endings(rows: list[dict]) -> Counter:
    c = Counter()
    for r in rows:
        for v in (r["lab"].get("experiments") or {}).values():
            c[f"ended by {v.get('ended_by')}" if not v.get("submitted") else "ended by submit"] += 1
            if v.get("auto_submitted"):
                c["auto-submitted"] += 1
            if v.get("watchdog"):
                c[f"watchdog {v['watchdog']}"] += 1
            for k in range(1, (v.get("nudges") or 0) + 1):
                c[f"nudge {k}"] += 1
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", help="GROUP=run[,run...]")
    ap.add_argument("--of", type=int, default=0)
    ap.add_argument("--endings", action="store_true")
    ap.add_argument("--perms", type=int, default=20000)
    a = ap.parse_args()
    groups = {}
    for spec in a.groups:
        name, _, runs = spec.partition("=")
        groups[name] = [x for x in runs.split(",") if x]
    data = {g: {run: run_rows(run) for run in runs} for g, runs in groups.items()}
    print(f"{'':34s} {'valid':>10s} {'>median':>10s} {'gold':>10s} {'any medal':>10s}   (% of {a.of or 'present'} tasks; "
          f"mean+-SE over passes)")
    for g, runs in data.items():
        for which in ("final", "bestval"):
            pooled = []
            for run, rows in runs.items():
                passes = [run_score(p, a.of, which) for p in split_passes(rows)]
                pooled += passes
                print(f"{run[:26]:26s} {which:7s} " + " ".join(f"{fmt([p[k] for p in passes]):>10s}"
                                                          for k in ("valid", "above", "gold", "medal")))
            if len(runs) > 1:
                print(f"{('POOLED ' + g)[:26]:26s} {which:7s} " + " ".join(f"{fmt([p[k] for p in pooled]):>10s}"
                                                                     for k in ("valid", "above", "gold", "medal"))
                      + f"   ({len(pooled)} passes)")
    if a.endings:
        print("\n--- experiment endings (per run):")
        for g, runs in data.items():
            for run, rows in runs.items():
                print(f"{run}:")
                for k, v in endings(rows).most_common():
                    print(f"  {v:7d} {k}")
    if len(data) == 2:
        (ga, ra), (gb, rb) = data.items()
        rows_a = [r for rows in ra.values() for r in rows]
        rows_b = [r for rows in rb.values() for r in rows]
        tasks = sorted({r["task"] for r in rows_a} | {r["task"] for r in rows_b})
        print(f"\n--- per task any-medal rate: {ga} vs {gb}")
        diffs, pos, neg = [], 0, 0
        for t in tasks:
            xa = [metrics(r["grade"])["medal"] for r in rows_a if r["task"] == t]
            xb = [metrics(r["grade"])["medal"] for r in rows_b if r["task"] == t]
            if not xa or not xb:
                continue
            d = st.mean(xb) - st.mean(xa)
            diffs.append(d)
            pos += d > 0
            neg += d < 0
            if d:
                print(f"  {t[:40]:40s} {sum(xa)}/{len(xa)} -> {sum(xb)}/{len(xb)}  ({d:+.2f})")
        n = pos + neg
        p_sign = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(pos, neg) + 1)) / 2 ** n) if n else 1.0
        # permutation: shuffle group labels of the trials within each task, keep the group sizes
        obs = sum(metrics(r["grade"])["medal"] for r in rows_b) / len(rows_b) - \
            sum(metrics(r["grade"])["medal"] for r in rows_a) / len(rows_a)
        rng = random.Random(0)
        per_task = {t: ([metrics(r["grade"])["medal"] for r in rows_a if r["task"] == t],
                        [metrics(r["grade"])["medal"] for r in rows_b if r["task"] == t]) for t in tasks}
        hits = 0
        for _ in range(a.perms):
            sa = sb = 0
            for xa, xb in per_task.values():
                allx = xa + xb
                rng.shuffle(allx)
                sa += sum(allx[: len(xa)])
                sb += sum(allx[len(xa):])
            d = sb / len(rows_b) - sa / len(rows_a)
            hits += abs(d) >= abs(obs) - 1e-12
        print(f"  any-medal (per trial) {ga} {100 * (sum(metrics(r['grade'])['medal'] for r in rows_a) / len(rows_a)):.1f}% "
              f"({len(rows_a)} trials) vs {gb} {100 * (sum(metrics(r['grade'])['medal'] for r in rows_b) / len(rows_b)):.1f}% "
              f"({len(rows_b)} trials): diff {100 * obs:+.1f} points")
        print(f"  tasks better / worse: {pos} / {neg}; sign test p = {p_sign:.3f}; permutation test (within task) "
              f"p = {hits / a.perms:.3f}")


if __name__ == "__main__":
    main()
