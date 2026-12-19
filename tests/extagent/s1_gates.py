"""Stage 1 gates on a finished external-agent run (docs/agents/EXTERNAL_LAB_AGENT.md §13), read only:

    python tests/extagent/s1_gates.py RUN_DIR [--out gates.json]

(i)   call-by-call token equality: every agent step of every conversation trajectory vs the forwarder's shadow spool
      (<spool>/<session>.jsonl, joined by call id = response id): prompt ids, completion ids, logprobs, weight version
      (and alignment); spool calls without a trajectory step are listed (e.g. a response OpenHands rejected).
(ii)  the lab behaves: per conversation submitted / auto-submitted / ended_by / warned / watchdog / nudges, records,
      time notes seen in tool results, selector candidates / nominee, final answer, verifier grade.json present and
      its keys (scores only; no answers), ATIF validation of every trajectory.
(iii) exec latency / throughput (the agent's bridge stats: per kind n, per second, p50 / p99) and the harness
      process's CPU (cpu seconds / wall seconds of run()).
(iv)  TrialScan over the trial dirs == SpoolScan over the spool: per-session facts.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--out", default="")
a = ap.parse_args()
run = Path(a.run)
spool = run / "spool"
trials = run / "trials"
out = {"run": str(run), "gates": {}}

from src.lab_credit.spool import SpoolScan, read_calls  # noqa: E402
from src.lab_credit.trials import TrialScan, all_episodes, trajectory_calls  # noqa: E402

# (i) ------------------------------------------------------------------------------------------------------------------
eps = all_episodes(trials)
n_steps = n_eq = 0
mism, missing, extra_spool = [], [], {}
for sess, files in sorted(eps.items()):
    calls = []
    for f in files:
        calls += trajectory_calls(json.loads(f.read_text()))
    sp = {r.get("id"): r for r in (read_calls(spool / f"{sess}.jsonl") if (spool / f"{sess}.jsonl").is_file() else [])}
    seen = set()
    for c in calls:
        n_steps += 1
        r = sp.get(c["id"])
        if r is None:
            missing.append(f"{sess}:{c['id']}")
            continue
        seen.add(c["id"])
        diffs = [k for k in ("prompt_token_ids", "response_token_ids", "response_logprobs", "weight_version",
                             "ids_logprobs_aligned") if c.get(k) != r.get(k)]
        if diffs:
            mism.append(f"{sess}:{c['id']}: {diffs}")
        else:
            n_eq += 1
    rest = [i for i in sp if i not in seen]
    if rest:
        extra_spool[sess] = len(rest)
out["gates"]["i_token_equality"] = {"steps": n_steps, "equal": n_eq, "pct": round(100 * n_eq / max(n_steps, 1), 3),
                                    "mismatch": mism[:20], "no_spool_record": missing[:20],
                                    "spool_calls_without_step": extra_spool,
                                    "pass": n_steps > 0 and n_eq == n_steps}

# (ii) -----------------------------------------------------------------------------------------------------------------
beh = []
atif_err = []
try:
    from harbor.models.trajectories import Trajectory
except ImportError:
    Trajectory = None
for root in sorted(trials.glob("*/*/agent/trajectory.json")):
    t = json.loads(root.read_text())
    lab = (t.get("extra") or {}).get("lab") or {}
    tdir = root.parents[1]
    notes = 0
    for f in sorted((root.parent / "trajectories").glob("*.json")):
        tr = json.loads(f.read_text())
        if Trajectory is not None:
            try:
                Trajectory.model_validate(tr)
            except Exception as e:
                atif_err.append(f"{f}: {str(e)[:200]}")
        if (tr.get("extra") or {}).get("atif_error"):
            atif_err.append(f"{f}: {tr['extra']['atif_error'][:200]}")
        for st in tr.get("steps") or []:
            for res in ((st.get("observation") or {}).get("results") or []):
                if "[lab] About" in str(res.get("content")) or "TIME IS UP" in str(res.get("content")):
                    notes += 1
    if Trajectory is not None:
        try:
            Trajectory.model_validate(t)
        except Exception as e:
            atif_err.append(f"{root}: {str(e)[:200]}")
    grade = None
    for g in tdir.glob("verifier/grade.json"):
        try:
            gj = json.loads(g.read_text())
            grade = {"keys": sorted(gj), "final_score": gj.get("score"), "bestval": (gj.get("bestval") or {}).get("score")
                     if isinstance(gj.get("bestval"), dict) else gj.get("bestval"),
                     "experiments": {k: {kk: v.get(kk) for kk in ("score", "valid")} for k, v in
                                     (gj.get("experiments") or {}).items() if isinstance(v, dict)}}
        except Exception as e:
            grade = {"error": str(e)}
    res = json.loads((tdir / "result.json").read_text()) if (tdir / "result.json").is_file() else {}
    sel = lab.get("selection") or {}
    beh.append({"trial": tdir.name, "mode": lab.get("mode"), "fatal": lab.get("fatal"),
                "experiments": {k: {x: v.get(x) for x in ("submitted", "auto_submitted", "ended_by", "warned",
                                                          "watchdog", "nudges", "calls", "model_calls", "seconds",
                                                          "records", "isolated", "status")}
                                for k, v in (lab.get("experiments") or {}).items()},
                "records": len(lab.get("store") or []), "time_notes_seen": notes,
                "selector": {k: sel.get(k) for k in ("candidates", "best_val", "nominee", "ended_by", "skipped",
                                                     "calls", "seconds")},
                "final": lab.get("final"), "verifier_grade": grade,
                "exception": (res.get("exception_info") or {}).get("exception_type") if res else None,
                "exec": lab.get("exec"), "host": lab.get("host")})
def _ok(b):
    ex = list(b["experiments"].values())
    return (b["verifier_grade"] and not b["fatal"] and ex and all(e["status"] == "ok" for e in ex)
            and all((e["model_calls"] or 0) > 0 for e in ex) and any(e["submitted"] or e["auto_submitted"] for e in ex)
            and (b["mode"] != "lab" or b["selector"].get("nominee") or b["selector"].get("skipped")))


out["gates"]["ii_behaviour"] = {"trials": beh, "atif_errors": atif_err[:20],
                                "pass": bool(beh) and not atif_err and all(bool(_ok(b)) for b in beh)}

# (iii) ----------------------------------------------------------------------------------------------------------------
lat = []
for b in beh:
    ex, host = b.get("exec") or {}, b.get("host") or {}
    lat.append({"trial": b["trial"], "seconds": ex.get("seconds"), "all": ex.get("all"), "kinds": ex.get("kinds"),
                "harness_cpu_s": host.get("cpu_s_run"), "wall_s": host.get("wall_s_run"),
                "harness_cpu_frac": host.get("cpu_frac_run"), "max_rss_mb": host.get("max_rss_mb")})
out["gates"]["iii_latency"] = {"trials": lat, "pass": bool(lat) and all((x.get("all") or {}).get("n") for x in lat)}

# (iv) -----------------------------------------------------------------------------------------------------------------
ok = lambda row, consumed, step: True
ss, ts = SpoolScan(spool, None, ok, log=lambda m: None), TrialScan(trials, None, ok, log=lambda m: None)
diff, n = [], 0
for sess in sorted(eps):
    a_, b_ = ss.eligible(sess, set(), 0), ts.eligible(sess, set(), 0)
    n += 1
    fa, fb = (a_ or (None,))[0], (b_ or (None,))[0]
    if fa != fb:
        diff.append(f"{sess}: spool {str(fa)[:200]} vs trials {str(fb)[:200]}")
out["gates"]["iv_trialscan_eq_spoolscan"] = {"sessions": n, "differ": diff, "pass": n > 0 and not diff,
                                             "facts": {s: (ts.meta.get(s) or (None, None))[1] for s in sorted(eps)}}
print(json.dumps({k: (v if k != "ii_behaviour" else {**v, "trials": [{x: y for x, y in t.items() if x not in ("exec", "host")}
                                                                       for t in v["trials"]]})
                  for k, v in out["gates"].items() if k != "iii_latency"}, indent=1, default=str)[:20000])
print("LATENCY:", json.dumps(lat, indent=1, default=str)[:6000])
print("GATES:", {k: v.get("pass") for k, v in out["gates"].items()})
if a.out:
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
