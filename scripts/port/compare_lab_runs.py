"""Compare two lab-format eval runs (installed lab agent vs the external LabAgent, or any two), read only.

    python scripts/port/compare_lab_runs.py RUN_A RUN_B --out OUT_DIR [--procs 16]

Per trial and overall, from the trial dirs (the lab's trajectory dict: agent/trajectory.json, or the external agent's
root ATIF extra.lab), the per-experiment OpenHands event dumps (agent/expNN/events.jsonl | agent/lab/expNN/events.jsonl),
the verifier's grade.json and the forwarder's spool (one file per trial, or per <trial>.<tag> conversation):
  experiments    count, steps (agent calls), seconds, how they ended (submit / auto-submit / time / steps / agent /
                 crash), nudges, watchdog, status errors
  timing         per model call: latency (spool latency_s), prompt / completion tokens; the time between a call's end
                 and the next call's start of the same conversation (= tool execution + harness overhead)
  validations    calls whose tool call runs `validate`; condenser calls (a spool record whose system prompt differs
                 from the conversation's main one)
  selector       ran / skipped / nominated, nominee == best-validation pick, final answer, grade score vs bestval
  errors         event-text markers (AgentErrorEvent, tool errors, terminal resets, file-editor failures, timeouts)
  prompts        the first system prompt and first user prompt of exp01 per trial (for diffing)
Writes OUT_DIR/summary.json, OUT_DIR/trials.jsonl, OUT_DIR/report.txt and OUT_DIR/prompts/<run>/<task>.{system,user}.txt.
No answers or keys are read or printed.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

MARKERS = {
    "agent_error_event": r'"type": "AgentErrorEvent"',
    "condensation": r'"type": "Condensation"',
    "terminal_reset": r"Terminal session has been reset|terminal session was reset",
    "no_new_output": r"has no new output after",
    "hard_timeout": r"The command timed out after",
    "fe_failed": r"the file editor failed in the sandbox",
    "experiment_over": r"\[lab\] this experiment is over",
    "time_note": r"\[lab\] About \d+ minute",
    "time_is_up": r"TIME IS UP",
    "traceback": r"Traceback \(most recent call last\)",
    "cuda_oom": r"CUDA out of memory|OutOfMemoryError",
    "killed": r"\bKilled\b",
    "not_executed_prev_running": r"is NOT executed. The previous command is still running",
}


def lab_dict(trial_dir: Path) -> dict:
    try:
        t = json.loads((trial_dir / "agent" / "trajectory.json").read_text())
    except Exception:
        return {}
    if "schema_version" in t:
        return (t.get("extra") or {}).get("lab") or {}
    return t


def events_files(trial_dir: Path) -> dict[str, Path]:
    out = {}
    for base in (trial_dir / "agent", trial_dir / "agent" / "lab"):
        for f in base.glob("*/events.jsonl"):
            out[f.parent.name] = f
    return out


def first_prompts(f: Path) -> tuple[str, str]:
    sysp = userp = ""
    try:
        with open(f) as fh:
            for line in fh:
                e = json.loads(line)
                if e["type"] == "SystemPromptEvent" and not sysp:
                    sysp = e["text"]
                elif e["type"] == "MessageEvent" and not userp and "(user)" in e["text"][:60]:
                    userp = e["text"]
                if sysp and userp:
                    break
    except Exception:
        pass
    return sysp, userp


def marker_counts(files: dict[str, Path]) -> dict:
    c = Counter()
    types = Counter()
    for f in files.values():
        try:
            for line in open(f):
                try:
                    types[json.loads(line)["type"]] += 1
                except Exception:
                    pass
                for k, rx in MARKERS.items():
                    if re.search(rx, line):
                        c[k] += 1
        except Exception:
            pass
    return {"markers": dict(c), "event_types": dict(types)}


def spool_stats(files: list[Path]) -> dict:
    """Per conversation (spool file): calls, latency, tokens, tool gaps, validate calls, condenser-like calls."""
    lat, ptok, ctok, gaps, n, nval, ncond, fin = [], [], [], [], 0, 0, 0, Counter()
    for f in files:
        recs = []
        try:
            for line in open(f):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("capture_gap"):
                    continue
                recs.append((r.get("ts") or 0, r.get("latency_s") or 0, (r.get("usage") or {}).get("prompt_tokens"),
                             (r.get("usage") or {}).get("completion_tokens"), r.get("system_hash"),
                             bool(r.get("calls_validate")), r.get("finish_reason")))
        except Exception:
            continue
        recs.sort()
        main = Counter(x[4] for x in recs).most_common(1)[0][0] if recs else None
        for i, (ts, l, p, c, sh, v, fr) in enumerate(recs):
            n += 1
            lat.append(l)
            if p:
                ptok.append(p)
            if c:
                ctok.append(c)
            nval += v
            ncond += sh != main
            fin[fr] += 1
            if i:
                prev_end = recs[i - 1][0]
                gaps.append(max(0.0, (ts - l) - prev_end))
    q = lambda v, p: (sorted(v)[int(p * (len(v) - 1))] if v else None)
    return {"calls": n, "lat_mean": st.mean(lat) if lat else None, "lat_p50": q(lat, .5), "lat_p90": q(lat, .9),
            "lat_sum": sum(lat), "prompt_tok_mean": st.mean(ptok) if ptok else None, "prompt_tok_p90": q(ptok, .9),
            "completion_tok_mean": st.mean(ctok) if ctok else None, "gap_p50": q(gaps, .5), "gap_mean":
            st.mean(gaps) if gaps else None, "gap_sum": sum(gaps), "validate_calls": nval, "condenser_like": ncond,
            "finish": dict(fin)}


def trial_row(args) -> dict:
    run, tdir_s = args
    run, tdir = Path(run), Path(tdir_s)
    trial = tdir.parent.name
    task = trial.split("__")[0]
    lab = lab_dict(tdir)
    exps = lab.get("experiments") or {}
    sel = lab.get("selection") or {}
    final = lab.get("final") or {}
    try:
        g = json.loads((tdir / "verifier" / "grade.json").read_text())
    except Exception:
        g = {}
    try:
        res = json.loads((tdir / "result.json").read_text())
    except Exception:
        res = {}
    ae = (res.get("agent_execution") or {})
    ends = Counter()
    for v in exps.values():
        if v.get("submitted"):
            ends["submit"] += 1
        elif v.get("auto_submitted"):
            ends[f"auto:{v.get('ended_by')}"] += 1
        else:
            ends[f"nosub:{v.get('ended_by')}"] += 1
    ev = events_files(tdir)
    sp = sorted((run / "spool").glob(f"{trial}.jsonl")) + sorted((run / "spool").glob(f"{trial}.*.jsonl"))
    row = {"run": run.name, "trial": trial, "task": task, "n_exp": len(exps),
           "calls": sum(v.get("calls") or 0 for v in exps.values()),
           "exp_seconds": [v.get("seconds") for v in exps.values()],
           "exp_calls": [v.get("calls") for v in exps.values()],
           "ends": dict(ends), "nudges": sum(v.get("nudges") or 0 for v in exps.values()),
           "warned": sum(bool(v.get("warned")) for v in exps.values()),
           "watchdog": Counter(v.get("watchdog") for v in exps.values() if v.get("watchdog")),
           "status_errors": [v.get("status") for v in exps.values() if (v.get("status") or "ok") != "ok"][:5],
           "records": len(lab.get("store") or []),
           "submitted_records": sum(1 for r in lab.get("store") or [] if r.get("status") == "submitted"),
           "selector": {"ran": bool(sel) and not sel.get("skipped"), "skipped": sel.get("skipped"),
                        "nominee": sel.get("nominee"), "best_val": sel.get("best_val"),
                        "nominee_is_bestval": sel.get("nominee") is not None and sel.get("nominee") == sel.get("best_val"),
                        "n_cands": len(sel.get("candidates") or []),
                        "cand_scores_distinct": len({c.get("score") for c in sel.get("candidates") or []}),
                        "ended_by": sel.get("ended_by"), "calls": sel.get("calls"), "seconds": sel.get("seconds")},
           "final": {"id": final.get("id"), "how": final.get("how"), "bestval_id": (final.get("bestval") or {}).get("id")},
           "grade": {"score": g.get("score"), "medal": g.get("medal"), "above_median": g.get("above_median"),
                     "bestval_score": (g.get("bestval") or {}).get("score") if isinstance(g.get("bestval"), dict) else None,
                     "bestval_medal": (g.get("bestval") or {}).get("medal") if isinstance(g.get("bestval"), dict) else None,
                     "bestval_graded_separately": isinstance(g.get("bestval"), dict)},
           "agent_wall_s": None, "exception": (res.get("exception_info") or {}).get("exception_type"),
           "events": marker_counts(ev), "spool": spool_stats(sp), "exec": lab.get("exec", {}).get("all") if lab.get("exec") else None}
    try:
        from datetime import datetime
        row["agent_wall_s"] = (datetime.fromisoformat(ae["finished_at"]) - datetime.fromisoformat(ae["started_at"])).total_seconds()
    except Exception:
        pass
    e1 = ev.get("exp01")
    row["_prompts"] = first_prompts(e1) if e1 else ("", "")
    return row


def summarize(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["run"]].append(r)
    out = {}
    for run, rs in by.items():
        ends = Counter()
        mk = Counter()
        for r in rs:
            ends.update(r["ends"])
            mk.update(r["events"]["markers"])
        sec = [s for r in rs for s in r["exp_seconds"] if s]
        cl = [c for r in rs for c in r["exp_calls"] if c is not None]
        lat = [r["spool"]["lat_p50"] for r in rs if r["spool"]["lat_p50"] is not None]
        gap = [r["spool"]["gap_p50"] for r in rs if r["spool"]["gap_p50"] is not None]
        sel = [r["selector"] for r in rs]
        out[run] = {
            "trials": len(rs), "experiments_per_trial": st.mean(r["n_exp"] for r in rs),
            "exp_seconds_median": st.median(sec) if sec else None, "exp_calls_median": st.median(cl) if cl else None,
            "calls_per_trial": st.mean(r["calls"] for r in rs),
            "seconds_per_call_median": st.median(s / c for s, c in zip(sec, cl) if c) if sec else None,
            "ends": dict(ends), "nudges": sum(r["nudges"] for r in rs),
            "validate_calls_per_trial": st.mean(r["spool"]["validate_calls"] for r in rs),
            "condenser_like_per_trial": st.mean(r["spool"]["condenser_like"] for r in rs),
            "model_latency_p50_median": st.median(lat) if lat else None,
            "tool_gap_p50_median": st.median(gap) if gap else None,
            "prompt_tokens_mean": st.mean(r["spool"]["prompt_tok_mean"] for r in rs if r["spool"]["prompt_tok_mean"]),
            "completion_tokens_mean": st.mean(r["spool"]["completion_tok_mean"] for r in rs if r["spool"]["completion_tok_mean"]),
            "markers": dict(mk),
            "selector_ran": sum(s["ran"] for s in sel), "selector_skipped": sum(bool(s["skipped"]) for s in sel),
            "nominated": sum(s["nominee"] is not None for s in sel),
            "nominee_is_bestval": sum(s["nominee_is_bestval"] for s in sel),
            "cands_all_same_score": sum(s["n_cands"] > 1 and s["cand_scores_distinct"] == 1 for s in sel),
            "final_differs_from_bestval": sum(r["final"]["id"] is not None and r["final"]["id"] != r["final"]["bestval_id"]
                                              for r in rs),
            "bestval_graded_separately": sum(r["grade"]["bestval_graded_separately"] for r in rs),
            "grade_score_eq_bestval": sum(r["grade"]["score"] == r["grade"]["bestval_score"] for r in rs),
            "exceptions": dict(Counter(r["exception"] for r in rs if r["exception"])),
            "agent_wall_s_mean": st.mean(r["agent_wall_s"] for r in rs if r["agent_wall_s"]) if any(r["agent_wall_s"] for r in rs) else None,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(r, str(t)) for r in a.runs for t in sorted(Path(r).glob("trials/*/*")) if t.is_dir()]
    with ProcessPoolExecutor(a.procs) as ex:
        rows = list(ex.map(trial_row, jobs))
    for r in rows:
        sysp, userp = r.pop("_prompts")
        d = out / "prompts" / r["run"]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{r['trial']}.system.txt").write_text(sysp)
        (d / f"{r['trial']}.user.txt").write_text(userp)
    with open(out / "trials.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    s = summarize(rows)
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=str))
    # per task: experiments, calls, medal
    lines = []
    tasks = sorted({r["task"] for r in rows})
    runs = [Path(x).name for x in a.runs]
    lines.append("task | " + " | ".join(f"{x}: n_exp calls med_exp_s medals(final/bestval)" for x in runs))
    for t in tasks:
        cells = []
        for run in runs:
            rs = [r for r in rows if r["task"] == t and r["run"] == run]
            sec = [s for r in rs for s in r["exp_seconds"] if s]
            cells.append(f"{st.mean(r['n_exp'] for r in rs):.1f} {st.mean(r['calls'] for r in rs):.0f} "
                         f"{st.median(sec) if sec else 0:.0f} "
                         f"{','.join(str(r['grade']['medal'])[:1] for r in rs)}/{','.join(str(r['grade']['bestval_medal'])[:1] for r in rs)}")
        lines.append(f"{t} | " + " | ".join(cells))
    (out / "report.txt").write_text(json.dumps(s, indent=1, default=str) + "\n\n" + "\n".join(lines) + "\n")
    print((out / "report.txt").read_text())


if __name__ == "__main__":
    main()
