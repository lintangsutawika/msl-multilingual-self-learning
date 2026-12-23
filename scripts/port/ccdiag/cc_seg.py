"""Why do Claude Code Lite runs fragment into hundreds of segments? Per-segment / per-call analysis (read-only).

Usage: python3 cc_seg.py OUTDIR RUN [RUN ...]   (e.g. litecc2-q36-base litecc-mlexpert)
Writes OUTDIR/<run>.summary.txt and OUTDIR/<run>.samples.jsonl. Sources per trial:
  agent/cc_runner.jsonl      segment start/end, new steps, result stop_reason, continue events
  agent/claude-code.jsonl    stream-json: per segment the last assistant message (tool_use or text only), usage,
                             compact boundaries, Bash run_in_background calls, text that looks like an unparsed tool call
  agent/claude-stderr.txt    "Background tasks still running ... stopping them" (print-mode bg-wait ceiling)
  spool/<trial>.jsonl        every model call: finish_reason, tool_calls, prompt/completion tokens, latency
"""
import collections, glob, json, os, re, statistics as st, sys
from multiprocessing import Pool

RUNS = "/groups/gai51740/aci18914wh/msl/runs"
TOOLTXT = re.compile(r"<tool_call>|<function=|<parameter=|</tool_call>")
BGSTOP = re.compile(r"Background tasks still running (.*?) after the last turn")


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def trial(args):
    run, tdir = args
    name = os.path.basename(os.path.dirname(tdir))
    o = {"trial": name}
    try:
        g = json.load(open(f"{tdir}/verifier/grade.json"))
        o["medal"] = g.get("medal") if g.get("valid_submission") else "none"
    except Exception:
        o["medal"] = "nograde"
    ev = []
    for l in open(f"{tdir}/agent/cc_runner.jsonl", errors="ignore"):
        try:
            ev.append(json.loads(l))
        except Exception:
            pass
    starts = {e["seg"]: e for e in ev if e.get("event") == "segment_start"}
    ends = {e["seg"]: e for e in ev if e.get("event") == "segment_end"}
    segs = []
    for s, e in sorted(ends.items()):
        b = starts.get(s)
        segs.append({"seg": s, "dur": e["ts"] - b["ts"] if b else None, "steps": e.get("new_steps", 0),
                     "stop": (e.get("result") or {}).get("stop_reason"), "subtype": (e.get("result") or {}).get("subtype"),
                     "rc": e.get("rc"), "killed": e.get("killed"), "t_start": b["ts"] if b else None, "t_end": e["ts"]})
    o["n_segments"] = len(segs)
    o["n_continue"] = sum(1 for e in ev if e.get("event") == "continue")
    start = next((e for e in ev if e.get("event") == "start"), None)
    t0 = start["ts"] if start else None
    last = ev[-1]["ts"] if ev else None
    o["wall_s"] = (last - t0) if t0 and last else None
    o["seg_time_s"] = sum(s["dur"] or 0 for s in segs)
    gaps = [segs[i + 1]["t_start"] - segs[i]["t_end"] for i in range(len(segs) - 1) if segs[i + 1]["t_start"]]
    o["gap_time_s"] = sum(gaps)
    o["steps"] = max([e.get("steps", 0) for e in ev] or [0])
    # transcript per segment
    per = collections.defaultdict(lambda: {"last_types": None, "last_text": "", "bg": 0, "bash": 0, "tooltxt": 0,
                                           "compact": 0, "in_tok_first": None, "in_tok_last": None, "msgs": 0,
                                           "thinking_empty": 0, "thinking": 0, "notif": 0})
    cur_mid = {}
    try:
        for l in open(f"{tdir}/agent/claude-code.jsonl", errors="ignore"):
            try:
                d = json.loads(l)
            except Exception:
                continue
            s = d.get("_seg")
            p = per[s]
            t = d.get("type")
            if t == "system" and d.get("subtype") == "compact_boundary":
                p["compact"] += 1
            if t == "user":
                c = (d.get("message") or {}).get("content")
                txt = c if isinstance(c, str) else " ".join(x.get("text", "") for x in (c or []) if isinstance(x, dict) and x.get("type") == "text")
                if "task-notification" in txt or "<task_notification" in txt or "Background" in txt[:200]:
                    p["notif"] += 1
            if t == "assistant" and not d.get("parent_tool_use_id"):
                m = d.get("message") or {}
                mid = m.get("id")
                u = m.get("usage") or {}
                tok = (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0)
                if tok:
                    if p["in_tok_first"] is None:
                        p["in_tok_first"] = tok
                    p["in_tok_last"] = tok
                if cur_mid.get(s) != mid:
                    cur_mid[s] = mid
                    p["msgs"] += 1
                    p["last_types"] = []
                    p["last_text"] = ""
                for b in m.get("content") or []:
                    bt = b.get("type")
                    p["last_types"].append(bt)
                    if bt == "text":
                        p["last_text"] += b.get("text") or ""
                        if TOOLTXT.search(b.get("text") or ""):
                            p["tooltxt"] += 1
                    elif bt == "thinking":
                        p["thinking"] += 1
                        if not (b.get("thinking") or "").strip():
                            p["thinking_empty"] += 1
                    elif bt == "tool_use":
                        if b.get("name") == "Bash":
                            p["bash"] += 1
                            if (b.get("input") or {}).get("run_in_background"):
                                p["bg"] += 1
    except OSError:
        pass
    for sg in segs:
        p = per.get(sg["seg"]) or {}
        sg["last_types"] = p.get("last_types")
        sg["last_text"] = (p.get("last_text") or "")[-300:]
        for k in ("bg", "bash", "tooltxt", "compact", "in_tok_first", "in_tok_last", "msgs", "thinking", "thinking_empty", "notif"):
            sg[k] = p.get(k)
    o["segs"] = segs
    try:
        se = open(f"{tdir}/agent/claude-stderr.txt", errors="ignore").read()
        o["bg_ceiling_stops"] = len(BGSTOP.findall(se))
        o["bg_ceiling_example"] = (BGSTOP.search(se).group(0) if BGSTOP.search(se) else None)
    except OSError:
        o["bg_ceiling_stops"] = None
    # spool
    calls = []
    sp = f"{RUNS}/{run}/spool/{name}.jsonl"
    if os.path.isfile(sp):
        for l in open(sp, errors="ignore"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            ac = r.get("assistant_content") or ""
            calls.append({"ts": r.get("ts"), "lat": r.get("latency_s"), "fin": r.get("finish_reason"),
                          "ntool": len(r.get("tool_calls") or []), "ptok": len(r.get("prompt_token_ids") or []),
                          "ctok": len(r.get("response_token_ids") or []), "nmsg": r.get("n_messages"),
                          "rtok": (r.get("usage") or {}).get("reasoning_tokens"), "tooltxt": bool(TOOLTXT.search(ac)),
                          "content_tail": ac[-200:], "sys": r.get("system_hash")})
    o["calls"] = calls
    return run, o


def summarize(run, rows, out):
    L = []
    P = lambda *a: L.append(" ".join(str(x) for x in a))
    segs = [s for r in rows for s in r["segs"]]
    calls = [c for r in rows for c in r["calls"]]
    n = len(rows)
    P(f"######## {run}: {n} trials, medals {collections.Counter(r['medal'] for r in rows)}")
    P(f"segments: total {len(segs)}, per trial median {q([r['n_segments'] for r in rows], .5)}, "
      f"p90 {q([r['n_segments'] for r in rows], .9)}, max {max(r['n_segments'] for r in rows)}")
    P(f"steps per segment: {dict(sorted(collections.Counter(min(s['steps'], 10) for s in segs).items()))} (10 = >=10)")
    durs = [s["dur"] for s in segs if s["dur"] is not None]
    P(f"segment wall time s: median {q(durs, .5):.0f}, p10 {q(durs, .1):.0f}, p90 {q(durs, .9):.0f}; "
      f"segments lasting 590-700 s: {sum(590 <= d <= 700 for d in durs)}")
    P(f"segment end reason: {dict(collections.Counter(s['stop'] for s in segs))}; subtype {dict(collections.Counter(s['subtype'] for s in segs))}; "
      f"rc {dict(collections.Counter(s['rc'] for s in segs))}")
    P(f"last assistant message of a segment: {dict(collections.Counter(tuple(s['last_types'] or []) for s in segs).most_common(8))}")
    P(f"segments ending with a tool_use in the last message: {sum('tool_use' in (s['last_types'] or []) for s in segs)}")
    P(f"text blocks that look like unparsed tool calls: {sum(s['tooltxt'] or 0 for s in segs)}; spool calls with tool-call "
      f"markup in content: {sum(c['tooltxt'] for c in calls)}")
    P(f"thinking blocks {sum(s['thinking'] or 0 for s in segs)}, empty {sum(s['thinking_empty'] or 0 for s in segs)}")
    P(f"Bash calls {sum(s['bash'] or 0 for s in segs)}, with run_in_background {sum(s['bg'] or 0 for s in segs)}")
    P(f"print-mode bg-wait ceiling stops ('Background tasks still running ... stopping them'): total "
      f"{sum(r['bg_ceiling_stops'] or 0 for r in rows)} in {sum(bool(r['bg_ceiling_stops']) for r in rows)} trials; "
      f"example {next((r['bg_ceiling_example'] for r in rows if r['bg_ceiling_example']), None)}")
    P(f"task notifications seen in user turns: {sum(s['notif'] or 0 for s in segs)}")
    P(f"compact boundaries: {sum(s['compact'] or 0 for s in segs)}")
    # context continuity: input tokens at the start of a segment vs the end of the previous one
    drops, ratios = 0, []
    for r in rows:
        prev = None
        for s in r["segs"]:
            if prev and prev.get("in_tok_last") and s.get("in_tok_first"):
                ratios.append(s["in_tok_first"] / prev["in_tok_last"])
                drops += s["in_tok_first"] < 0.5 * prev["in_tok_last"]
            prev = s
    P(f"context at a segment's first call / previous segment's last call: median {q(ratios, .5)}, p10 {q(ratios, .1)}; "
      f"drops below half: {drops} of {len(ratios)}")
    wall = sum(r["wall_s"] or 0 for r in rows)
    st_ = sum(r["seg_time_s"] for r in rows)
    gp = sum(r["gap_time_s"] for r in rows)
    lat = sum(c["lat"] or 0 for c in calls)
    P(f"time: runner wall {wall / 3600:.0f} h total; inside segments {st_ / wall:.1%}; between segments {gp / wall:.1%}; "
      f"model latency (spool) {lat / wall:.1%}")
    # time inside short segments (<=2 steps)
    short = [s for s in segs if s["steps"] <= 2]
    P(f"short segments (<=2 steps): {len(short)} = {len(short) / max(len(segs), 1):.0%}; their wall time "
      f"{sum(s['dur'] or 0 for s in short) / max(st_, 1):.0%} of segment time")
    P(f"spool calls: {len(calls)}; finish {dict(collections.Counter(c['fin'] for c in calls))}; "
      f"stop-without-tool-calls {sum(c['fin'] == 'stop' and not c['ntool'] for c in calls)}; length {sum(c['fin'] == 'length' for c in calls)}")
    P(f"completion tokens: median {q([c['ctok'] for c in calls], .5)}, p90 {q([c['ctok'] for c in calls], .9)}; "
      f"reasoning tokens median {q([c['rtok'] or 0 for c in calls], .5)}; prompt tokens median {q([c['ptok'] for c in calls], .5)}, "
      f"p90 {q([c['ptok'] for c in calls], .9)}; latency median {q([c['lat'] or 0 for c in calls], .5)} s")
    P(f"system prompts seen: {dict(collections.Counter(c['sys'] for c in calls).most_common(4))}")
    P("\nper trial: trial | medal | segs | steps | wall h | in-seg h | gaps h | bg stops | spool calls")
    for r in sorted(rows, key=lambda r: r["trial"]):
        P(f"  {r['trial'][:48]:48s} {r['medal']:8s} {r['n_segments']:5d} {r['steps']:5d} {(r['wall_s'] or 0) / 3600:5.1f} "
          f"{r['seg_time_s'] / 3600:5.1f} {r['gap_time_s'] / 3600:5.2f} {r['bg_ceiling_stops']!s:>4s} {len(r['calls']):5d}")
    open(f"{out}/{run}.summary.txt", "w").write("\n".join(L) + "\n")
    with open(f"{out}/{run}.samples.jsonl", "w") as f:  # a few segments' endings, for reading
        for r in rows[:: max(1, len(rows) // 8)]:
            for s in r["segs"][:: max(1, len(r["segs"]) // 6)][:8]:
                f.write(json.dumps({"trial": r["trial"], **{k: s[k] for k in ("seg", "dur", "steps", "stop", "last_types", "last_text", "bg")}}) + "\n")


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    jobs = [(run, t.rstrip("/")) for run in runs for t in sorted(glob.glob(f"{RUNS}/{run}/trials/*/*/"))
            if os.path.isfile(os.path.join(t, "config.json")) and os.path.isfile(os.path.join(t, "agent", "cc_runner.jsonl"))]
    by = collections.defaultdict(list)
    with Pool(int(os.environ.get("NPROC", "24"))) as pool:
        for run, o in pool.imap_unordered(trial, jobs):
            by[run].append(o)
    for run in runs:
        summarize(run, by[run], out)


if __name__ == "__main__":
    main()
