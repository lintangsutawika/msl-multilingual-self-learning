"""Per-trial failure diagnosis of the Claude Code Lite evals (litecc-*).

Usage: python3 cc_diag.py RUN [RUN ...] > out.txt
Per trial: harbor exception + cc_runner rc, how the runner's run ended (stop reason, continues, time left),
whether the agent's own last command was a broad kill (self-kill), memory-watchdog kills on the trial's pod
(fleet host logs) and whether one coincides with the runner's death, unrecognized_model warnings, grade.
"""
import collections, datetime as dt, glob, json, os, re, sys

RUNS = "/groups/gai51740/aci18914wh/msl/runs"
FLEETS = os.path.expanduser("~/hf-dev/sandboxhosts/state")
JST = dt.timezone(dt.timedelta(hours=9))
KILL_RE = re.compile(r"\b(kill|pkill|killall)\b")
BROAD_RE = re.compile(r"/proc|python|pkill|killall|kill\s+(-9\s+)?-1\b|\$\(ps|ps (-e|aux)|xargs\s+kill|pgrep")
WD_RE = re.compile(r"^(\S+ \S+),\d+ WARNING hpc_sandbox\.sandbox: sandbox (hpcsb-[0-9a-f]+): hpc-sandbox: memory limit "
                   r"exceeded \(PSS (\d+) > (\d+) bytes\); killed pid (\d+)(?: and (\d+) descendant\(s\))? using (\d+) bytes")


def ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() if s else None


def watchdog_kills(run):
    out = collections.defaultdict(list)
    for f in glob.glob(f"{FLEETS}/sbh-litecc-{run}/logs/host*.log"):
        for line in open(f, errors="ignore"):
            m = WD_RE.match(line)
            if m:
                t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=JST).timestamp()
                out[m.group(2)].append({"t": t, "procs": 1 + int(m.group(6) or 0), "gb": int(m.group(7)) / 1e9})
    return out


def last_commands(cj, n=3):
    cmds = []
    if not os.path.isfile(cj):
        return cmds
    for l in open(cj, errors="ignore"):
        if '"tool_use"' not in l:
            continue
        try:
            d = json.loads(l)
        except Exception:
            continue
        for c in (d.get("message") or {}).get("content") or []:
            if isinstance(c, dict) and c.get("type") == "tool_use":
                inp = c.get("input") or {}
                cmds.append((c.get("name"), str(inp.get("command") or inp.get("file_path") or inp)[:400]))
    return cmds[-n:]


def trial(tdir, wd):
    o = {"trial": os.path.basename(os.path.dirname(tdir)), "task": os.path.basename(os.path.dirname(tdir)).split("__")[0]}
    try:
        g = json.load(open(f"{tdir}/verifier/grade.json"))
        o["valid"] = bool(g.get("valid_submission"))
        o["medal"] = g.get("medal") if o["valid"] else "none"
    except Exception:
        o["valid"], o["medal"], o["nograde"] = False, "none", True
    r = json.load(open(f"{tdir}/result.json"))
    e = r.get("exception_info") or {}
    o["exc"] = e.get("exception_type") if isinstance(e, dict) else str(e)[:40]
    msg = (e.get("exception_message") or "") if isinstance(e, dict) else ""
    m = re.search(r"cc_runner exited (-?\d+)", msg)
    o["rc"] = int(m.group(1)) if m else None
    ae = r.get("agent_execution") or {}
    o["agent_s"] = (ts(ae.get("finished_at")) - ts(ae.get("started_at"))) if ae.get("finished_at") and ae.get("started_at") else None
    o["end_t"] = ts(ae.get("finished_at"))
    ev = []
    if os.path.isfile(f"{tdir}/agent/cc_runner.jsonl"):
        for l in open(f"{tdir}/agent/cc_runner.jsonl", errors="ignore"):
            try:
                ev.append(json.loads(l))
            except Exception:
                pass
    stop = next((x for x in reversed(ev) if x.get("event") == "stop"), None)
    o["stop"] = stop.get("reason") if stop else ("(runner died)" if ev else "(no runner log)")
    o["continues"] = len([x for x in ev if x.get("event") == "continue"])
    o["steps"] = max([x.get("steps", 0) for x in ev] or [0])
    start = next((x for x in ev if x.get("event") == "start"), None)
    budget = (start or {}).get("budget_s") or 43200
    last_t = ev[-1]["ts"] if ev else None
    o["runner_elapsed_h"] = ((last_t - start["ts"]) / 3600) if start and last_t else None
    if stop and stop.get("reason") == "continues":
        o["left_at_cap_h"] = (budget - stop.get("elapsed_s", 0)) / 3600
    segs = [x for x in ev if x.get("event") == "segment_end"]
    o["seg_rc"] = collections.Counter(x.get("rc") for x in segs)
    o["seg_results"] = collections.Counter((x.get("result") or {}).get("stop_reason") for x in segs)
    o["one_step_segs"] = sum(1 for x in segs if (x.get("new_steps") or 0) <= 2)
    cmds = last_commands(f"{tdir}/agent/claude-code.jsonl")
    o["last_cmds"] = cmds
    lastc = cmds[-1][1] if cmds else ""
    o["self_kill"] = bool(KILL_RE.search(lastc) and BROAD_RE.search(lastc))
    o["any_kill_last3"] = any(KILL_RE.search(c) for _, c in cmds)
    pod = None
    jl = f"{os.path.dirname(tdir)}/job.log"
    if os.path.isfile(jl):
        m = re.search(r"pod (hpcsb-[0-9a-f]+) on fleet", open(jl, errors="ignore").read())
        pod = m.group(1) if m else None
    o["pod"] = pod
    kills = wd.get(pod, [])
    o["wd_kills"] = len(kills)
    o["wd_at_death"] = bool(o["end_t"] and any(abs(k["t"] - o["end_t"]) < 120 for k in kills))
    o["wd_kill_detail"] = [(round((k["t"] - (start or {}).get("ts", k["t"])) / 3600, 2), k["procs"], round(k["gb"]))
                           for k in kills]
    se = f"{tdir}/agent/claude-stderr.txt"
    o["unrec"] = open(se, errors="ignore").read().count("unrecognized_model") if os.path.isfile(se) else 0
    return o


def main():
    for run in sys.argv[1:]:
        wd = watchdog_kills(run)
        rows = [trial(t.rstrip("/"), wd) for t in sorted(glob.glob(f"{RUNS}/{run}/trials/*/*/"))
                if os.path.isfile(os.path.join(t, "config.json"))]
        n = len(rows)
        print(f"\n######## {run}: {n} trials; any medal {sum(r['medal'] != 'none' for r in rows)}; "
              f"no grade {sum(bool(r.get('nograde')) for r in rows)}")
        print("exceptions:", dict(collections.Counter((r["exc"], r["rc"]) for r in rows)))
        print("runner stop reasons:", dict(collections.Counter(r["stop"] for r in rows)))
        print("watchdog kill events on this eval's pods:", sum(len(v) for v in wd.values()), "on", len(wd), "pods")
        dead = [r for r in rows if r["rc"] is not None]
        print(f"\n-- runner killed (harbor RuntimeError, cc_runner rc != 0): {len(dead)}")
        for r in dead:
            print(f"  {r['trial']:52s} rc={r['rc']} agent={r['agent_s'] / 3600 if r['agent_s'] else -1:.2f}h steps={r['steps']} "
                  f"self_kill={r['self_kill']} wd_at_death={r['wd_at_death']} wd_kills={r['wd_kill_detail']} graded={not r.get('nograde')}")
            for name, c in r["last_cmds"][-2:]:
                print(f"      {name}: {c[:260]!r}")
        cls = collections.Counter()
        for r in dead:
            k = ("self-kill (agent's broad kill)" if r["self_kill"] else
                 "memory watchdog" if r["wd_at_death"] else "other")
            cls[(k, r["rc"])] += 1
        print("  classified:", dict(cls))
        cap = [r for r in rows if r["stop"] == "continues"]
        print(f"\n-- stopped by the continuation cap: {len(cap)}; hours left at stop: "
              f"{sorted(round(r['left_at_cap_h'], 1) for r in cap)}; medals among them: {sum(r['medal'] != 'none' for r in cap)}")
        print("   segment end reasons (all trials):", dict(sum((r["seg_results"] for r in rows), collections.Counter())))
        print("   segments with <=2 new steps:", sum(r["one_step_segs"] for r in rows))
        to = [r for r in rows if r["exc"] == "AgentTimeoutError"]
        print(f"\n-- AgentTimeoutError: {len(to)}; graded {sum(not r.get('nograde') for r in to)}; medals "
              f"{sum(r['medal'] != 'none' for r in to)}; runner stop reasons {dict(collections.Counter(r['stop'] for r in to))}")
        wdt = [r for r in rows if r["wd_kills"]]
        print(f"\n-- trials with any watchdog kill: {len(wdt)}; of which runner died at a kill: "
              f"{sum(r['wd_at_death'] for r in wdt)}; medals {sum(r['medal'] != 'none' for r in wdt)}")
        print(f"\n-- unrecognized_model warnings: {sum(r['unrec'] > 0 for r in rows)}/{n} trials "
              f"(total {sum(r['unrec'] for r in rows)}); one per claude start")
        print("\n-- per trial: trial | exc rc | stop | cont | steps | runner h | wd kills | medal")
        for r in rows:
            print(f"  {r['trial']:52s} {str(r['exc']):18s} {str(r['rc']):5s} {r['stop']:16s} {r['continues']:3d} "
                  f"{r['steps']:5d} {r['runner_elapsed_h'] or 0:5.1f} {r['wd_kills']:2d} {r['medal']}")


if __name__ == "__main__":
    main()
