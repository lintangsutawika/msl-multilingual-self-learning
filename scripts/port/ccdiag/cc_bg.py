"""How do Claude Code runs run long jobs, and what kills them? (read-only)

Usage: python3 cc_bg.py RUN [RUN ...]
Per run, from agent/claude-code.jsonl: Bash calls (run_in_background, timeout values, nohup/& launches),
user-side texts (tool results, task notifications) saying a command was stopped at its background time limit, timed
out, or reaped for memory pressure; per trial counts with the medal.
"""
import collections, glob, json, os, re, sys
from multiprocessing import Pool

RUNS = "/groups/gai51740/aci18914wh/msl/runs"
PAT = {"bg_time_limit": "background time limit", "timed_out": re.compile(r"[Cc]ommand timed out|timed out after"),
       "mem_reap": "running low on memory", "killed": re.compile(r"\bKilled\b"),
       "bg_started": re.compile(r"Command running in background with ID|running in background")}
NOHUP = re.compile(r"\bnohup\b|&\s*$|&\s*(echo|disown|sleep|;)|setsid")


def texts(content):
    if isinstance(content, str):
        yield content
        return
    for c in content or []:
        if not isinstance(c, dict):
            continue
        if c.get("type") == "text":
            yield c.get("text") or ""
        elif c.get("type") == "tool_result":
            yield from texts(c.get("content"))


def trial(tdir):
    o = collections.Counter()
    try:
        g = json.load(open(f"{tdir}/verifier/grade.json"))
        medal = g.get("medal") if g.get("valid_submission") else "none"
    except Exception:
        medal = "nograde"
    tmo = collections.Counter()
    ex = {}
    try:
        for l in open(f"{tdir}/agent/claude-code.jsonl", errors="ignore"):
            try:
                d = json.loads(l)
            except Exception:
                continue
            if d.get("type") == "assistant" and not d.get("parent_tool_use_id"):
                for b in (d.get("message") or {}).get("content") or []:
                    if b.get("type") == "tool_use" and b.get("name") == "Bash":
                        i = b.get("input") or {}
                        o["bash"] += 1
                        if i.get("run_in_background"):
                            o["run_in_background"] += 1
                            tmo[int(i.get("timeout") or 0) // 60000] += 1
                        if NOHUP.search(i.get("command") or ""):
                            o["nohup_or_amp"] += 1
            elif d.get("type") == "user":
                for t in texts((d.get("message") or {}).get("content")):
                    for k, p in PAT.items():
                        if (p in t) if isinstance(p, str) else p.search(t):
                            o[k] += 1
                            ex.setdefault(k, t[:300])
    except OSError:
        pass
    return os.path.basename(os.path.dirname(tdir)), medal, o, tmo, ex


def main():
    for run in sys.argv[1:]:
        ts = [t.rstrip("/") for t in sorted(glob.glob(f"{RUNS}/{run}/trials/*/*/")) if os.path.isfile(f"{t}/config.json")]
        with Pool(int(os.environ.get("NPROC", "24"))) as p:
            rows = p.map(trial, ts)
        tot, tmo, ex = collections.Counter(), collections.Counter(), {}
        for _, _, o, t, e in rows:
            tot.update(o)
            tmo.update(t)
            for k, v in e.items():
                ex.setdefault(k, v)
        print(f"\n######## {run}: {len(rows)} trials")
        print("totals:", dict(tot))
        print("run_in_background timeout (min, 0 = unset):", dict(sorted(tmo.items())))
        for k, v in ex.items():
            print(f"  example {k}: {v!r}")
        hit = [r for r in rows if r[2]["bg_time_limit"]]
        print(f"trials with a bg-time-limit stop: {len(hit)}; medals among them "
              f"{sum(r[1] not in ('none', 'nograde') for r in hit)}; others' medals "
              f"{sum(r[1] not in ('none', 'nograde') for r in rows if r not in hit)} of {len(rows) - len(hit)}")
        for name, medal, o, _, _ in rows:
            print(f"  {name[:48]:48s} {medal:8s} bg={o['run_in_background']:4d} nohup={o['nohup_or_amp']:4d} "
                  f"bglimit={o['bg_time_limit']:3d} timedout={o['timed_out']:3d} memreap={o['mem_reap']:2d}")


if __name__ == "__main__":
    main()
