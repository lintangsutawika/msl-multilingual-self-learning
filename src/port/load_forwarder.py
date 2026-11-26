"""Load test of the capturing forwarder (local mode): N concurrent synthetic agent sessions, each a sequence of chat
completions with a growing history and tools, through the forwarder to an upstream (src/port/stub_llm.py).

    python src/port/load_forwarder.py --url http://127.0.0.1:30210 --endpoint-env <run dir>/endpoint.env --sessions 256 --turns 20 \
        --history-kb 40 --spool <spool dir> --tag lt256

Reports requests/s, end-to-end latency percentiles (subtract the stub's --delay for the forwarder's own overhead),
errors by status, and whether every call reached the spool (one line per call, per session file).
"""
import argparse
import asyncio
import json
import os
import random
import statistics
import time

import httpx

TOOLS = [{"type": "function", "function": {"name": "terminal", "description": "Run a shell command.", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "finish", "description": "Finish.", "parameters": {
        "type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}}}]


async def session(client, a, sid, lat, errs):
    trial = f"{a.tag}__{sid:05d}"
    msgs = [{"role": "system", "content": "You are an ML engineer. " + "x " * 200},
            {"role": "user", "content": "Solve the task; write /workspace/predictions.csv."}]
    filler = ("lorem ipsum dolor sit amet " * 40)
    for t in range(a.turns):
        body = {"model": "qwen3.5-9B", "messages": msgs, "tools": TOOLS, "temperature": 1.0}
        t0 = time.monotonic()
        try:
            r = await client.post(f"{a.url}/sessions/{trial}/v1/chat/completions", json=body,
                                  headers={"authorization": f"Bearer {a.secret}"})
            lat.append(time.monotonic() - t0)
            if r.status_code != 200:
                errs[r.status_code] = errs.get(r.status_code, 0) + 1
                continue
            msg = r.json()["choices"][0]["message"]
        except Exception as e:
            errs[type(e).__name__] = errs.get(type(e).__name__, 0) + 1
            continue
        msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": msg.get("tool_calls") or []})
        for tc in msg.get("tool_calls") or []:
            out = filler * max(1, int(a.history_kb * 1024 / a.turns / len(filler)))
            if t == a.turns // 2:
                out += "\nscore=0.5"
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
        if not msg.get("tool_calls"):
            msgs.append({"role": "user", "content": "continue"})
        if a.think:
            await asyncio.sleep(random.random() * a.think)


async def main_async(a):
    lat, errs = [], {}
    limits = httpx.Limits(max_connections=a.sessions * 2, max_keepalive_connections=a.sessions * 2)
    async with httpx.AsyncClient(timeout=a.timeout, limits=limits) as client:
        t0 = time.monotonic()
        await asyncio.gather(*(session(client, a, i, lat, errs) for i in range(a.sessions)))
        el = time.monotonic() - t0
    q = sorted(lat)
    pct = lambda p: round(q[min(len(q) - 1, int(p * len(q)))], 3) if q else None
    out = {"sessions": a.sessions, "turns": a.turns, "history_kb": a.history_kb, "requests": len(lat),
           "elapsed_s": round(el, 1), "rps": round(len(lat) / el, 1), "lat_p50": pct(0.5), "lat_p95": pct(0.95),
           "lat_p99": pct(0.99), "lat_max": pct(1.0), "lat_mean": round(statistics.mean(q), 3) if q else None,
           "errors": errs}
    if a.spool:
        await asyncio.sleep(2)
        lines = files = 0
        for i in range(a.sessions):
            f = os.path.join(a.spool, f"{a.tag}__{i:05d}.jsonl")
            if os.path.exists(f):
                files += 1
                lines += sum(1 for _ in open(f))
        out.update(spool_files=files, spool_lines=lines, spool_expected=a.sessions * a.turns)
    print(json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--endpoint-env", required=True, help="the client's RUN_DIR/endpoint.env (RELAY_SECRET; never printed)")
    ap.add_argument("--sessions", type=int, default=100)
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--history-kb", type=float, default=40, help="tool output added over a session, KB")
    ap.add_argument("--think", type=float, default=0.0, help="random pause between calls (tool execution), s")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--spool", default="")
    ap.add_argument("--tag", default="loadtest")
    a = ap.parse_args()
    a.secret = next(l.split("=", 1)[1].strip() for l in open(a.endpoint_env) if l.startswith("RELAY_SECRET="))
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
