"""Stub OpenAI-compatible model server for client smoke and load tests (no GPU, no model).

Each chat completion that offers tools gets a scripted tool call, chosen by how many assistant turns the history
already has:
  0: terminal `ls /workspace /workspace/public`
  1: terminal `cp <sample_submission> <predictions path> && validate <predictions path>` (the predictions path is the
     first /workspace/...predictions.csv in the user message, so the lab runner's per-experiment paths work too)
  2+: finish
Requests without tools get a short text answer. Responses carry SGLang's capture fields (prompt_token_ids,
response_token_ids, per-token logprobs) so the forwarder writes complete spool records. Token ids are fake but
deterministic (one per whitespace word), so a later prompt extends an earlier one as with a real tokenizer.

    python src/port/stub_llm.py --port 30999 [--delay 0.5] [--delay-jitter 0.5] [--api-key-file F]

/health, /v1/models, /v1/chat/completions (stream=true is answered as one SSE chunk), /stats (counts, in-flight).
"""
import os
from pathlib import Path
import argparse
import asyncio
import json
import random
import re
import time
import uuid
import zlib

from aiohttp import web

STATS = {"requests": 0, "in_flight": 0, "max_in_flight": 0, "t0": time.time()}
_PRED_RE = re.compile(r"(/workspace/[\w./-]*predictions\.csv)")


def ids(text: str) -> list[int]:
    return [zlib.crc32(w.encode()) % 151000 for w in text.split()]


def text_of(content) -> str:
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return content or ""


def fill_args(tool: dict, given: dict) -> dict:
    """given + a placeholder for every other required parameter (enum -> first value), so schemas with extra
    required fields (OpenHands' security_risk, summary, ...) validate."""
    params = (tool.get("function") or {}).get("parameters") or {}
    props = params.get("properties") or {}
    out = dict(given)
    for name in params.get("required") or []:
        if name in out:
            continue
        p = props.get(name) or {}
        if "enum" in p:
            out[name] = p["enum"][0]
        elif p.get("type") == "boolean":
            out[name] = False
        elif p.get("type") in ("integer", "number"):
            out[name] = 0
        elif p.get("type") == "array":
            out[name] = []
        else:
            out[name] = "stub"
    return out


def pick(tools: list, *names) -> dict | None:
    for want in names:
        for t in tools:
            n = (t.get("function") or {}).get("name", "")
            if n == want or want in n:
                return t
    return None


def script(messages: list, tools: list) -> tuple[str, list]:
    n_asst = sum(1 for m in messages if m.get("role") == "assistant")
    user = next((text_of(m.get("content")) for m in messages if m.get("role") == "user"), "")
    m = _PRED_RE.search(user)
    pred = m.group(1) if m else "/workspace/predictions.csv"
    term = pick(tools, "terminal", "bash", "execute")
    fin = pick(tools, "finish")
    if n_asst == 0 and term:
        name, args = term, {"command": "ls /workspace /workspace/public"}
    elif n_asst == 1 and term:
        name, args = term, {"command": f"mkdir -p $(dirname {pred}) && cp /workspace/public/sample_submission.csv {pred}"
                                       f" && validate {pred}"}
    elif fin:
        name, args = fin, {"message": "Done: submitted the sample submission."}
    else:
        return "Done.", []
    call = {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
            "function": {"name": name["function"]["name"], "arguments": json.dumps(fill_args(name, args))}}
    return f"Step {n_asst + 1}.", [call]


def make_app(a) -> web.Application:
    key = open(a.api_key_file).read().strip() if a.api_key_file else ""

    def authed(request) -> bool:
        return not key or request.headers.get("authorization", "") == f"Bearer {key}"

    async def health(request):
        return web.json_response({"ok": True})

    async def stats(request):
        el = time.time() - STATS["t0"]
        return web.json_response({**STATS, "elapsed_s": round(el, 1), "rps": round(STATS["requests"] / max(el, 1e-9), 2)})

    async def models(request):
        if not authed(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        return web.json_response({"object": "list", "data": [{"id": a.model, "object": "model", "owned_by": "stub"}]})

    async def chat(request):
        if not authed(request):
            return web.json_response({"error": {"message": "unauthorized"}}, status=401)
        body = await request.json()
        STATS["requests"] += 1
        STATS["in_flight"] += 1
        STATS["max_in_flight"] = max(STATS["max_in_flight"], STATS["in_flight"])
        try:
            delay = a.delay + random.random() * a.delay_jitter
            if delay > 0:
                await asyncio.sleep(delay)
            messages = body.get("messages") or []
            if os.environ.get("STUB_DUMP_DIR") and len(messages) <= 2:  # first call of a session: keep the prompt
                first = next((m for m in messages if m.get("role") == "user"), None)
                if first is not None:
                    Path(os.environ["STUB_DUMP_DIR"]).mkdir(parents=True, exist_ok=True)
                    (Path(os.environ["STUB_DUMP_DIR"]) / f"{time.time():.6f}.txt").write_text(text_of(first.get("content")))
            tools = body.get("tools") or []
            content, calls = script(messages, tools) if tools else ("Hi there, friend.", [])
            prompt = "\n".join(f"{m.get('role')}: {text_of(m.get('content'))}" for m in messages)
            p_ids = ids(prompt)
            resp_text = content + "".join(c["function"]["arguments"] for c in calls)
            r_ids = ids(resp_text) or [0]
            r_ids = (r_ids * (a.resp_tokens // len(r_ids) + 1))[:max(a.resp_tokens, len(r_ids))] if a.resp_tokens else r_ids
            choice = {"index": 0, "finish_reason": "tool_calls" if calls else "stop",
                      "message": {"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}}
            if body.get("logprobs"):
                choice["logprobs"] = {"content": [{"token": str(t), "logprob": -0.1, "bytes": [], "top_logprobs": []}
                                                  for t in r_ids]}
            if body.get("return_prompt_token_ids"):
                choice["prompt_token_ids"] = p_ids
            if body.get("return_token_ids"):
                choice["response_token_ids"] = r_ids
            out = {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
                   "model": body.get("model", a.model), "choices": [choice],
                   "usage": {"prompt_tokens": len(p_ids), "completion_tokens": len(r_ids),
                             "total_tokens": len(p_ids) + len(r_ids)}}
            if body.get("stream"):
                delta = {"role": "assistant", "content": content}
                if calls:
                    delta["tool_calls"] = [{**c, "index": i} for i, c in enumerate(calls)]
                chunk = {**out, "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": delta, "finish_reason": choice["finish_reason"]}]}
                payload = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
                return web.Response(text=payload, content_type="text/event-stream")
            return web.json_response(out)
        finally:
            STATS["in_flight"] -= 1

    app = web.Application(client_max_size=1 << 30)
    app.router.add_get("/health", health)
    app.router.add_get("/stats", stats)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat)
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30999)
    ap.add_argument("--model", default="qwen3.5-9B")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds per completion (emulates generation)")
    ap.add_argument("--delay-jitter", type=float, default=0.0, help="plus uniform [0, jitter) seconds")
    ap.add_argument("--resp-tokens", type=int, default=0, help="pad response ids/logprobs to this many tokens")
    a = ap.parse_args()
    web.run_app(make_app(a), host=a.host, port=a.port, access_log=None, backlog=4096)


if __name__ == "__main__":
    main()
