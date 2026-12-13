"""Anthropic Messages API <-> OpenAI chat completions, for Claude Code on the MSL SGLang pool.

The node forwarder (src/relay/node_forwarder.py) serves POST <session>/v1/messages with these functions: the Anthropic
request becomes ONE non-streaming chat completion that then takes the forwarder's normal path (pool request_defaults,
MAX_GEN_TOKENS cap, budget notes, spool capture, engine stickiness per trial), and the completion is turned back into
an Anthropic message -- as JSON, or, when the client asked for a stream (Claude Code always does), as the SSE event
sequence of a streamed message (sent in one piece once the completion is done).

Translation (what Claude Code sends -> what SGLang's qwen3_coder tool parser / qwen3 reasoning parser expect):
  system (str | text blocks)            -> one system message (cache_control etc. dropped); a system message in
                                           messages becomes a <system-reminder> user message (single_system)
  user text / image blocks              -> user message (text parts, image_url parts)
  user tool_result blocks               -> one tool message each (tool_call_id = tool_use_id), placed before the
                                           user's other content, in order
  assistant thinking blocks             -> reasoning_content (Qwen's chat template re-renders it with
                                           preserve_thinking); redacted_thinking dropped
  assistant text / tool_use             -> content / tool_calls (arguments = JSON of input)
  tools (custom, with input_schema)     -> function tools; server tools (web_search_*, ...) dropped
  tool_choice auto/any/tool/none        -> auto/required/{function}/none
  max_tokens, stop_sequences            -> max_tokens, stop
  temperature/top_p/top_k, thinking,    -> dropped: sampling is the pool's model-card request_defaults (applied by the
  metadata, betas, context_management      forwarder) and Qwen3.6 thinks by default
Response: reasoning_content -> thinking block (empty signature), content -> text block (if non-empty), tool_calls ->
tool_use blocks (unparseable arguments -> {"_raw_arguments": "..."}), finish_reason stop/length/tool_calls ->
stop_reason end_turn/max_tokens/tool_use, usage prompt/completion tokens -> input/output tokens.
Stdlib only (tests and the forwarder import it without litellm).
"""
from __future__ import annotations

import json
import uuid

DROP_TOOL_TYPES_PREFIX = ("web_search", "web_fetch", "code_execution", "computer", "text_editor", "bash_2", "memory")


def _text_of(block) -> str:
    if isinstance(block, str):
        return block
    if isinstance(block, dict) and block.get("type") == "text":
        return block.get("text") or ""
    return ""


def _image_url(block: dict) -> str | None:
    src = block.get("source") or {}
    if src.get("type") == "base64" and src.get("data"):
        return f"data:{src.get('media_type') or 'image/png'};base64,{src['data']}"
    if src.get("type") == "url" and src.get("url"):
        return src["url"]
    return None


def _tool_result_content(block: dict):
    c = block.get("content")
    if c is None:
        text = ""
    elif isinstance(c, str):
        text = c
    else:
        parts, has_image = [], False
        for x in c:
            if isinstance(x, str):
                parts.append({"type": "text", "text": x})
            elif isinstance(x, dict) and x.get("type") == "text":
                parts.append({"type": "text", "text": x.get("text") or ""})
            elif isinstance(x, dict) and x.get("type") in ("image", "document"):
                url = _image_url(x)
                if url:
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                    has_image = True
        if has_image:
            return parts if not block.get("is_error") else [{"type": "text", "text": "[tool error]"}, *parts]
        text = "\n".join(p["text"] for p in parts)
    if block.get("is_error") and text and not text.startswith("Error"):
        text = f"[tool error] {text}"
    return text


def anthropic_to_openai(body: dict, model: str | None = None) -> dict:
    """An Anthropic /v1/messages request -> an OpenAI chat-completions request (non-streaming)."""
    msgs: list[dict] = []
    system = body.get("system")
    if isinstance(system, list):
        system = "\n\n".join(t for t in (_text_of(b) for b in system) if t)
    if system:
        msgs.append({"role": "system", "content": system})
    for m in body.get("messages") or []:
        role, content = m.get("role"), m.get("content")
        if role == "system":  # mid-conversation system message (rare)
            t = content if isinstance(content, str) else "\n".join(_text_of(b) for b in content or [])
            if t:
                msgs.append({"role": "system", "content": t})
            continue
        if isinstance(content, str):
            msgs.append({"role": "assistant" if role == "assistant" else "user", "content": content})
            continue
        blocks = content or []
        if role == "assistant":
            text, reasoning, calls = [], [], []
            for b in blocks:
                if not isinstance(b, dict):
                    text.append(str(b))
                elif b.get("type") == "text":
                    text.append(b.get("text") or "")
                elif b.get("type") == "thinking":
                    reasoning.append(b.get("thinking") or "")
                elif b.get("type") == "tool_use":
                    calls.append({"id": b.get("id") or f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                                  "function": {"name": b.get("name") or "",
                                               "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}})
            out = {"role": "assistant", "content": "".join(text)}
            if reasoning and any(reasoning):
                out["reasoning_content"] = "\n".join(r for r in reasoning if r)
            if calls:
                out["tool_calls"] = calls
            msgs.append(out)
            continue
        # user: tool results first (they answer the previous assistant turn), then the rest as one user message
        parts = []
        for b in blocks:
            if isinstance(b, str):
                parts.append({"type": "text", "text": b})
            elif b.get("type") == "tool_result":
                msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id") or "",
                             "content": _tool_result_content(b)})
            elif b.get("type") == "text":
                if b.get("text"):
                    parts.append({"type": "text", "text": b["text"]})
            elif b.get("type") in ("image", "document"):
                url = _image_url(b)
                if url:
                    parts.append({"type": "image_url", "image_url": {"url": url}})
        if parts:
            if all(p["type"] == "text" for p in parts):
                msgs.append({"role": "user", "content": "\n\n".join(p["text"] for p in parts)})
            else:
                msgs.append({"role": "user", "content": parts})
    req: dict = {"model": model or body.get("model"), "messages": single_system(msgs), "stream": False}
    tools = []
    for t in body.get("tools") or []:
        if "input_schema" not in t or str(t.get("type") or "").startswith(DROP_TOOL_TYPES_PREFIX):
            continue
        tools.append({"type": "function", "function": {"name": t.get("name"), "description": t.get("description") or "",
                                                       "parameters": t.get("input_schema") or {"type": "object"}}})
    if tools:
        req["tools"] = tools
        tc = body.get("tool_choice") or {}
        kind = tc.get("type")
        if kind == "any":
            req["tool_choice"] = "required"
        elif kind == "tool" and tc.get("name"):
            req["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
        elif kind == "none":
            req["tool_choice"] = "none"
        if tc.get("disable_parallel_tool_use"):
            req["parallel_tool_calls"] = False
    if body.get("max_tokens"):
        req["max_tokens"] = int(body["max_tokens"])
    if body.get("stop_sequences"):
        req["stop"] = list(body["stop_sequences"])
    return req


def single_system(msgs: list[dict]) -> list[dict]:
    """Qwen's chat templates allow one system message, first ("System message must be at the beginning"). Claude Code
    sends its "# Environment" block as a system message AFTER the first user message: leading system messages are
    merged, later ones become user messages wrapped in <system-reminder> (in place, so prompts stay prefix-stable)."""
    out, head = [], []
    for m in msgs:
        if m["role"] == "system":
            if not out:
                head.append(m["content"])
            else:
                out.append({"role": "user", "content": f"<system-reminder>\n{m['content']}\n</system-reminder>"})
        else:
            out.append(m)
    return ([{"role": "system", "content": "\n\n".join(head)}] if head else []) + out


_STOP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use", "function_call": "tool_use",
         "content_filter": "end_turn", "abort": "end_turn"}


def openai_to_anthropic(resp: dict, model: str | None = None) -> dict:
    """An OpenAI chat completion -> an Anthropic message."""
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = []
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        content.append({"type": "thinking", "thinking": reasoning, "signature": ""})
    if isinstance(msg.get("content"), str) and msg["content"].strip():
        content.append({"type": "text", "text": msg["content"]})
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw = fn.get("arguments")
        if isinstance(raw, dict):
            args = raw
        else:
            try:
                args = json.loads(raw) if raw else {}
            except (TypeError, ValueError):
                args = None
            if not isinstance(args, dict):
                args = {"_raw_arguments": raw}
        content.append({"type": "tool_use", "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                        "name": fn.get("name") or "", "input": args})
    stop = _STOP.get(ch.get("finish_reason") or "stop", "end_turn")
    if any(b["type"] == "tool_use" for b in content):
        stop = "tool_use" if stop != "max_tokens" else stop
    if not content:  # Claude Code rejects an empty assistant message
        content.append({"type": "text", "text": ""})
    usage = resp.get("usage") or {}
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return {"id": f"msg_{uuid.uuid4().hex}",  # unique per call (the runner counts steps by message id)
            "type": "message", "role": "assistant", "model": model or resp.get("model") or "unknown",
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": int(usage.get("prompt_tokens") or 0) - int(cached),
                      "output_tokens": int(usage.get("completion_tokens") or 0),
                      "cache_read_input_tokens": int(cached), "cache_creation_input_tokens": 0}}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def anthropic_sse(message: dict) -> str:
    """The SSE event stream of a streamed Anthropic message, for a finished message."""
    head = {**message, "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {**message["usage"], "output_tokens": 0}}
    out = [_sse("message_start", {"type": "message_start", "message": head})]
    for i, b in enumerate(message["content"]):
        t = b["type"]
        if t == "thinking":
            out.append(_sse("content_block_start", {"type": "content_block_start", "index": i,
                                                    "content_block": {"type": "thinking", "thinking": "", "signature": ""}}))
            out.append(_sse("content_block_delta", {"type": "content_block_delta", "index": i,
                                                    "delta": {"type": "thinking_delta", "thinking": b["thinking"]}}))
            out.append(_sse("content_block_delta", {"type": "content_block_delta", "index": i,
                                                    "delta": {"type": "signature_delta", "signature": b.get("signature") or ""}}))
        elif t == "text":
            out.append(_sse("content_block_start", {"type": "content_block_start", "index": i,
                                                    "content_block": {"type": "text", "text": ""}}))
            if b["text"]:
                out.append(_sse("content_block_delta", {"type": "content_block_delta", "index": i,
                                                        "delta": {"type": "text_delta", "text": b["text"]}}))
        elif t == "tool_use":
            out.append(_sse("content_block_start", {"type": "content_block_start", "index": i,
                                                    "content_block": {"type": "tool_use", "id": b["id"], "name": b["name"],
                                                                      "input": {}}}))
            out.append(_sse("content_block_delta", {"type": "content_block_delta", "index": i,
                                                    "delta": {"type": "input_json_delta",
                                                              "partial_json": json.dumps(b["input"], ensure_ascii=False)}}))
        out.append(_sse("content_block_stop", {"type": "content_block_stop", "index": i}))
    out.append(_sse("message_delta", {"type": "message_delta",
                                      "delta": {"stop_reason": message["stop_reason"], "stop_sequence": None},
                                      "usage": {"output_tokens": message["usage"]["output_tokens"]}}))
    out.append(_sse("message_stop", {"type": "message_stop"}))
    return "".join(out)


def anthropic_error(status: int, message: str) -> dict:
    kind = {400: "invalid_request_error", 401: "authentication_error", 404: "not_found_error",
            413: "request_too_large", 429: "rate_limit_error"}.get(status, "api_error")
    return {"type": "error", "error": {"type": kind, "message": message}}


def count_tokens(body: dict) -> int:
    """Rough token count for /v1/messages/count_tokens (Claude Code uses it for context estimates only)."""
    n = len(json.dumps(body.get("system") or "", ensure_ascii=False))
    n += len(json.dumps(body.get("messages") or [], ensure_ascii=False))
    n += len(json.dumps(body.get("tools") or [], ensure_ascii=False))
    return max(1, n // 4)
