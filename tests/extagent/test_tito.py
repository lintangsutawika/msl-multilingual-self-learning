"""TITO (src/agents/tito.py) with the served model's own tokenizer and chat template (Qwen3.5-9B):
(a) a call that extends the previous one is the previous exact stream + the template's suffix; with the reasoning
    echoed the stitched ids EQUAL the full re-render (SGLang's own rendering), without it they differ exactly by the
    previous assistant span (raw sampled tokens kept, incl. the reasoning the re-render drops);
(b) fallbacks: condenser (history changed), new user message (re-render differs), reply changed, tools changed,
    no new message, another stop token; a cut completion gets the end token appended (a prompt token);
(c) the reasons are counted, and through CapturingLLM + litellm the request carries input_ids only when stitched,
    the call record says why, and the condenser's copy is its own stream;
(d) the trainer reader: a TITO experiment is one long segment; SPOOL_SEG_CAP_SPLIT keeps the calls up to the cap."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

QWEN = "/home/aci18914wh/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
pytestmark = pytest.mark.skipif(not os.path.isdir(QWEN), reason="no Qwen3.5-9B tokenizer here")

TOOLS = [{"type": "function", "function": {"name": "terminal", "description": "Run a command.",
                                           "parameters": {"type": "object", "properties": {
                                               "command": {"type": "string"}}, "required": ["command"]}}}]


@pytest.fixture(scope="module")
def r():
    from src.agents.tito import ChatRenderer
    return ChatRenderer(QWEN)


def call_xml(cmd):
    return f"<tool_call>\n<function=terminal>\n<parameter=command>\n{cmd}\n</parameter>\n</function>\n</tool_call>"


def echo(cmd, i, reasoning=None):
    m = {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {
        "name": "terminal", "arguments": json.dumps({"command": cmd})}}]}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    return m


def tool(i, out):
    return {"role": "tool", "tool_call_id": f"call_{i}", "content": out}


BASE = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "List the files."}]


def sample(r, client, msgs, raw_text, reply, stream="default"):
    """One call: TITO's input ids (or SGLang's render of the messages), the sampled ids of raw_text, recorded."""
    ids, req = client.prepare(stream, msgs, TOOLS)
    prompt = ids if ids is not None else r.encode(r.render_text(msgs, TOOLS, True))
    resp = r.encode(raw_text)
    client.record(stream, req, prompt, resp, reply)
    return ids, req, prompt, resp


def test_a_stitched_equals_rerender_or_differs_by_the_raw_turn(r):
    from src.agents.tito import TitoClient
    end = "<|im_end|>"
    raw = "I should look at the files.\n</think>\n\n" + call_xml("ls") + end
    # exact: the harness echoes the reasoning -> the stitched ids are SGLang's own re-render, token for token
    c = TitoClient(r)
    _, q1, p1, r1 = sample(r, c, BASE, raw, echo("ls", 1, "I should look at the files."))
    assert q1.reason == "first"
    m2 = BASE + [echo("ls", 1, "I should look at the files."), tool(1, "a.py\nb.py")]
    ids, q2 = c.prepare("default", m2, TOOLS)
    full = r.encode(r.render_text(m2, TOOLS, True))
    assert q2.reason == "stitched" and ids == full
    assert ids[: len(p1) + len(r1)] == p1 + r1
    # intended difference: OpenHands does not echo the reasoning; the re-render has an empty think block, TITO keeps
    # the sampled reasoning tokens. Everything else is identical.
    c = TitoClient(r)
    _, _, p1, r1 = sample(r, c, BASE, raw, {"role": "assistant", "content": "", "reasoning_content": "I should look at the files.",
                                            "tool_calls": echo("ls", 1)["tool_calls"]})
    m2 = BASE + [echo("ls", 1), tool(1, "a.py\nb.py")]
    ids, q2 = c.prepare("default", m2, TOOLS)
    full = r.encode(r.render_text(m2, TOOLS, True))
    assert q2.reason == "stitched" and ids != full
    im_end = r.tokenizer.convert_tokens_to_ids(end)
    a_end = full.index(im_end, len(p1)) + 1          # the re-rendered assistant turn: full[len(p1):a_end]
    assert ids[: len(p1)] == p1
    # text mode cannot even keep the prompt: an empty think block re-renders "<think>\n" + "\n</think>" and the
    # "\n" that ended the generation prompt merges into "\n\n" -> the re-render diverges at p1's last token
    k = next(i for i in range(len(p1)) if full[i] != p1[i]) if full[: len(p1)] != p1 else len(p1)
    assert k >= len(p1) - 1
    assert ids[len(p1): len(p1) + len(r1)] == r1      # the raw sampled turn in place of the re-rendered one
    assert ids[len(p1) + len(r1):] == full[a_end:]    # the same suffix: tool response + generation prompt
    assert "I should look at the files." in r.tokenizer.decode(ids) and "I should look" not in r.tokenizer.decode(full)
    # whitespace the template would normalise: kept as sampled
    c = TitoClient(r)
    raw_ws = "Look.\n</think>\n\n" + call_xml("ls  -la") + end
    sample(r, c, BASE, raw_ws, echo("ls  -la", 1))
    ids, q = c.prepare("default", BASE + [echo("ls  -la", 1), tool(1, "x")], TOOLS)
    assert q.reason == "stitched" and r.tokenizer.decode(ids).count("Look.") == 1
    # a third call keeps extending: the stream is prompt + sampled, never re-rendered
    p2 = ids
    r2 = r.encode("Next.\n</think>\n\n" + call_xml("cat a.py") + end)
    c.record("default", q, p2, r2, echo("cat a.py", 2))
    ids3, q3 = c.prepare("default", BASE + [echo("ls  -la", 1), tool(1, "x"), echo("cat a.py", 2), tool(2, "print(1)")], TOOLS)
    assert q3.reason == "stitched" and ids3[: len(p2) + len(r2)] == p2 + r2


def test_b_fallbacks(r):
    from src.agents.tito import TitoClient
    end = "<|im_end|>"
    raw = "Look.\n</think>\n\n" + call_xml("ls") + end

    def fresh():
        c = TitoClient(r)
        sample(r, c, BASE, raw, echo("ls", 1))
        return c
    h = BASE + [echo("ls", 1), tool(1, "a.py")]
    # condenser: the history was replaced by a summary
    assert fresh().prepare("default", [BASE[0], {"role": "user", "content": "Summary: listed files."}, tool(1, "a.py")],
                           TOOLS)[1].reason == "history_changed"
    # a new user message: Qwen3.5 re-renders the earlier turns (drops their thinking) -> the render is not a prefix
    c = fresh()
    sample(r, c, h, "Ok.\n</think>\n\n" + call_xml("pwd") + end, echo("pwd", 2))
    q = c.prepare("default", h + [echo("pwd", 2), tool(2, "/w"), {"role": "user", "content": "Continue."}], TOOLS)[1]
    assert q.reason in ("stitched", "rerender_differs")  # reasoning not echoed: empty think either way
    c = TitoClient(r, stitch="extend")
    sample(r, c, BASE, raw, echo("ls", 1, "Look."))
    hh = BASE + [echo("ls", 1, "Look."), tool(1, "a.py")]
    sample(r, c, hh, "Ok.\n</think>\n\n" + call_xml("pwd") + end, echo("pwd", 2, "Ok."))
    q = c.prepare("default", hh + [echo("pwd", 2, "Ok."), tool(2, "/w"), {"role": "user", "content": "Continue."}], TOOLS)[1]
    assert q.reason == "rerender_differs"     # with echoed reasoning the template drops it after the new query
    # the harness changed the reply / tools / sent nothing new
    assert fresh().prepare("default", BASE + [echo("ls -l", 1), tool(1, "a.py")], TOOLS)[1].reason == "reply_dropped_or_changed"
    assert fresh().prepare("default", h, TOOLS[:0] or None)[1].reason == "request_changed"
    assert fresh().prepare("default", BASE + [echo("ls", 1)], TOOLS)[1].reason == "no_new_messages"
    # another stop token (<|endoftext|>) ended the completion
    c = TitoClient(r)
    sample(r, c, BASE, "Look.\n</think>\n\n" + call_xml("ls") + "<|endoftext|>", echo("ls", 1))
    assert c.prepare("default", h, TOOLS)[1].reason == "other_stop_token"
    # cut at max_tokens: no stop token -> the end token is appended (prompt token), then the suffix
    c = TitoClient(r)
    _, _, p1, r1 = sample(r, c, BASE, "Look.\n</think>\n\n" + call_xml("ls"), echo("ls", 1))
    ids, q = c.prepare("default", h, TOOLS)
    assert q.reason == "stitched" and ids[len(p1) + len(r1)] == r.tokenizer.convert_tokens_to_ids(end)


def test_c_reasons_counted_and_sent_through_litellm(r, tmp_path):
    """CapturingLLM + litellm 1.105 + a stand-in SGLang: input_ids go in the body only when stitched; the call record
    carries the TITO reason; the condenser's copy is its own stream; stats count every reason."""
    from src.agents.capture import CallSink, CapturingLLM
    from src.agents.tito import TitoClient
    reqs = []
    end = "<|im_end|>"

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            reqs.append(body)
            prompt = body.get("input_ids") or r.encode(r.render_text(body["messages"], body.get("tools"), True))
            n = sum(1 for m in body["messages"] if m["role"] == "assistant")
            raw = f"Step {n}.\n</think>\n\n" + call_xml(f"echo {n}") + end
            resp = r.encode(raw)
            out = {"id": f"chatcmpl-{len(reqs)}", "object": "chat.completion", "created": 0, "model": "q",
                   "choices": [{"index": 0, "finish_reason": "tool_calls", "prompt_token_ids": prompt,
                                "response_token_ids": resp,
                                "logprobs": {"content": [{"token": "x", "logprob": -0.1, "top_logprobs": []} for _ in resp]},
                                "message": {"role": "assistant", "content": "", "reasoning_content": f"Step {n}.",
                                            "tool_calls": [{"id": f"call_{n}", "type": "function", "function": {
                                                "name": "terminal", "arguments": json.dumps({"command": f"echo {n}"})}}]}}],
                   "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(resp), "total_tokens": 1},
                   "metadata": {"weight_version": "0"}}
            b = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        sink, tito = CallSink("exp01"), TitoClient(r)
        llm = CapturingLLM(model="litellm_proxy/q", api_key="k", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
                           timeout=30, num_retries=0).attach(sink, tokens=True, tito=tito)
        tools = TOOLS
        # drive _transport_call directly with litellm-format messages (what OpenHands' formatter produces)
        lm = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "List the files."}]
        resp1 = llm._transport_call(messages=lm, tools=tools)
        llm._build_completion_result(resp1)
        lm2 = lm + [echo("echo 0", 0), tool(0, "0")]
        resp2 = llm._transport_call(messages=lm2, tools=tools)
        llm._build_completion_result(resp2)
        cond = llm.model_copy(update={"usage_id": "condenser"})
        resp3 = cond._transport_call(messages=[{"role": "user", "content": "Summarize."}], tools=None)
        cond._build_completion_result(resp3)
        assert "input_ids" not in reqs[0] and "input_ids" in reqs[1] and "input_ids" not in reqs[2]
        assert reqs[1]["messages"] and reqs[1]["tools"]                        # still sent, for SGLang's parsers
        c1, c2, c3 = sink.calls
        assert c1["tito"]["reason"] == "first" and c2["tito"]["reason"] == "stitched" and c3["tito"]["reason"] == "first"
        assert c2["prompt_token_ids"] == reqs[1]["input_ids"] and not c2["tito"].get("prompt_ids_differ")
        assert c2["prompt_token_ids"][: len(c1["prompt_token_ids"]) + len(c1["response_token_ids"])] == \
            c1["prompt_token_ids"] + c1["response_token_ids"]
        assert tito.stats.summary() == {"calls": 3, "stitched": 1, "reasons": {"first": 2, "stitched": 1}}
        # the trainer reader: these calls are one segment
        from src.lab_credit.spool import segments
        assert [len(s) for s in segments([c1, c2])] == [2]
    finally:
        srv.shutdown()


def test_d_long_tito_segment_and_cap(r):
    from src.lab_credit.spool import segments, seq_len
    calls, prompt = [], list(range(1000))
    for i in range(10):
        resp = [5000 + i] * 200
        calls.append({"id": f"c{i}", "ts": i, "prompt_token_ids": list(prompt), "response_token_ids": resp,
                      "response_logprobs": [-0.1] * 200, "ids_logprobs_aligned": True, "weight_version": 0})
        prompt = prompt + resp + [7] * 100                     # the stitched suffix
    assert [len(s) for s in segments(calls)] == [10]           # TITO: one segment per experiment
    total = seq_len(calls)
    cap = 3000
    assert total > cap
    segs = segments(calls, cap)                                # SPOOL_SEG_CAP_SPLIT: the calls up to the cap stay one
    assert seq_len(segs[0]) <= cap and len(segs[0]) == 7       # trainable segment; each later call alone is over the
    assert all(seq_len(s) > cap for s in segs[1:])             # cap (untrainable without context parallelism)


Q36 = "/groups/gai51740/aci18914wh/msl/base/hf/Qwen3.6-35B-A3B"


@pytest.mark.skipif(not os.path.isdir(Q36), reason="no Qwen3.6 tokenizer here")
def test_preserve_thinking_keeps_streams_across_user_turns():
    """With Qwen3.6's template a new real user message (e.g. a lab nudge) drops the earlier turns' <think> -> TITO
    falls back ("rerender_differs"); with preserve_thinking=true the earlier turns keep it and the call stitches.
    The 9B's template does not read the kwarg (template_knows)."""
    from src.agents.tito import ChatRenderer, TitoClient
    r = ChatRenderer(Q36)
    assert r.template_knows("preserve_thinking")
    end = "<|im_end|>"
    for kw, want in (({}, "rerender_differs"), ({"preserve_thinking": True}, "stitched")):
        c = TitoClient(r, kw, stitch="extend")
        ids, q = c.prepare("default", BASE, TOOLS)
        p1 = r.encode(r.render_text(BASE, TOOLS, True, **kw))
        r1 = r.encode("Look.\n</think>\n\n" + call_xml("ls") + end)
        c.record("default", q, p1, r1, echo("ls", 1, "Look."))
        h = BASE + [echo("ls", 1, "Look."), tool(1, "a.py")]
        ids, q = c.prepare("default", h, TOOLS)
        assert q.reason == "stitched"
        p2 = ids
        r2 = r.encode("Ok.\n</think>\n\n" + call_xml("pwd") + end)
        c.record("default", q, p2, r2, echo("pwd", 2, "Ok."))
        ids, q = c.prepare("default", h + [echo("pwd", 2, "Ok."), tool(2, "/w"), {"role": "user", "content": "Continue."}],
                           TOOLS)
        assert q.reason == want, kw


def test_preserve_thinking_kwarg_sent(r):
    from src.agents.capture import CallSink, CapturingLLM
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            b = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "q", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = CapturingLLM(model="litellm_proxy/q", api_key="k", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
                           timeout=30, num_retries=0).attach(CallSink("e"), template_kwargs={"preserve_thinking": True})
        llm._transport_call(messages=[{"role": "user", "content": "hi"}])
        assert seen[0]["chat_template_kwargs"] == {"preserve_thinking": True}
    finally:
        srv.shutdown()



def _ids_with(r, kw=None):
    return lambda msgs, gen=True: r.encode(r.render_text(msgs, TOOLS, gen, **(kw or {})))


SUFFIX_CASES = {
    "tool result": [tool(1, "a.py")],
    "multiple tool results": [tool(1, "a.py"), tool(1, "b.py"), tool(1, "c.py")],
    "user nudge": [{"role": "user", "content": "You ended without submitting. Continue."}],
    "tool result then nudge": [tool(1, "a.py"), {"role": "user", "content": "Continue."}],
}


@pytest.mark.parametrize("model", [QWEN, Q36])
@pytest.mark.parametrize("case", list(SUFFIX_CASES))
def test_suffix_tokens_are_the_full_renders_tail(model, case):
    """(1) suffix mode: the appended tokens equal the tail of the template's full render (token for token), for
    tool results, several tool results (one user turn of <tool_response> blocks), a nudge and a tool result + nudge,
    with the 9B's and the 35B's templates. The raw stream before it is the sampled turn, not the re-render."""
    if not os.path.isdir(model):
        pytest.skip("no tokenizer")
    from src.agents.tito import ChatRenderer, TitoClient
    r = ChatRenderer(model)
    c = TitoClient(r)
    raw = "Look.\n</think>\n\n" + call_xml("ls") + "<|im_end|>"
    _, _, p1, r1 = sample(r, c, BASE, raw, echo("ls", 1))
    msgs = BASE + [echo("ls", 1, "Look.")] + SUFFIX_CASES[case]   # the harness echoes the reasoning
    ids, q = c.prepare("default", msgs, TOOLS)
    assert q.reason == "stitched", q
    assert ids[: len(p1) + len(r1)] == p1 + r1
    suffix = ids[len(p1) + len(r1):]
    full = _ids_with(r)(msgs)
    assert full[-len(suffix):] == suffix
    text = r.tokenizer.decode(suffix)
    if "tool" in case:
        assert text.count("<tool_response>") == len([m for m in SUFFIX_CASES[case] if m["role"] == "tool"])
        assert text.count("<|im_start|>user") == 1 + (1 if "nudge" in case else 0)
    assert text.endswith("<|im_start|>assistant\n<think>\n")


@pytest.mark.parametrize("model", [QWEN, Q36])
def test_nudge_suffix_stitches_extend_falls_back(model):
    """(2) a nudge (a real user turn) after reasoning-echoed turns: suffix mode stitches (the raw reasoning stays in
    the stream although the native template would drop it now: intended, on-policy), extend mode falls back.
    (3) the condenser still starts a new stream. (4) the trainer reader: one segment across the nudge."""
    if not os.path.isdir(model):
        pytest.skip("no tokenizer")
    from src.agents.tito import ChatRenderer, TitoClient
    from src.lab_credit.spool import segments
    r = ChatRenderer(model)
    end = "<|im_end|>"
    outcome, calls = {}, {}
    for mode in ("suffix", "extend"):
        c = TitoClient(r, stitch=mode)
        recs = []
        h = list(BASE)
        for i, (raw, rep_, new) in enumerate([
                ("Look.\n</think>\n\n" + call_xml("ls") + end, echo("ls", 1, "Look."), [tool(1, "a.py")]),
                ("Ok.\n</think>\n\n" + call_xml("pwd") + end, echo("pwd", 2, "Ok."),
                 [tool(2, "/w"), {"role": "user", "content": "You ended without submitting. Continue."}]),
                ("Again.\n</think>\n\n" + call_xml("ls -l") + end, echo("ls -l", 3, "Again."), [tool(3, "x")])]):
            ids, q, p, rr = sample(r, c, h, raw, rep_)
            recs.append({"id": f"{mode}{i}", "ts": i, "prompt_token_ids": p, "response_token_ids": rr,
                         "response_logprobs": [-0.1] * len(rr), "ids_logprobs_aligned": True, "weight_version": 0,
                         "reason": q.reason})
            h = h + [rep_] + new
        outcome[mode] = [x["reason"] for x in recs]
        calls[mode] = recs
        if mode == "suffix":
            # the nudge call keeps the first turns' raw reasoning, which the native template now drops
            dec = r.tokenizer.decode(recs[2]["prompt_token_ids"])
            assert "Look." in dec and "Look." not in r.tokenizer.decode(_ids_with(r)(h[:-2]))
            # the condenser rewrote the history: a new stream
            q = c.prepare("default", [BASE[0], {"role": "user", "content": "Summary of the work so far."}], TOOLS)[1]
            assert q.reason == "history_changed"
    assert outcome["suffix"] == ["first", "stitched", "stitched"]
    assert outcome["extend"] == ["first", "stitched", "rerender_differs"]
    assert [len(s) for s in segments(calls["suffix"])] == [3]
    assert len(segments(calls["extend"])) >= 2
