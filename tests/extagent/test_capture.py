"""Stage 0(a): token capture from SGLang-shaped responses through the real litellm (the version openhands-sdk 1.62.0
pins) and OpenHands' LLM: choice prompt_token_ids / response_token_ids, logprobs.content, top-level
metadata.weight_version (and weight_versions spans), the forwarder's metadata.msl stamp, tool calls, the condenser's
model_copy sharing the sink; the request carries nothing special (no return_token_ids). Plus the forwarder's
per-request id pass-through."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

PROMPT = [151644, 872, 198, 6023, 151645]
RESP = [9707, 0, 151645]
LPS = [-0.25, -1.5, -0.0001]


def sglang_response(meta=None, tool=False, rid="chatcmpl-abc123"):
    msg = {"role": "assistant", "content": "Hello!", "reasoning_content": "think first"}
    if tool:
        msg["tool_calls"] = [{"id": "call_1", "type": "function",
                              "function": {"name": "terminal", "arguments": json.dumps({"command": "ls"})}}]
        msg["content"] = ""
    return {"id": rid, "object": "chat.completion", "created": 1, "model": "qwen",
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool else "stop",
                         "logprobs": {"content": [{"token": str(t), "logprob": lp, "bytes": None, "top_logprobs": []}
                                                  for t, lp in zip(RESP, LPS)]},
                         "prompt_token_ids": PROMPT, "response_token_ids": RESP, "matched_stop": 151645}],
            "usage": {"prompt_tokens": len(PROMPT), "completion_tokens": len(RESP), "total_tokens": 8,
                      "prompt_tokens_details": {"cached_tokens": 2}},
            "metadata": meta if meta is not None else {"weight_version": "7"}}


class _Server:
    def __init__(self):
        self.reqs, self.next = [], []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.reqs.append(body)
                out = json.dumps(outer.next.pop(0) if outer.next else sglang_response()).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass
        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/sessions/trialX.exp01/v1"


@pytest.fixture
def server():
    s = _Server()
    yield s
    s.httpd.shutdown()


def llm(server, sink, tokens=True):
    from src.agents.capture import CapturingLLM
    return CapturingLLM(model="litellm_proxy/qwen", api_key="k", base_url=server.url, timeout=30,
                        num_retries=0).attach(sink, tokens=tokens)


def msgs():
    from openhands.sdk.llm import Message, TextContent
    return [Message(role="user", content=[TextContent(text="hi")])]


def test_capture_ids_logprobs_version(server):
    from src.agents.capture import CallSink
    sink = CallSink("exp01", require_ids=True)
    r = llm(server, sink).completion(msgs())
    assert r.message is not None
    (c,) = sink.calls
    assert c["id"] == "chatcmpl-abc123" and c["prompt_token_ids"] == PROMPT and c["response_token_ids"] == RESP
    assert c["response_logprobs"] == LPS and c["ids_logprobs_aligned"] and sink.fatal is None
    assert c["weight_version"] == 7 and c["weight_version_source"] == "engine"
    assert c["usage"] == {"prompt_tokens": 5, "completion_tokens": 3, "cached_tokens": 2}
    assert c["finish_reason"] == "stop" and c["latency_s"] is not None
    req = server.reqs[-1]
    assert "return_token_ids" not in json.dumps(req) and "return_prompt_token_ids" not in json.dumps(req)


def test_capture_spans_msl_stamp_tools_condenser(server):
    from src.agents.capture import CallSink
    sink = CallSink("exp01")
    server.next = [sglang_response({"weight_versions": [{"version": "5", "start": 0}, {"version": "4", "start": 2}]}),
                   sglang_response({"weight_version": "9", "msl": {"weight_version": 3, "weight_version_end": 3,
                                                                   "source": "adapter", "floor": [2, 3],
                                                                   "upstream": "http://e1", "lora_path": "pol"}},
                                   tool=True, rid="chatcmpl-2")]
    a = llm(server, sink)
    a.completion(msgs())
    cond = a.model_copy(update={"usage_id": "condenser"})
    cond.completion(msgs())
    c1, c2 = sink.calls
    assert c1["weight_version"] == 4                                   # min over the spans
    assert c2["weight_version"] == 3 and c2["weight_version_source"] == "adapter" and c2["lora_path"] == "pol"
    assert c2["weight_version_floor"] == [2, 3] and c2["upstream"] == "http://e1"
    assert c2["usage_id"] == "condenser" and c1["usage_id"] != "condenser"
    assert c2["tool_calls"][0]["function"]["name"] == "terminal" and c2["reasoning_content"] == "think first"


def test_tokens_off_and_fatal_self_check(server):
    from src.agents.capture import CallSink
    sink = CallSink("e", require_ids=False)
    llm(server, sink, tokens=False).completion(msgs())
    c = sink.calls[0]
    assert c["prompt_token_ids"] is None and c["response_logprobs"] is None and c["n_prompt_ids"] == 5
    assert c["weight_version"] == 7
    bare = sglang_response()
    for k in ("prompt_token_ids", "response_token_ids", "logprobs"):
        bare["choices"][0].pop(k)
    server.next = [bare]
    sink2 = CallSink("e", require_ids=True)
    llm(server, sink2).completion(msgs())
    assert sink2.fatal and "first model call" in sink2.fatal


def test_forwarder_pass_ids_shaping(monkeypatch):
    monkeypatch.setenv("RELAY_SECRET", "x")
    import importlib
    import sys
    sys.modules.pop("src.relay.node_forwarder", None)
    fw = importlib.import_module("src.relay.node_forwarder")
    resp = sglang_response()
    fw._stamp_for_client(resp, 4, 5, {"weight_version_source": "engine", "weight_version_floor": [3, 4],
                                      "upstream": "u"})
    assert resp["choices"][0]["prompt_token_ids"] == PROMPT and resp["choices"][0]["logprobs"]
    assert resp["metadata"]["weight_version"] == "7"
    assert resp["metadata"]["msl"] == {"weight_version": 4, "weight_version_end": 5, "source": "engine",
                                       "floor": [3, 4], "upstream": "u", "lora_path": None}
    r2 = sglang_response()
    fw._strip_for_client(r2, {"logprobs": False, "stream": False})     # default path unchanged
    assert "prompt_token_ids" not in r2["choices"][0] and "logprobs" not in r2["choices"][0]
    body = {"messages": []}
    fw._prepare_chat(body)
    assert body["return_prompt_token_ids"] and body["return_token_ids"] and body["logprobs"]


def test_through_forwarder_equals_shadow_spool(server, tmp_path):
    """The whole chain in miniature (Stage 1 gate i): CapturingLLM (asking per request) -> node_forwarder (local mode,
    CAPTURE_DIR = a shadow spool) -> SGLang stand-in. The forwarder asks for the ids, passes them through and stamps
    its version; the harness's call record equals the spool record call for call (id, ids, logprobs, version)."""
    import os
    import socket
    import subprocess
    import sys
    import time
    import urllib.request
    from pathlib import Path
    from src.agents.capture import CallSink
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    spool = tmp_path / "spool"
    (tmp_path / "wv").write_text("11")
    fwd = Path(__file__).resolve().parents[2] / "src/relay/node_forwarder.py"
    env = {**os.environ, "RELAY_SECRET": "sec", "LOCAL_PORT": str(port), "CAPTURE_DIR": str(spool),
           "VLLM_LOCAL_URL": server.url.split("/sessions")[0], "WEIGHT_VERSION_FILE": str(tmp_path / "wv")}
    for k in ("POOL_SPEC", "UPSTREAM_URL"):
        env.pop(k, None)
    p = subprocess.Popen([sys.executable, str(fwd)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        for _ in range(150):
            if p.poll() is not None:
                pytest.fail(p.stdout.read().decode()[-2000:])
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        from src.agents.capture import CapturingLLM
        sink = CallSink("exp01", require_ids=True)
        from src.agents.capture import CAPTURE_REQUEST
        a = CapturingLLM(model="litellm_proxy/qwen", api_key="sec", base_url=f"http://127.0.0.1:{port}/sessions/trialX.exp01/v1",
                         timeout=30, num_retries=0, litellm_extra_body=dict(CAPTURE_REQUEST)).attach(sink)
        server.next = [sglang_response(rid="chatcmpl-f1"), sglang_response(rid="chatcmpl-f2", tool=True)]
        a.completion(msgs())
        a.completion(msgs())
        assert server.reqs[-1]["return_token_ids"] and server.reqs[-1]["return_prompt_token_ids"]
        for _ in range(50):
            f = spool / "trialX.exp01.jsonl"
            if f.is_file() and len(f.read_text().splitlines()) == 2:
                break
            time.sleep(0.1)
        recs = [json.loads(x) for x in (spool / "trialX.exp01.jsonl").read_text().splitlines()]
        assert [r["id"] for r in recs] == [c["id"] for c in sink.calls] == ["chatcmpl-f1", "chatcmpl-f2"]
        for r, c in zip(recs, sink.calls):
            for k in ("prompt_token_ids", "response_token_ids", "response_logprobs", "ids_logprobs_aligned",
                      "weight_version", "finish_reason"):
                assert r[k] == c[k], k
        assert sink.calls[0]["weight_version"] == 11            # the forwarder's version file (no pool): its stamp
        # a plain client through the same forwarder (no flag anywhere): today's response, no ids, no version
        plain = CapturingLLM(model="litellm_proxy/qwen", api_key="sec",
                             base_url=f"http://127.0.0.1:{port}/sessions/trialY.exp01/v1", timeout=30,
                             num_retries=0).attach(CallSink("plain"))
        server.next = [sglang_response(rid="chatcmpl-p1")]
        plain.completion(msgs())
        pc = plain._sink.calls[0]
        assert pc["prompt_token_ids"] is None and pc["response_token_ids"] is None and not pc["response_logprobs"]
    finally:
        p.terminate()
        p.wait(10)
