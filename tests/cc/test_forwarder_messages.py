"""The forwarder's Anthropic endpoint end to end: node_forwarder.py in local mode in front of a fake SGLang."""
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("httpx")
pytest.importorskip("aiohttp")
pytest.importorskip("websockets")

FWD = Path(__file__).resolve().parents[2] / "src" / "relay" / "node_forwarder.py"
SECRET = "test-secret"


class FakeSGLang(BaseHTTPRequestHandler):
    seen: list = []
    reply: dict = {}

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        FakeSGLang.seen.append({"path": self.path, "body": body})
        if FakeSGLang.reply.get("status", 200) != 200:
            self.send_response(FakeSGLang.reply["status"])
            self.end_headers()
            self.wfile.write(FakeSGLang.reply["text"].encode())
            return
        out = json.dumps({"id": "chatcmpl-1", "model": "q", "choices": [{"index": 0, "finish_reason": "tool_calls",
                          "message": {"role": "assistant", "content": "", "reasoning_content": "Let me look.",
                                      "tool_calls": [{"id": "call_1", "type": "function", "function": {
                                          "name": "Bash", "arguments": "{\"command\": \"ls\"}"}}]}}],
                          "usage": {"prompt_tokens": 50, "completion_tokens": 9}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture(scope="module")
def forwarder(tmp_path_factory):
    up = ThreadingHTTPServer(("127.0.0.1", 0), FakeSGLang)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    port = free_port()
    env = {**os.environ, "RELAY_SECRET": SECRET, "LOCAL_PORT": str(port),
           "VLLM_LOCAL_URL": f"http://127.0.0.1:{up.server_address[1]}", "MAX_GEN_TOKENS": "16384",
           "TRIAL_MAX_STEPS": "3000",
           "FWD_REQUEST_DEFAULTS": json.dumps({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                                               "presence_penalty": 1.5,
                                               "chat_template_kwargs": {"preserve_thinking": True}})}
    p = subprocess.Popen([sys.executable, str(FWD)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for _ in range(150):
        if p.poll() is not None:
            pytest.fail(f"forwarder exited: {p.stdout.read().decode()[-2000:]}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            break
        except Exception:
            time.sleep(0.1)
    yield f"http://127.0.0.1:{port}"
    p.terminate()
    up.shutdown()


def post(url, body, headers):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.headers.get("content-type"), r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("content-type"), e.read().decode()


BODY = {"model": "qwen3.6-35B-A3B", "max_tokens": 32000, "stream": True, "temperature": 0.3,
        "system": [{"type": "text", "text": "sys"}],
        "tools": [{"name": "Bash", "description": "d", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": "hi"},
                     {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_0", "name": "Bash",
                                                        "input": {"command": "pwd"}}]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_0",
                                                   "content": "/workspace"}]}]}


def test_messages_stream_through_forwarder(forwarder):
    FakeSGLang.seen.clear()
    FakeSGLang.reply = {}
    st, ctype, text = post(f"{forwarder}/sessions/task__1r0/v1/messages?beta=true", BODY, {"x-api-key": SECRET})
    assert st == 200 and ctype.startswith("text/event-stream")
    sent = FakeSGLang.seen[-1]
    assert sent["path"] == "/v1/chat/completions"
    b = sent["body"]
    # model-card sampling from the pool defaults; the client's temperature is not forwarded
    assert (b["temperature"], b["top_p"], b["top_k"], b["min_p"], b["presence_penalty"]) == (1.0, 0.95, 20, 0.0, 1.5)
    assert b["chat_template_kwargs"] == {"preserve_thinking": True}
    assert b["max_tokens"] == 16384 and b["stream"] is False and b["tools"][0]["function"]["name"] == "Bash"
    assert b["messages"][-1]["role"] == "tool" and b["messages"][-1]["content"].startswith("/workspace")
    assert "steps" in b["messages"][-1]["content"]  # the forwarder's budget note (TRIAL_MAX_STEPS), as for OpenHands
    events = [json.loads(c.split("\ndata: ", 1)[1]) for c in text.strip().split("\n\n")]
    assert events[0]["type"] == "message_start" and events[-1]["type"] == "message_stop"
    starts = [e["content_block"] for e in events if e["type"] == "content_block_start"]
    assert [s["type"] for s in starts] == ["thinking", "tool_use"] and starts[1]["name"] == "Bash"


def test_messages_json_bearer_and_auth(forwarder):
    FakeSGLang.reply = {}
    st, _, text = post(f"{forwarder}/sessions/t/v1/messages", {**BODY, "stream": False},
                       {"authorization": f"Bearer {SECRET}"})
    msg = json.loads(text)
    assert st == 200 and msg["stop_reason"] == "tool_use" and msg["content"][1]["input"] == {"command": "ls"}
    assert post(f"{forwarder}/sessions/t/v1/messages", BODY, {"x-api-key": "wrong"})[0] == 401


def test_count_tokens_and_context_error(forwarder):
    st, _, text = post(f"{forwarder}/sessions/t/v1/messages/count_tokens", BODY, {"x-api-key": SECRET})
    assert st == 200 and json.loads(text)["input_tokens"] > 0
    FakeSGLang.reply = {"status": 400, "text": '{"error": {"message": "Requested token count exceeds the model\'s maximum context length"}}'}
    st, _, text = post(f"{forwarder}/sessions/t/v1/messages", BODY, {"x-api-key": SECRET})
    FakeSGLang.reply = {}
    assert st == 400 and json.loads(text)["error"]["message"].startswith("prompt is too long")
