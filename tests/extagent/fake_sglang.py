"""A scripted SGLang stand-in for the external lab agent's CPU end-to-end run (Stage 0 e2e: real hpc-sandbox pod, real
forwarder, real dispatcher, no GPU model).

    python fake_sglang.py --port P [--task-file NAME]

OpenAI chat completions with SGLang's extra fields (choice prompt_token_ids / response_token_ids, logprobs.content,
metadata.weight_version). Token ids are the UTF-8 bytes of a prefix-stable rendering of the messages, so consecutive
calls of a conversation extend each other like a real chat template's. The replies follow a script per conversation:

  first experiment seen   explore, write a script (file_editor), run + validate it, `experiments submit` (submitted)
  second experiment       explore, write, run + validate, then wait on long `sleep`s until the time cap: the lab
                          auto-submits its validated file (auto-submit, time notes, watchdog pause); with
                          --stop-early it first stops once without submitting (the lab's nudge, a real user turn)
  selector                `experiments candidates`, then `experiments nominate <first id> --reason ...`
  anything else           a plain-text answer (the forwarder probe)
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROLES: dict[str, str] = {}
TOK = None  # --tokenizer: a Qwen tokenizer + chat template -> real token ids, Qwen-format replies, `input_ids` (TITO)


def qwen_xml(name: str, args: dict) -> str:
    out = f"<tool_call>\n<function={name}>\n"
    for k, v in args.items():
        out += f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
    return out + "</function>\n</tool_call>"


def qwen_norm(msgs: list) -> list:
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                fn = dict(tc.get("function") or {})
                try:
                    fn["arguments"] = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    pass
                tc["function"] = fn
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out
LOCK = threading.Lock()
SUMMARY = "Baseline that copies the sample submission format with constant predictions to exercise the pipeline."


def text(c) -> str:
    if isinstance(c, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return c or ""


def render(m: dict) -> str:
    out = f"<|{m.get('role')}|>{text(m.get('content'))}"
    for tc in m.get("tool_calls") or []:
        f = tc.get("function") or {}
        out += f"<tool:{f.get('name')}>{f.get('arguments')}"
    return out + "<|end|>"


def tool(name: str, **args) -> dict:
    return {"name": name, "arguments": json.dumps(args)}


def script(msgs: list) -> tuple[str, dict | None]:
    first_user = next((text(m.get("content")) for m in msgs if m.get("role") == "user"), "")
    n = sum(1 for m in msgs if m.get("role") == "assistant")
    last = text(msgs[-1].get("content")) if msgs else ""
    if "You are the selector" in first_user:
        if n == 0:
            return "Listing the candidates.", tool("terminal", command="experiments candidates")
        if n == 1:
            ids = re.findall(r"\b(e[0-9a-f]{10})\b", "\n".join(text(m.get("content")) for m in msgs if m.get("role") == "tool"))
            rid = ids[0] if ids else "e0000000000"
            return "Nominating the best candidate.", tool(
                "terminal", command=f'experiments nominate {rid} --reason "Best validation score and a simple model '
                                    f'that should generalize to the held-out rows."')
        return "I nominated a candidate.", None
    m = re.search(r"/workspace/exp_[a-z0-9]+", first_user)
    if not m:
        return "OK.", None
    d = m.group(0)
    with LOCK:
        role = ROLES.setdefault(d, "submit" if not ROLES else "auto")
    sub = "/workspace/public/sample_submission.csv"
    steps = [
        ("Exploring the data.", tool("terminal", command=f"ls /workspace/public | head; experiments list; echo $LAB_EXP")),
        ("Writing a baseline.", tool("file_editor", command="create", path=f"{d}/solve.py",
                                     file_text=("import shutil, sys\n"
                                                f"shutil.copy('{sub}', '{d}/predictions.csv')\n"
                                                "print('wrote predictions')\n"))),
        ("Running and validating it.", tool("terminal", command=f"cd {d} && python3 solve.py && validate {d}/predictions.csv",
                                            timeout=300)),
    ]
    if n < len(steps):
        return steps[n]
    if role == "submit" and n == len(steps):
        return "Submitting.", tool("terminal", command=(
            f'experiments submit {d}/predictions.csv --entry solve.py --hypothesis "A constant baseline in the sample '
            f'submission format scores the floor of the metric." --summary "{SUMMARY}" --details "{SUMMARY}" '
            f'--conclusion "The pipeline works end to end; the score is the floor." --tags baseline,constant'))
    if role == "submit":
        return "Submitted.", None
    if n == len(steps) and "--stop-early" in __import__("sys").argv:
        return "I am done for now.", None  # ends the conversation without submitting: the lab nudges (LAB_NUDGES)
    if "TIME IS UP" in last or n > 60:
        return "Out of time.", None
    return "Waiting for more time to pass.", tool("terminal", command="sleep 50; echo waited", timeout=120)


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            return self._send(200, {"object": "list", "data": [{"id": "qwen3.5-9B", "object": "model"}]})
        return self._send(200, {"ok": True})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        if not self.path.endswith("/chat/completions"):
            return self._send(404, {"error": "no such route"})
        msgs = body.get("messages") or []
        content, tc = script(msgs)
        reply = {"role": "assistant", "content": content}
        if tc:
            reply["tool_calls"] = [{"id": f"call_{len(msgs)}", "type": "function", "function": tc}]
        if TOK is not None:  # the model's own format; the reasoning goes to reasoning_content (SGLang's parser)
            n = sum(1 for m in msgs if m.get("role") == "assistant")
            thought = f"Step {n}: {content}"
            if tc:
                # every third reply carries an extra blank line before the call: the template trims it on re-render
                raw = (f"{thought}\n</think>\n\n" + ("\n" if n % 3 == 2 else "")
                       + qwen_xml(tc["name"], json.loads(tc["arguments"])) + "<|im_end|>")
                reply = {"role": "assistant", "content": "", "reasoning_content": thought,
                         "tool_calls": reply["tool_calls"]}
            else:
                raw = f"{thought}\n</think>\n\n{content}<|im_end|>"
                reply = {"role": "assistant", "content": content, "reasoning_content": thought}
            pids = body.get("input_ids") or list(TOK.apply_chat_template(
                qwen_norm(msgs), tools=[t.get("function", t) for t in body.get("tools") or []] or None, tokenize=True,
                add_generation_prompt=True))
            if isinstance(pids, dict):
                pids = pids["input_ids"]
            pids = list(pids)
            rids = list(TOK.encode(raw, add_special_tokens=False))
        else:
            prompt = "".join(render(m) for m in msgs) + "<|assistant|>"
            pids = list(prompt.encode())
            rids = list(render(reply)[len("<|assistant|>"):].encode())
        want = body.get("return_token_ids") or body.get("logprobs")
        ch = {"index": 0, "message": reply, "finish_reason": "tool_calls" if tc else "stop"}
        if want:
            ch["logprobs"] = {"content": [{"token": str(t), "logprob": -0.001 * ((i % 17) + 1), "bytes": None,
                                           "top_logprobs": []} for i, t in enumerate(rids)]}
        if body.get("return_prompt_token_ids"):
            ch["prompt_token_ids"] = pids
        if body.get("return_token_ids"):
            ch["response_token_ids"] = rids
        self._send(200, {"id": f"chatcmpl-{uuid.uuid4().hex}",
                         "object": "chat.completion", "created": 0, "model": body.get("model", "qwen3.5-9B"),
                         "choices": [ch], "usage": {"prompt_tokens": len(pids), "completion_tokens": len(rids),
                                                    "total_tokens": len(pids) + len(rids)},
                         "metadata": {"weight_version": "0"}})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--stop-early", action="store_true")
    a = ap.parse_args()
    if a.tokenizer:
        from transformers import AutoTokenizer
        TOK = AutoTokenizer.from_pretrained(a.tokenizer)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
