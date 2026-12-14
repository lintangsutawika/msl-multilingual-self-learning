"""Smoke client for the inference pool: agent-like chat completions (OpenHands-style tools, multi-turn
history with a tool call + validate output) sent through the forwarder (local mode) as
/sessions/<trial>/v1/chat/completions, then checks of the spool records the forwarder wrote.

    python3 smoke_pool_client.py send  --forwarder http://127.0.0.1:PORT --secret-file F --tag T \
        [--n 8] [--seconds 0] [--concurrency 8] [--replay <spool.jsonl> --tokenizer <hf dir>]
    python3 smoke_pool_client.py check --spool <dir> --tag T [--expect-version V]

`send --seconds S` keeps --concurrency loops of calls going for S seconds (traffic across a swap).
`--replay` decodes the task prompt of a real spool record (turn 0) and uses it as the user message.
Stdlib only (+ transformers for --replay). Prints one JSON summary.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import time
import urllib.request

TOOLS = [
    {"type": "function", "function": {
        "name": "terminal", "description": "Execute a bash command in the terminal.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "The bash command to execute."},
            "is_input": {"type": "boolean"}, "timeout": {"type": "number"}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "file_editor", "description": "View, create and edit files.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "enum": ["view", "create", "str_replace", "insert", "undo_edit"]},
            "path": {"type": "string"}, "file_text": {"type": "string"},
            "old_str": {"type": "string"}, "new_str": {"type": "string"}},
            "required": ["command", "path"]}}},
    {"type": "function", "function": {
        "name": "finish", "description": "Finish the task.",
        "parameters": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}}},
]
SYSTEM = ("You are OpenHands agent, a helpful AI assistant that can interact with a computer to solve tasks. "
          "You solve Kaggle-style machine learning tasks in /home/agent/workspace. Use the tools; "
          "validate a submission with `validate submission.csv`.")
TASK = ("Train a model for the competition in /home/agent/data and write submission.csv. "
        "Start by listing the data directory.")


def replay_task(spool: str, tok_dir: str) -> str:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir)
    for line in open(spool):
        r = json.loads(line)
        if r.get("turn") == 0 and r.get("prompt_token_ids"):
            text = tok.decode(r["prompt_token_ids"])
            user = text.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
            return user[:8000]
    raise SystemExit(f"no turn-0 record in {spool}")


def messages(task: str, i: int) -> list:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    if i % 2:  # multi-turn: a terminal call, its output, a validate call with a score
        msgs += [
            {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}a", "type": "function", "function": {
                "name": "terminal", "arguments": json.dumps({"command": "ls /home/agent/data"})}}]},
            {"role": "tool", "tool_call_id": f"call_{i}a", "content": "train.csv\ntest.csv\nsample_submission.csv"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}b", "type": "function", "function": {
                "name": "terminal", "arguments": json.dumps({"command": "validate submission.csv"})}}]},
            {"role": "tool", "tool_call_id": f"call_{i}b", "content": "score=0.71234"},
        ]
    return msgs


def call(base: str, secret: str, trial: str, task: str, i: int) -> dict:
    body = {"model": "qwen3.5-9B", "messages": messages(task, i), "tools": TOOLS, "tool_choice": "auto",
            "temperature": 1.0, "top_p": 0.95, "max_tokens": 768}
    req = urllib.request.Request(f"{base}/sessions/{trial}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {secret}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        resp = json.loads(r.read())
    ch = resp["choices"][0]
    return {"trial": trial, "t0": t0, "t1": time.time(), "finish": ch.get("finish_reason"),
            "tool_calls": [tc["function"]["name"] for tc in (ch["message"].get("tool_calls") or [])],
            "client_sees_token_ids": any(k in ch for k in ("prompt_token_ids", "response_token_ids", "token_ids")),
            "metadata": resp.get("metadata")}


def send(a) -> dict:
    secret = open(a.secret_file).read().strip()
    task = replay_task(a.replay, a.tokenizer) if a.replay else TASK
    out = []
    if a.seconds <= 0:
        with cf.ThreadPoolExecutor(a.concurrency) as ex:
            out = list(ex.map(lambda i: call(a.forwarder, secret, f"pool-smoke-{a.tag}-{i}", task, i), range(a.n)))
    else:
        stop = time.time() + a.seconds

        def loop(w: int) -> list:
            res, k = [], 0
            while time.time() < stop:
                try:
                    res.append(call(a.forwarder, secret, f"pool-smoke-{a.tag}-w{w}", task, k))
                except Exception as e:
                    res.append({"error": str(e)[:300], "t1": time.time()})
                k += 1
            return res
        with cf.ThreadPoolExecutor(a.concurrency) as ex:
            for r in ex.map(loop, range(a.concurrency)):
                out += r
    return {"calls": len(out), "errors": [r for r in out if "error" in r][:5],
            "finish": collections.Counter(r.get("finish") for r in out),
            "with_tool_calls": sum(bool(r.get("tool_calls")) for r in out),
            "tools": collections.Counter(t for r in out for t in r.get("tool_calls", [])),
            "client_sees_token_ids": sum(bool(r.get("client_sees_token_ids")) for r in out),
            "metadata_versions": collections.Counter(str((r.get("metadata") or {}).get("weight_version")) for r in out),
            "replayed_task": bool(a.replay), "t_first": min((r["t0"] for r in out if "t0" in r), default=None),
            "t_last": max((r["t1"] for r in out), default=None)}


def check(a) -> dict:
    recs = []
    for f in sorted(os.listdir(a.spool)):
        if f.startswith(f"pool-smoke-{a.tag}-") and f.endswith(".jsonl"):
            recs += [json.loads(l) for l in open(os.path.join(a.spool, f))]
    bad = [r["id"] for r in recs if not (r.get("prompt_token_ids") and r.get("response_token_ids")
                                         and r.get("ids_logprobs_aligned") and isinstance(r.get("weight_version"), int))]
    by_v = collections.Counter(r.get("weight_version") for r in recs)
    src = collections.Counter(r.get("weight_version_source") for r in recs)
    # floor (file) at call start must never exceed the engine version that served it
    floor_violations = [r["id"] for r in recs if r.get("weight_version_floor") and r["weight_version_floor"][0] is not None
                        and r["weight_version_floor"][0] > r["weight_version"]]
    out = {"records": len(recs), "bad_records": bad[:5], "n_bad": len(bad), "weight_versions": dict(by_v),
           "sources": dict(src), "floor_gt_engine": floor_violations[:5],
           "mean_prompt_ids": sum(len(r["prompt_token_ids"] or []) for r in recs) / max(1, len(recs)),
           "mean_response_ids": sum(len(r["response_token_ids"] or []) for r in recs) / max(1, len(recs)),
           "with_tool_calls": sum(bool(r.get("tool_calls")) for r in recs),
           "validate_scores_seen": sum(bool(r.get("observed_validate_scores")) for r in recs)}
    if a.after_ts:
        late = [r for r in recs if r["ts"] - r["latency_s"] >= a.after_ts]
        out["started_after_ts"] = {"n": len(late), "versions": dict(collections.Counter(r["weight_version"] for r in late))}
        early = [r for r in recs if r["ts"] - r["latency_s"] < a.after_ts]
        out["started_before_ts"] = {"n": len(early), "versions": dict(collections.Counter(r["weight_version"] for r in early))}
    if a.expect_version is not None:
        out["all_expected"] = bool(recs) and all(r["weight_version"] == a.expect_version for r in recs)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["send", "check"])
    ap.add_argument("--forwarder")
    ap.add_argument("--secret-file")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--replay")
    ap.add_argument("--tokenizer")
    ap.add_argument("--spool")
    ap.add_argument("--expect-version", type=int)
    ap.add_argument("--after-ts", type=float)
    a = ap.parse_args()
    print(json.dumps(send(a) if a.cmd == "send" else check(a), indent=1, default=str))


if __name__ == "__main__":
    main()
