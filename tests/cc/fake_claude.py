#!/usr/bin/env python3
"""A stand-in for `claude -p --output-format stream-json` (tests/cc/test_cc_runner.py).

FAKE_STATE: a JSON file {"calls": [...]} that records each invocation's argv and stdin prompt. Each invocation makes
min(FAKE_TURNS_PER_RUN, --max-turns) model calls (one tool_use each, plus a thinking block), then ends with a result
event (subtype success, or error_max_turns when it hit --max-turns). FAKE_SLEEP: seconds per model call.
FAKE_KILL_PARENT=<SIG>:<call>: on that invocation (1-based), after its model calls, send SIG (KILL, TERM) to the
runner (the agent's `kill -9 <every python>`). FAKE_CHILD_WAIT=<s>: start a `sleep` child (a tool command), wait, and
record its oom_score_adj and this process's own (the runner's oom-mark sweep). FAKE_TEXT_ONLY=1: model calls answer
with text and no tool call. FAKE_DETACHED_JOB_S=<s>: leave a detached `sleep <s>` running (a background job)."""
import json, os, signal, subprocess, sys, time, uuid

argv = sys.argv[1:]
if argv == ["--version"]:
    print("2.1.332 (Claude Code)")
    sys.exit(0)
prompt = sys.stdin.read()
state_f = os.environ["FAKE_STATE"]
state = json.load(open(state_f)) if os.path.exists(state_f) else {"calls": []}
def _read(path):
    try:
        return open(path, "rb").read().replace(b"\0", b" ").decode().strip()
    except OSError:
        return None


state["calls"].append({"argv": argv, "prompt": prompt, "parent_cmdline": _read(f"/proc/{os.getppid()}/cmdline"),
                       "parent_comm": _read(f"/proc/{os.getppid()}/comm"), "env": {k: os.environ.get(k) for k in (
    "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "DISABLE_TELEMETRY", "DISABLE_AUTOUPDATER", "HTTPS_PROXY",
    "BASH_MAX_TIMEOUT_MS", "CLAUDE_CONFIG_DIR")}})
json.dump(state, open(state_f, "w"))
max_turns = int(argv[argv.index("--max-turns") + 1])
sid = argv[argv.index("--resume") + 1] if "--resume" in argv else argv[argv.index("--session-id") + 1]
n = min(int(os.environ.get("FAKE_TURNS_PER_RUN", "3")), max_turns)
print(json.dumps({"type": "system", "subtype": "init", "session_id": sid}), flush=True)
if os.environ.get("FAKE_DETACHED_JOB_S"):  # a `nohup train.py &` that outlives this claude process
    subprocess.Popen(["sleep", os.environ["FAKE_DETACHED_JOB_S"]], start_new_session=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # (not holding claude's stdout open)
for i in range(n):
    mid = "msg_" + uuid.uuid4().hex
    print(json.dumps({"type": "assistant", "session_id": sid, "parent_tool_use_id": None,
                      "message": {"id": mid, "content": [{"type": "thinking", "thinking": "hm"}]}}), flush=True)
    if os.environ.get("FAKE_TEXT_ONLY") == "1":  # "Waiting..." / "Confirmed, final": a reply without a tool call
        print(json.dumps({"type": "assistant", "session_id": sid, "parent_tool_use_id": None,
                          "message": {"id": mid, "content": [{"type": "text", "text": "Confirmed."}]}}), flush=True)
        continue
    print(json.dumps({"type": "assistant", "session_id": sid, "parent_tool_use_id": None,
                      "message": {"id": mid, "content": [{"type": "tool_use", "id": f"t{i}", "name": "Bash",
                                                          "input": {"command": "ls"}}]}}), flush=True)
    print(json.dumps({"type": "user", "session_id": sid, "message": {"content": [
        {"type": "tool_result", "tool_use_id": f"t{i}", "content": "ok"}]}}), flush=True)
    time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
call = len(state["calls"])
if os.environ.get("FAKE_CHILD_WAIT"):
    child = subprocess.Popen(["sleep", "30"])
    time.sleep(float(os.environ["FAKE_CHILD_WAIT"]))
    state["calls"][-1]["child_adj"] = _read(f"/proc/{child.pid}/oom_score_adj")
    state["calls"][-1]["own_adj"] = _read("/proc/self/oom_score_adj")
    child.kill()
    json.dump(state, open(state_f, "w"))
kp = os.environ.get("FAKE_KILL_PARENT", "")
if kp and int(kp.split(":")[1]) == call:
    time.sleep(0.5)  # let the runner log this segment's model calls first
    os.kill(os.getppid(), getattr(signal, "SIG" + kp.split(":")[0]))
    if kp.startswith("KILL"):
        sys.exit(137)
print(json.dumps({"type": "result", "subtype": "error_max_turns" if n >= max_turns else "success",
                  "num_turns": n, "session_id": sid}), flush=True)
