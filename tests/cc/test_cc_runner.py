import json
import os
import subprocess
import sys
from pathlib import Path

import cc_runner

HERE = Path(__file__).resolve().parent
RUNNER = Path(cc_runner.__file__)


def test_claude_env_routes_to_forwarder_and_silences_anthropic():
    env = cc_runner.claude_env({"LLM_BASE_URL": "http://127.0.0.1:18080/sessions/task__1r0/v1", "LLM_API_KEY": "sek",
                                "LLM_MODEL": "litellm_proxy/qwen3.5-9B", "CC_MODEL": "qwen3.6-35B-A3B",
                                "TERMINAL_MAX_TIMEOUT": "1800", "ANTHROPIC_AUTH_TOKEN": "x", "PATH": "/usr/bin"})
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18080/sessions/task__1r0"
    assert env["ANTHROPIC_API_KEY"] == "sek" and "ANTHROPIC_AUTH_TOKEN" not in env
    for k in ("ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
              "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL"):
        assert env[k] == "qwen3.6-35B-A3B"
    for k in ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "DISABLE_TELEMETRY", "DISABLE_AUTOUPDATER",
              "DISABLE_ERROR_REPORTING", "IS_SANDBOX"):
        assert env[k] == "1"
    assert env["BASH_MAX_TIMEOUT_MS"] == "1800000" and env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "16384"
    assert env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == str(262144 - 16384)
    assert env["PATH"].split(":")[0] == os.path.dirname(cc_runner.CLAUDE)
    # model from LLM_MODEL when CC_MODEL is unset
    assert cc_runner.claude_env({"LLM_BASE_URL": "http://x/v1", "LLM_MODEL": "litellm_proxy/m"})["ANTHROPIC_MODEL"] == "m"


def test_claude_cmd():
    c = cc_runner.claude_cmd("sid", resume=False, max_turns=150, seg=0, base={})
    assert c[1] == "-p" and "--session-id" in c and "--resume" not in c
    assert c[c.index("--max-turns") + 1] == "150" and c[c.index("--output-format") + 1] == "stream-json"
    assert "--dangerously-skip-permissions" in c and "WebSearch" in c[c.index("--disallowedTools") + 1].split(",")
    assert json.loads(c[c.index("--settings") + 1])["skipWebFetchPreflight"] is True
    r = cc_runner.claude_cmd("sid", resume=True, max_turns=0, seg=2, base={"CC_DEBUG": "0"})
    assert r[r.index("--resume") + 1] == "sid" and r[r.index("--max-turns") + 1] == "1" and "--debug-file" not in r


def test_step_counter_counts_model_calls_not_blocks():
    c = cc_runner.StepCounter()
    for ev in [{"type": "system", "session_id": "s"},
               {"type": "assistant", "message": {"id": "m1", "content": [{"type": "thinking", "thinking": "x"}]}},
               {"type": "assistant", "message": {"id": "m1", "content": [{"type": "text", "text": "x"}]}},
               {"type": "assistant", "message": {"id": "m1", "content": [{"type": "tool_use", "name": "Bash"}]}},
               {"type": "assistant", "message": {"id": "m1", "content": [{"type": "tool_use", "name": "Read"}]}},
               {"type": "assistant", "message": {"id": "m2", "content": [{"type": "tool_use", "name": "Bash"}]}},
               {"type": "assistant", "parent_tool_use_id": "t", "message": {"id": "m3", "content": [
                   {"type": "tool_use", "name": "Grep"}]}},
               {"type": "result", "subtype": "success", "num_turns": 2}]:
        c.feed(ev)
    assert (c.steps, c.sub_steps, c.tool_calls, c.thinking_blocks) == (2, 1, 4, 1)
    assert c.tools == {"Bash": 2, "Read": 1, "Grep": 1} and c.result["subtype"] == "success" and c.session_id == "s"


def test_stop_reason_and_message():
    assert cc_runner.stop_reason(0, 9999, 600, 0, 50, 0, 5, True) == "steps"
    assert cc_runner.stop_reason(10, 100, 600, 0, 50, 0, 5, True) == "time"
    assert cc_runner.stop_reason(10, 9999, 600, 0, 50, 0, 5, False) == "no_auto_continue"
    assert cc_runner.stop_reason(10, 9999, 600, 0, 50, 5, 5, True) == "errors"
    assert cc_runner.stop_reason(10, 9999, 600, 50, 50, 0, 5, True) == "continues"
    assert cc_runner.stop_reason(10, 9999, 600, 500, 0, 0, 5, True) is None  # 0 = no continuation cap
    assert cc_runner.stop_reason(10, 9999, 600, 3, 50, 1, 5, True) is None
    m = cc_runner.continue_message(3 * 3600 + 5 * 60, 600, 120, 30, None)
    assert "3 h 05 min" in m and "120 agent steps" in m and "30 steps" in m and "does NOT exist" in m
    assert "(17 data rows)" in cc_runner.continue_message(100, 1, 1, 1, 17)


def test_blocked_hosts():
    assert cc_runner.blocked("api.anthropic.com") and cc_runner.blocked("statsig.anthropic.com")
    assert cc_runner.blocked("claude.ai") and cc_runner.blocked("downloads.claude.ai")
    assert not cc_runner.blocked("pypi.org") and not cc_runner.blocked("files.pythonhosted.org")
    assert not cc_runner.blocked("notanthropic.com")


def run_runner(tmp_path, **env):
    logs = tmp_path / "logs"
    instr = tmp_path / "instruction.md"
    instr.write_text("Solve the task.")
    fake = tmp_path / "claude"
    fake.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_claude.py'} \"$@\"\n")
    fake.chmod(0o755)
    e = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "CC_LOGS_DIR": str(logs), "CC_CLAUDE_BIN": str(fake),
         "FAKE_STATE": str(tmp_path / "state.json"), "LLM_BASE_URL": "http://llm:39317/sessions/t__1r0/v1",
         "LLM_API_KEY": "sek", "LLM_MODEL": "litellm_proxy/qwen", "CC_DEBUG": "0", **env}
    p = subprocess.run([sys.executable, str(RUNNER), str(instr)], env=e, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    state = json.loads((tmp_path / "state.json").read_text())
    events = [json.loads(x) for x in (logs / "cc_runner.jsonl").read_text().splitlines()]
    return state, events, json.loads((logs / "steps.json").read_text()), logs


def test_auto_continue_until_step_cap(tmp_path):
    state, events, steps, logs = run_runner(tmp_path, MAX_ITERATIONS="7", FAKE_TURNS_PER_RUN="3",
                                            LITE_AGENT_SECONDS="3600", LITE_MIN_REMAINING_S="10")
    calls = state["calls"]
    # 3 + 3 + 1 (max-turns = steps left) = 7 steps in 3 segments
    assert [c["argv"][c["argv"].index("--max-turns") + 1] for c in calls] == ["7", "4", "1"]
    assert "--session-id" in calls[0]["argv"] and all("--resume" in c["argv"] for c in calls[1:])
    sid = calls[0]["argv"][calls[0]["argv"].index("--session-id") + 1]
    assert all(c["argv"][c["argv"].index("--resume") + 1] == sid for c in calls[1:])
    assert calls[0]["prompt"] == "Solve the task."
    assert "The run is not over" in calls[1]["prompt"] and "4 agent steps" in calls[1]["prompt"]
    assert "1 agent steps" in calls[2]["prompt"]
    assert calls[0]["env"]["ANTHROPIC_BASE_URL"] == "http://llm:39317/sessions/t__1r0"
    assert calls[0]["env"]["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1" and calls[0]["env"]["HTTPS_PROXY"] is None
    assert steps["steps"] == 7 and steps["tool_calls"] == 7 and steps["continues"] == 2 and steps["segments"] == 3
    assert events[-2]["event"] == "stop" and events[-2]["reason"] == "steps"
    lines = [json.loads(x) for x in (logs / "claude-code.jsonl").read_text().splitlines()]
    assert {x["_seg"] for x in lines} == {0, 1, 2} and sum(x["type"] == "result" for x in lines) == 3


def test_no_auto_continue(tmp_path):
    state, events, steps, _ = run_runner(tmp_path, MAX_ITERATIONS="100", FAKE_TURNS_PER_RUN="2",
                                         LITE_AUTO_CONTINUE="0", LITE_MIN_REMAINING_S="10")
    assert len(state["calls"]) == 1 and steps["steps"] == 2
    assert [e for e in events if e["event"] == "stop"][0]["reason"] == "no_auto_continue"


def test_wall_clock_kill(tmp_path):
    # 3 s budget, each model call 1 s, 100 calls per run: killed at the deadline, no continuation (time < min)
    state, events, steps, _ = run_runner(tmp_path, MAX_ITERATIONS="100", FAKE_TURNS_PER_RUN="100", FAKE_SLEEP="1",
                                         LITE_AGENT_SECONDS="3", LITE_MIN_REMAINING_S="1", CC_KILL_GRACE_S="2")
    assert len(state["calls"]) == 1 and 1 <= steps["steps"] <= 5
    assert [e for e in events if e["event"] == "kill"][0]["why"] == "time"
    assert [e for e in events if e["event"] == "stop"][0]["reason"] == "time"


def test_egress_guard_env(tmp_path):
    state, _, steps, logs = run_runner(tmp_path, MAX_ITERATIONS="1", CC_EGRESS_GUARD="1")
    px = state["calls"][0]["env"]["HTTPS_PROXY"]
    assert px.startswith("http://127.0.0.1:") and steps["egress_hosts"] == {}


def test_egress_guard_refuses_anthropic(tmp_path):
    import socket
    g = cc_runner.EgressGuard(str(tmp_path / "egress.jsonl"))
    g.start()
    s = socket.create_connection(("127.0.0.1", g.port))
    s.sendall(b"CONNECT api.anthropic.com:443 HTTP/1.1\r\nHost: api.anthropic.com:443\r\n\r\n")
    assert s.recv(100).startswith(b"HTTP/1.1 403")
    s.close()
    rec = [json.loads(x) for x in (tmp_path / "egress.jsonl").read_text().splitlines()]
    assert rec == [{**rec[0], "event": "blocked", "host": "api.anthropic.com", "port": 443, "method": "CONNECT"}]


def test_no_continuation_cap_by_default(tmp_path):
    # LITE_MAX_CONTINUES unset = no cap (was 50): 1 step per segment, 60 steps -> 59 continues, ended by the steps
    state, events, steps, _ = run_runner(tmp_path, MAX_ITERATIONS="60", FAKE_TURNS_PER_RUN="1",
                                         LITE_AGENT_SECONDS="3600", LITE_MIN_REMAINING_S="10")
    assert steps["steps"] == 60 and steps["continues"] == 59 and len(state["calls"]) == 60
    assert [e for e in events if e["event"] == "stop"][0]["reason"] == "steps"


def test_explicit_continuation_cap(tmp_path):
    s2, e2, st2, _ = run_runner(tmp_path, MAX_ITERATIONS="60", FAKE_TURNS_PER_RUN="1",
                                LITE_MAX_CONTINUES="3", LITE_MIN_REMAINING_S="10")
    assert st2["continues"] == 3 and [e for e in e2 if e["event"] == "stop"][0]["reason"] == "continues"

