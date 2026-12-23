import json
import os
import subprocess
import sys
from pathlib import Path

import cc_runner

HERE = Path(__file__).resolve().parent
RUNNER = Path(cc_runner.__file__)


# The runner's oom-mark sweep (and mark_oom_preferred) raises oom_score_adj of EVERY process of this user started after
# a point in time: right inside a sandbox, but on a test host it also marks the user's unrelated processes, e.g. a
# second pytest run on the same node, whose own oom_score_adj then reads 1000 (test_oom_mark_sweep... and
# test_mark_oom_preferred failed that way when suites ran in parallel). So the runner and the marking test run in a PID
# namespace of their own (as the sandbox does) when the host allows it; PID 1 there is a shell, never the runner.
def _pidns_ok() -> bool:
    import shutil
    if not shutil.which("unshare"):
        return False
    return subprocess.run(["unshare", "-r", "--fork", "--pid", "--mount-proc", "true"], capture_output=True).returncode == 0


PIDNS = _pidns_ok()


def in_pidns(argv: list) -> list:
    return ["unshare", "-r", "--fork", "--pid", "--mount-proc", "sh", "-c", '"$@"; exit $?', "sh", *argv] if PIDNS else argv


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


def start_runner(tmp_path, **env):
    """One runner start as the agent class does it: python3 under the name msl-cc-supervisor (a symlink) on a copy
    of cc_runner.py without a .py name. Returns the CompletedProcess."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    logs = tmp_path / "logs"
    instr = tmp_path / "instruction.md"
    instr.write_text("Solve the task.")
    fake = tmp_path / "claude"
    fake.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_claude.py'} \"$@\"\n")
    fake.chmod(0o755)
    sup = tmp_path / "bin" / "msl-cc-supervisor"
    if not sup.exists():
        sup.parent.mkdir(exist_ok=True)
        sup.symlink_to(sys.executable)
        (tmp_path / "msl-cc-supervisor").write_text(RUNNER.read_text())
    e = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "CC_LOGS_DIR": str(logs), "CC_CLAUDE_BIN": str(fake),
         "FAKE_STATE": str(tmp_path / "state.json"), "LLM_BASE_URL": "http://llm:39317/sessions/t__1r0/v1",
         "LLM_API_KEY": "sek", "LLM_MODEL": "litellm_proxy/qwen", "CC_DEBUG": "0", **env}
    p = subprocess.run(in_pidns([str(sup), str(tmp_path / "msl-cc-supervisor"), str(instr)]), env=e,
                       capture_output=True, text=True, timeout=120)
    if PIDNS and p.returncode > 128:  # the namespace's shell reports a signal death as 128 + N: back to -N
        p.returncode = 128 - p.returncode
    return p


def results(tmp_path):
    logs = tmp_path / "logs"
    state = json.loads((tmp_path / "state.json").read_text())
    events = [json.loads(x) for x in (logs / "cc_runner.jsonl").read_text().splitlines()]
    return state, events, json.loads((logs / "steps.json").read_text()), logs


def run_runner(tmp_path, **env):
    p = start_runner(tmp_path, **env)
    assert p.returncode == 0, p.stdout + p.stderr
    return results(tmp_path)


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


def test_runner_name_has_no_kill_patterns(tmp_path):
    # the agent's pattern kills (grep python / run / train in /proc/*/cmdline, pkill python) must miss the runner
    state, _, _, _ = run_runner(tmp_path, MAX_ITERATIONS="1")
    cmd, comm = state["calls"][0]["parent_cmdline"], state["calls"][0]["parent_comm"]
    names = [os.path.basename(x) for x in cmd.split()]  # (the test's tmp dirs are named after the test)
    assert names[:2] == ["msl-cc-supervisor", "msl-cc-supervisor"], cmd
    for pat in ("python", "run", "train", "pred"):
        assert not any(pat in n for n in names) and pat not in comm, (pat, cmd, comm)


def test_sigterm_is_ignored(tmp_path):
    # the agent's `kill $(every pid)` sends SIGTERM to the runner too: it logs it and carries on
    state, events, steps, _ = run_runner(tmp_path, MAX_ITERATIONS="4", FAKE_TURNS_PER_RUN="2",
                                         FAKE_KILL_PARENT="TERM:1", LITE_MIN_REMAINING_S="10")
    assert any(e["event"] == "signal_ignored" and e["signal"] == "SIGTERM" for e in events)
    assert steps["steps"] == 4 and len(state["calls"]) == 2


def test_restart_after_sigkill_resumes_the_run(tmp_path):
    env = dict(MAX_ITERATIONS="6", FAKE_TURNS_PER_RUN="2", FAKE_KILL_PARENT="KILL:2", LITE_MIN_REMAINING_S="10",
               LITE_AGENT_SECONDS="3600")
    p = start_runner(tmp_path, **env)
    assert p.returncode == -9, p.stdout + p.stderr  # killed by "the agent" during its 2nd segment
    first = json.loads((tmp_path / "logs" / "cc_runner_state.json").read_text())
    p = start_runner(tmp_path, **env)  # what LiteClaudeCode.run does on a signal death
    assert p.returncode == 0, p.stdout + p.stderr
    state, events, steps, _ = results(tmp_path)
    calls = state["calls"]
    sid = calls[0]["argv"][calls[0]["argv"].index("--session-id") + 1]
    # 2 steps (seg 0) + 2 steps (seg 1, killed before its result) recounted from the transcript, then 2 more
    assert steps["steps"] == 6 and steps["restarts"] == 1
    assert calls[2]["argv"][calls[2]["argv"].index("--resume") + 1] == sid
    assert calls[2]["prompt"].startswith(cc_runner.RESTART_NOTE) and "2 agent steps" in calls[2]["prompt"]
    rs = [e for e in events if e["event"] == "restart"]
    assert len(rs) == 1 and rs[0]["steps"] == 4 and rs[0]["resume"] is True
    assert json.loads((tmp_path / "logs" / "cc_runner_state.json").read_text())["t0"] == first["t0"]
    # a third start after the run ended does nothing
    p = start_runner(tmp_path, **env)
    assert p.returncode == 0 and len(json.loads((tmp_path / "state.json").read_text())["calls"]) == 3


def test_restart_before_any_model_call_starts_over(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir(parents=True)
    import time
    (logs / "cc_runner_state.json").write_text(json.dumps({"t0": time.time() - 60, "session": "old", "seg": 1,
                                                           "cont": 0, "restarts": 0, "mark_since": None}))
    state, events, steps, _ = run_runner(tmp_path, MAX_ITERATIONS="2", LITE_MIN_REMAINING_S="10")
    c = state["calls"][0]["argv"]
    assert "--session-id" in c and c[c.index("--session-id") + 1] != "old" and state["calls"][0]["prompt"] == "Solve the task."
    assert steps["steps"] == 2


def test_restart_with_no_time_left_stops(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir(parents=True)
    import time
    (logs / "cc_runner_state.json").write_text(json.dumps({"t0": time.time() - 3590, "session": "s", "seg": 3,
                                                           "cont": 2, "restarts": 0}))
    p = start_runner(tmp_path, LITE_AGENT_SECONDS="3600", LITE_MIN_REMAINING_S="60")
    assert p.returncode == 0, p.stdout + p.stderr
    assert not (tmp_path / "state.json").exists()  # claude never started a segment
    events = [json.loads(x) for x in (logs / "cc_runner.jsonl").read_text().splitlines()]
    assert [e for e in events if e["event"] == "stop"][0]["reason"] == "time"
    assert not any(e["event"] == "segment_start" for e in events)


def test_oom_mark_sweep_marks_tool_commands_not_claude(tmp_path):
    state, events, _, _ = run_runner(tmp_path, MAX_ITERATIONS="1", FAKE_CHILD_WAIT="1.5", CC_OOM_MARK_S="0.2")
    c = state["calls"][0]
    assert c["child_adj"] == "1000" and c["own_adj"] != "1000"
    assert [e for e in events if e["event"] == "segment_end"][0]["oom_marked"] >= 1


MARK_TEST = r"""
import os, subprocess, sys
sys.path.insert(0, sys.argv[1])
import cc_runner
since = cc_runner.proc_start(os.getpid())
old = subprocess.Popen(["sleep", "30"])  # started after `since`
try:
    n = cc_runner.mark_oom_preferred(since, cc_runner.ancestors(os.getpid()))
    assert n >= 1 and open(f"/proc/{old.pid}/oom_score_adj").read().strip() == "1000", n
    assert open("/proc/self/oom_score_adj").read().strip() != "1000"
    # a later start time excludes it, and so does being a child of the spared process
    assert cc_runner.mark_oom_preferred(cc_runner.proc_start(old.pid) + 10 ** 6, set()) == 0
    kid = subprocess.Popen(["sleep", "30"])
    cc_runner.mark_oom_preferred(since, cc_runner.ancestors(os.getpid()), spare_children_of=os.getpid())
    assert open(f"/proc/{kid.pid}/oom_score_adj").read().strip() != "1000"
    kid.kill()
    kid.wait()
finally:
    old.kill()
    old.wait()
print("OK")
"""


def test_mark_oom_preferred(tmp_path):
    """In a PID namespace: on the host, marking every later process of this user would hit unrelated ones."""
    pytest = __import__("pytest")
    if not PIDNS:
        pytest.skip("no unprivileged PID namespace (unshare -r --pid): marking would reach this user's other processes")
    (tmp_path / "t.py").write_text(MARK_TEST)
    p = subprocess.run(in_pidns([sys.executable, str(tmp_path / "t.py"), str(RUNNER.parent)]), capture_output=True,
                       text=True, timeout=120)
    assert p.returncode == 0 and "OK" in p.stdout, p.stdout + p.stderr


def test_kill_stale_claude():
    p = subprocess.Popen(["sleep", "30"], start_new_session=True)
    assert cc_runner.kill_stale_claude(p.pid, cc_runner.proc_start(p.pid) + 1) is False  # a reused PID: left alone
    assert cc_runner.kill_stale_claude(p.pid, cc_runner.proc_start(p.pid)) is True
    assert p.wait(timeout=10) == -9
    assert cc_runner.kill_stale_claude(None, None) is False


def test_agent_runner_command_and_restart_policy():
    pytest = __import__("pytest")
    agent = pytest.importorskip("claude_code_agent")
    cmd = agent.runner_command()
    started = cmd.split("exec ", 1)[1].split(">>")[0]
    assert cmd.count("exec ") == 1 and started.startswith(agent.SUPERVISOR_BIN + " " + agent.SUPERVISOR_SCRIPT)
    for pat in ("python", "run", "train"):
        assert pat not in started
    assert agent.killed_by_signal(137) and agent.killed_by_signal(143) and agent.killed_by_signal(-9)
    assert not agent.killed_by_signal(0) and not agent.killed_by_signal(1) and not agent.killed_by_signal(None)


def _run_agent(tmp_path, rcs, **env):
    """LiteClaudeCode.run against a fake environment whose runner execs return `rcs` in turn."""
    import asyncio
    import logging
    import types
    pytest = __import__("pytest")
    agent = pytest.importorskip("claude_code_agent")
    tmp_path.mkdir(parents=True, exist_ok=True)
    execs = []

    class Env:
        async def upload_file(self, source_path, target_path):
            pass

        async def exec(self, command, user=None, **kw):
            execs.append(command)
            return types.SimpleNamespace(return_code=rcs[len(execs) - 1], stdout="", stderr="")

    me = types.SimpleNamespace(logs_dir=tmp_path, logger=logging.getLogger("t"), render_instruction=lambda s: s)
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        asyncio.run(agent.LiteClaudeCode.run(me, "Solve.", Env(), None))
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    return agent, execs


def test_agent_restarts_a_killed_runner(tmp_path):
    agent, execs = _run_agent(tmp_path, [137, 143, 0])
    assert execs == [agent.runner_command()] * 3
    assert [r["rc"] for r in json.loads((tmp_path / "cc_runner_restarts.json").read_text())] == [137, 143]


def test_agent_gives_up_restarting_without_failing_the_trial(tmp_path):
    agent, execs = _run_agent(tmp_path, [137] * 10, CC_RUNNER_RESTARTS="2")
    assert len(execs) == 3  # first start + 2 restarts, then run() returns: the verifier grades what is there
    agent, execs = _run_agent(tmp_path / "x", [137, 0], LITE_AGENT_SECONDS="100", LITE_MIN_REMAINING_S="600")
    assert len(execs) == 1  # no time left for a restart


def test_agent_runner_bug_still_fails(tmp_path):
    pytest = __import__("pytest")
    with pytest.raises(RuntimeError, match="cc_runner exited 1"):
        _run_agent(tmp_path, [1])


def test_idle_segments_are_paced(tmp_path):
    # text-only 1-step segments: waits of 1, 2, 3 (cap) s before the continues, noted in the continue message
    state, events, steps, _ = run_runner(tmp_path, MAX_ITERATIONS="4", FAKE_TURNS_PER_RUN="1", FAKE_TEXT_ONLY="1",
                                         CC_IDLE_WAIT_S="1", CC_IDLE_WAIT_MAX_S="3", LITE_AGENT_SECONDS="3600",
                                         LITE_MIN_REMAINING_S="10")
    waits = [e for e in events if e["event"] == "idle_wait"]
    # (outside a sandbox other processes of this user may end meanwhile and wake a wait early: "job_ended")
    assert [w["max_s"] for w in waits] == [1, 2, 3] and all(w["woke"] in ("timeout", "job_ended") for w in waits)
    assert [w["streak"] for w in waits] == [1, 2, 3] and steps["steps"] == 4
    assert "the harness waited 0 h 00 min" in state["calls"][1]["prompt"]
    assert "The run is not over" in state["calls"][1]["prompt"]


def test_idle_wait_wakes_when_a_background_job_ends(tmp_path):
    state, events, steps, _ = run_runner(tmp_path, MAX_ITERATIONS="2", FAKE_TURNS_PER_RUN="1", FAKE_TEXT_ONLY="1",
                                         FAKE_DETACHED_JOB_S="10", CC_IDLE_WAIT_S="90", LITE_AGENT_SECONDS="3600",
                                         LITE_MIN_REMAINING_S="10")
    w = [e for e in events if e["event"] == "idle_wait"][0]
    assert w["woke"] == "job_ended" and w["jobs"] >= 1 and w["waited_s"] < 60, w
    assert "until one of your background processes ended" in state["calls"][1]["prompt"]


def test_working_segments_are_not_paced(tmp_path):
    _, events, steps, _ = run_runner(tmp_path, MAX_ITERATIONS="3", FAKE_TURNS_PER_RUN="1", CC_IDLE_WAIT_S="60",
                                     LITE_MIN_REMAINING_S="10")
    assert steps["steps"] == 3 and not any(e["event"] == "idle_wait" for e in events)  # each segment ran a tool


def test_agent_processes_skips_zombies_and_old():
    since = cc_runner.proc_start(os.getpid())
    p = subprocess.Popen(["sleep", "30"])
    z = subprocess.Popen(["true"])
    import time
    time.sleep(0.5)  # z exits and stays a zombie until waited for
    try:
        jobs = {pid for pid, _ in cc_runner.agent_processes(since, set())}
        assert p.pid in jobs and z.pid not in jobs
        assert p.pid not in {pid for pid, _ in cc_runner.agent_processes(since, set(), spare_children_of=os.getpid())}
        assert not cc_runner.agent_processes(cc_runner.proc_start(p.pid) + 10 ** 6, set())
    finally:
        p.kill(), p.wait(), z.wait()
