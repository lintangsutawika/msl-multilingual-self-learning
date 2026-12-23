"""Stage 0(c): OpenHands' own terminal semantics on the remote tmux backend (src/agents/remote_tmux.py), with every
tmux call going through the (fake) environment's exec: commands and exit codes, the no-change timeout, the hard
timeout, pool follow-ups (empty command, input, C-c) on the still-running pane, a second command in another pane,
the in-sandbox read wait, and env isolation (nothing of this process's environment reaches the shells)."""
import os
import time

import pytest

from conftest import REPO, SANDBOX_ENV, TMUX_DIR, need_tmux


@pytest.fixture
def term(bridge, sock, monkeypatch):
    need_tmux()
    from src.agents import remote_tmux as rt
    monkeypatch.setattr(rt, "HELPER", str(REPO / "src/agents/sandbox/lab_sandbox.py"))
    monkeypatch.setenv("MSL_HOST_SECRET", "host-only-value")   # must never reach the sandbox shell
    sbx = rt.SandboxTmux(bridge, sock, SANDBOX_ENV, nice=None)
    made = []

    def make(env=None, no_change=None):
        ex = rt.RemoteTerminalExecutor(sbx, "/tmp", env=env, no_change_timeout_seconds=no_change)
        made.append(ex)
        return ex
    yield make, sbx, bridge
    for ex in made:
        ex.close()


def run(ex, command, **kw):
    from openhands.tools.terminal.definition import TerminalAction
    return ex(TerminalAction(command=command, **kw))


def test_command_output_and_exit_code(term):
    make, sbx, bridge = term
    ex = make()
    o = run(ex, "echo hello-$((40+2))")
    assert "hello-42" in o.text and o.exit_code == 0
    o = run(ex, "false")
    assert o.exit_code == 1
    o = run(ex, "cd /tmp && pwd")
    assert "/tmp" in o.text
    kinds = bridge.stats.summary()["kinds"]
    assert kinds["tmux"]["n"] > 0 and kinds["read"]["n"] > 0   # every tmux call went through exec


def test_env_isolation(term):
    make, sbx, bridge = term
    ex = make(env={"LAB_EXP": "exp_abc", "TMPDIR": "/tmp"})
    o = run(ex, 'echo "[${MSL_HOST_SECRET:-unset}] [$SANDBOX_MARK] [$LAB_EXP] [$AI_AGENT]"')
    assert "[unset] [in-the-sandbox] [exp_abc] [openhands]" in o.text
    o = run(ex, "env")
    assert "host-only-value" not in o.text and "MSL_HOST_SECRET" not in o.text
    for k in ("VIRTUAL_ENV", "PYTEST_CURRENT_TEST"):  # this process's environment
        if os.environ.get(k):
            assert f"{k}=" not in o.text
    assert sbx.start_env["SANDBOX_MARK"] == "in-the-sandbox" and "MSL_HOST_SECRET" not in sbx.start_env


def test_hard_timeout_then_follow_up_and_ctrl_c(term):
    make, sbx, bridge = term
    ex = make()
    t0 = time.time()
    o = run(ex, "for i in 1 2 3 4 5 6 7 8; do echo tick$i; sleep 1; done; echo finished", timeout=2)
    assert time.time() - t0 < 10 and "tick1" in o.text and "finished" not in o.text
    assert o.exit_code == -1                                   # still running
    o = run(ex, "", is_input=False, timeout=10)                # empty command: more output of the same command
    assert "finished" in o.text or "tick" in o.text
    o = run(ex, "sleep 30", timeout=1)
    assert o.exit_code == -1
    o = run(ex, "C-c", is_input=True)                          # interrupts it in ITS pane
    o2 = run(ex, "echo after")
    assert "after" in o2.text and o2.exit_code == 0


def test_no_change_timeout_and_other_pane(term):
    make, sbx, bridge = term
    ex = make(no_change=3)
    t0 = time.time()
    o = run(ex, "sleep 25; echo late")                         # no timeout: returns after 3 s without output
    assert 2.5 < time.time() - t0 < 15 and o.exit_code == -1
    assert "no new output after 3 seconds" in o.metadata.suffix.lower()
    o = run(ex, "echo next-command")                           # OpenHands 1.62: an independent command takes the
    assert "next-command" in o.text and o.exit_code == 0      # free pane and interrupts what still ran there
    assert len(ex._pool._all_panes) == 1


def test_read_wait_cuts_polls(term):
    make, sbx, bridge = term
    ex = make()
    n0 = dict((k, v["n"]) for k, v in bridge.stats.summary()["kinds"].items())
    t0 = time.time()
    o = run(ex, "sleep 8; echo done8", timeout=30)
    el = time.time() - t0
    assert "done8" in o.text
    s = bridge.stats.summary()["kinds"]
    reads = s.get("read", {}).get("n", 0) - n0.get("read", 0) + s.get("read_wait", {}).get("n", 0) - n0.get("read_wait", 0)
    assert s.get("read_wait", {}).get("n", 0) > 0
    assert reads / el < 2.0, (reads, el)                       # vs ~2+/s with one exec per 0.5 s poll


def test_prefix_jail_and_nice(bridge, sock):
    from src.agents.remote_tmux import SandboxTmux
    sbx = SandboxTmux(bridge, sock, SANDBOX_ENV, nice="/usr/bin/nice")
    env = sbx.terminal_env({"LAB_JAIL_PID1": "123", "LAB_JAIL_USER": "1000:1000:agent:/home/agent"})
    p = sbx.prefix(env)
    assert p[:6] == ["nsenter", "--target", "123", "--pid", "--mount", "--"]
    assert p[6:9] == ["setpriv", "--reuid", "1000"] and p[-3:] == ["/usr/bin/nice", "-n", "10"]
    assert sbx.prefix(sbx.terminal_env({"OH_TERMINAL_PROCESS_PRIORITY": "none"})) == []
    assert sbx.terminal_env({})["LANG"] == "C.UTF-8" and "LC_CTYPE" not in sbx.terminal_env({})
    sbx2 = SandboxTmux(bridge, sock, {"PATH": "/bin"}, nice=None)
    assert sbx2.terminal_env({})["LC_CTYPE"] == "C.UTF-8"       # no UTF-8 locale in the sandbox: as OpenHands does


def test_other_libtmux_servers_untouched(term, monkeypatch):
    """The dispatch only routes msl-remote servers; a plain libtmux Server still runs the local binary."""
    import libtmux.common as c
    monkeypatch.setenv("PATH", f"{TMUX_DIR}:{os.environ['PATH']}")
    monkeypatch.setenv("LD_LIBRARY_PATH", os.path.expanduser("~/msl-ext-venv/tmux/lib"))
    from src.agents import remote_tmux as rt
    rt.install()
    proc = c.tmux_cmd("-V")
    assert proc.stdout and proc.stdout[0].startswith("tmux")


def test_same_observations_as_local_openhands(term, monkeypatch):
    """Differential: the same actions through OpenHands' own local TerminalExecutor (this node's tmux) and through the
    remote backend give the same observations (text, exit code, error flag)."""
    from openhands.tools.terminal.impl import TerminalExecutor
    make, sbx, bridge = term
    monkeypatch.setenv("PATH", f"{TMUX_DIR}:{os.environ['PATH']}")
    import openhands.tools.terminal.impl as impl
    if not impl._is_tmux_available():
        pytest.skip("no local tmux")
    local = TerminalExecutor("/tmp", no_change_timeout_seconds=3)
    remote = make(no_change=3)
    seq = [dict(command="echo alpha && echo beta"), dict(command="false"), dict(command="cd /tmp && pwd"),
           dict(command="python3 -c 'print(1+1)'"), dict(command="sleep 20", timeout=1), dict(command="C-c", is_input=True),
           dict(command="echo after-interrupt"), dict(command="printf 'x%.0s' $(seq 1 50)"),
           dict(command="cat <<'EOF'\nheredoc line\nEOF"), dict(command="ls /nonexistent-dir")]
    try:
        for kw in seq:
            lo, ro = run(local, **kw), run(remote, **kw)
            assert (lo.text, lo.exit_code, lo.is_error) == (ro.text, ro.exit_code, ro.is_error), kw
    finally:
        local.close()


def test_send_and_read_batched(term):
    """send_keys = keys + Enter + capture in one exec; the read right after uses that capture."""
    make, sbx, bridge = term
    ex = make()
    run(ex, "echo warm")
    n0 = len(bridge.fake.calls)
    o = run(ex, "echo batched-$((1+1))")
    calls = bridge.fake.calls[n0:]
    assert "batched-2" in o.text and o.exit_code == 0
    sends = [c for c in calls if "send-keys" in c and "batched" in c]
    assert len(sends) == 1 and "capture-pane" in sends[0]      # one exec: send-keys -l ; Enter ; capture-pane
    clears = [c for c in calls if "clear" in c and "send-keys" in c]
    assert all("Enter" in c for c in clears)                   # `clear` + Enter in one exec
    def verb(c):
        if "lab_sandbox" in c:
            return "screen"
        toks = [x for x in c.split()[1:] if not x.startswith("-S")]
        toks = toks[1:] if toks and toks[0].startswith("/") else toks
        return " ".join(toks[:3])[:60]
    verbs = [verb(c) for c in calls]
    assert len(calls) <= 6, verbs                              # was 8: read, send, Enter, read(s), is_running,
                                                               # clear, Enter, clear-history
    o = run(ex, "echo 'ends with a semicolon;'")
    assert "ends with a semicolon;" in o.text
    o = run(ex, "-n x", is_input=False)                       # a leading dash is text, not a send-keys flag
    assert o is not None
