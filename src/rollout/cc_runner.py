#!/usr/bin/env python3
"""In-sandbox runner of Claude Code for MLE-bench Lite (src.rollout.claude_code_agent:LiteClaudeCode).

    python3 /installed-agent/cc_runner.py /installed-agent/instruction.md
    (in the sandbox: /opt/msl-cc/bin/msl-cc-supervisor /installed-agent/msl-cc-supervisor ..., see below)

Runs `claude -p` (print mode, stream-json, permissions bypassed: an unattended sandbox) on the task instruction, with
the model behind the MSL forwarder's Anthropic endpoint (src/relay/anthropic_shim.py): ANTHROPIC_BASE_URL is the
trial's session URL (LLM_BASE_URL without /v1), so every call lands on the SGLang pool under this trial's session.

Budget (as LITE_AUTO_CONTINUE in src/rollout/openhands_agent.py): LITE_AGENT_SECONDS of wall clock from the runner's
start and MAX_ITERATIONS steps, a step = one model call of the main conversation (one assistant message; a model call
makes zero or more tool calls), counted from the stream-json output across continuations and passed to Claude Code as
--max-turns <steps left>. When Claude Code ends early (end_turn, a turn cap, an error) while time and steps remain, it
is resumed (--resume <session>) with a short note of the time and steps left (LITE_AUTO_CONTINUE=1, at most
LITE_MAX_CONTINUES times, 0 = no cap: the time and step budgets end the run; not with less than LITE_MIN_REMAINING_S
left). At the deadline the claude process group is terminated; /workspace/predictions.csv is graded as it is.

Idle pacing (CC_IDLE_WAIT_S, default 300; 0 = off): a segment that ends with at most CC_IDLE_STEPS (2) model calls and
no tool call is "idle" (the model waits for its background job, or considers itself done). Continuing it at once
made Qwen3.6 base answer every continue in ~1.5 s with one "Confirmed, final" step: 37k of 41k segments in
litecc2-q36-base, and 21 of 60 runs spent their 3,000 steps by ~7 h of 12. After an idle segment the runner waits
CC_IDLE_WAIT_S x 2^(consecutive idle segments - 1), at most CC_IDLE_WAIT_MAX_S (1800), and wakes early when one of the
agent's own processes (e.g. a nohup training job) ends; the continue message says how long it waited and why.

Surviving the agent's own kills (litecc-q36-base: 16 of 60 runs lost, every one to a command of the agent such as
`for pid in /proc/[0-9]*; ... grep python && kill -9 $pid`, `pkill -9 python`, `kill $(pidof python3)`, `kill -9 -1`):
  * the runner is started under a name without "python", "run" or "train" (claude_code_agent.py: a symlink
    /opt/msl-cc/bin/msl-cc-supervisor to python3 runs /installed-agent/msl-cc-supervisor), so pattern kills miss it;
  * SIGTERM / SIGHUP / SIGINT are logged and ignored (a handler, not SIG_IGN: claude and the agent's commands get
    the default dispositions back on exec);
  * state ({LOGS}/cc_runner_state.json: start time, session, segment and continue counts, claude's pid) is saved at
    every segment boundary, so a runner that was SIGKILLed anyway is started again by the agent class
    (claude_code_agent.py) and resumes: same wall-clock start, steps recounted from claude-code.jsonl, the orphaned
    claude of the dead runner killed, the session resumed with a note that the agent's last command killed it.
Memory watchdog (hpc-sandbox: on a breach it kills the heaviest branch of the sandbox's processes; one at
oom_score_adj 1000 above its parent is a preferred victim, for the kernel's OOM killer too): every process started in
the sandbox since the runner's first start, other than the runner, its ancestors and its children (claude), is raised to
oom_score_adj 1000 (a
sweep every CC_OOM_MARK_S, default 2 s; 0 = off), so a breach kills the agent's command that holds the memory, not
claude or the runner.

Logs (/logs/agent, copied to the trial's agent/ dir): claude-code.jsonl (the full stream-json transcript of every
segment, each line tagged with "_seg"), cc_runner.jsonl (segments, steps, continues, stop reason), claude-stderr.txt,
cc-debug-<seg>.txt (Claude Code --debug-file, CC_DEBUG=1), egress.jsonl (CC_EGRESS_GUARD=1), steps.json (final
counts), sessions/ (CLAUDE_CONFIG_DIR: Claude Code's own session transcript).

Egress guard (CC_EGRESS_GUARD=1): a local HTTP CONNECT proxy for the claude process tree (HTTPS_PROXY): every host it
is asked for is logged, Anthropic/Claude hosts are refused, others are tunnelled (the agent's pip installs keep working).
Stdlib only (runs on the task image's Python).
"""
from __future__ import annotations

import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

LOGS = os.environ.get("CC_LOGS_DIR", "/logs/agent")
CLAUDE = os.environ.get("CC_CLAUDE_BIN", "/opt/msl-cc/npm/bin/claude")
# WebSearch is an Anthropic server tool (our backend cannot run it); the scheduling / worktree / remote tools have
# nothing to act on in a one-shot unattended `claude -p` run (a scheduled wake-up never fires after the process exits).
DISALLOWED_TOOLS = "WebSearch,CronCreate,CronDelete,CronList,ScheduleWakeup,RemoteTrigger,EnterWorktree,ExitWorktree"
BLOCKED_SUFFIXES = ("anthropic.com", "claude.ai", "claude.com", "statsig.com", "statsigapi.net", "sentry.io",
                    "featuregates.org", "growthbook.io", "datadoghq.com")


def _fmt(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600} h {sec % 3600 // 60:02d} min"


def claude_env(base: dict) -> dict:
    """The claude process environment: model through the forwarder, nothing to Anthropic."""
    url = (base.get("LLM_BASE_URL") or "").rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    model = base.get("CC_MODEL") or (base.get("LLM_MODEL") or "").split("/", 1)[-1]
    if not url or not model:
        raise SystemExit("cc_runner: LLM_BASE_URL and LLM_MODEL (or CC_MODEL) are required")
    env = dict(base)
    for k in ("ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX"):
        env.pop(k, None)
    cmd_cap_ms = int(float(base.get("TERMINAL_MAX_TIMEOUT") or 1800) * 1000)
    env.update({
        "ANTHROPIC_BASE_URL": url,
        # the forwarder's session secret (it accepts x-api-key); not an Anthropic key
        "ANTHROPIC_API_KEY": base.get("LLM_API_KEY") or "dummy",
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_SMALL_FAST_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
        "CLAUDE_CODE_SUBAGENT_MODEL": model,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_ERROR_REPORTING": "1",
        "DISABLE_BUG_COMMAND": "1",
        "DISABLE_COST_WARNINGS": "1",
        "DISABLE_NON_ESSENTIAL_MODEL_CALLS": "1",
        "CLAUDE_CODE_ENABLE_TELEMETRY": "0",
        "CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY": "1",
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
        "CLAUDE_CODE_IDE_SKIP_AUTO_INSTALL": "1",
        "IS_SANDBOX": "1",  # bypassPermissions as root
        "CLAUDE_CONFIG_DIR": f"{LOGS}/sessions",
        # one model call may take minutes under load (the forwarder answers when the completion is done)
        "API_TIMEOUT_MS": str(int(float(base.get("CC_API_TIMEOUT_S") or 1800) * 1000)),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(base.get("MAX_GEN_TOKENS") or 16384),
        # a single command blocks at most TERMINAL_MAX_TIMEOUT (the instruction says so); default 10 min
        "BASH_MAX_TIMEOUT_MS": str(cmd_cap_ms),
        "BASH_DEFAULT_TIMEOUT_MS": str(min(cmd_cap_ms, int(base.get("CC_BASH_DEFAULT_TIMEOUT_MS") or 600000))),
        "MCP_TIMEOUT": "1000",
        "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
        # Claude Code does not know the model and would assume a 1M-token window (no auto-compact before the pool's
        # 262,144-token context fails): compact within the context minus one maximal response.
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(int(base.get("CC_CONTEXT_TOKENS") or 262144)
                                               - int(base.get("MAX_GEN_TOKENS") or 16384)),
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(int(base.get("CC_CONTEXT_TOKENS") or 262144)),
        "PATH": f"{os.path.dirname(CLAUDE)}:{base.get('PATH') or '/usr/local/bin:/usr/bin:/bin'}",
    })
    return env


def claude_cmd(session: str, resume: bool, max_turns: int, seg: int, base: dict) -> list[str]:
    cmd = [CLAUDE, "-p", "--verbose", "--output-format", "stream-json",
           "--permission-mode", "bypassPermissions", "--dangerously-skip-permissions",
           "--max-turns", str(max(1, max_turns)),
           "--disallowedTools", base.get("CC_DISALLOWED_TOOLS") or DISALLOWED_TOOLS,
           "--settings", json.dumps({"skipWebFetchPreflight": True, "includeCoAuthoredBy": False,
                                     "cleanupPeriodDays": 3650})]
    cmd += ["--resume", session] if resume else ["--session-id", session]
    if base.get("CC_DEBUG", "1") == "1":
        cmd += ["--debug-file", f"{LOGS}/cc-debug-{seg}.txt"]
    if base.get("CC_EXTRA_ARGS"):
        cmd += base["CC_EXTRA_ARGS"].split()
    return cmd


class StepCounter:
    """Counts model calls (steps) and tool calls in Claude Code's stream-json output.

    stream-json emits one "assistant" event per content block of a model response (thinking, text, tool_use each on
    its own line), all with the same message.id; a step is a distinct message.id of the main conversation
    (parent_tool_use_id null: Task sub-agents' calls are counted apart)."""

    def __init__(self):
        self.ids: set[str] = set()
        self.sub_ids: set[str] = set()
        self.steps = self.sub_steps = self.tool_calls = self.thinking_blocks = 0
        self.tools: dict[str, int] = {}
        self.result: dict | None = None
        self.session_id: str | None = None

    def feed(self, ev: dict) -> None:
        t = ev.get("type")
        if ev.get("session_id"):
            self.session_id = ev["session_id"]
        if t == "assistant":
            msg = ev.get("message") or {}
            mid = msg.get("id") or ev.get("uuid") or uuid.uuid4().hex
            sub = bool(ev.get("parent_tool_use_id"))
            seen = self.sub_ids if sub else self.ids
            if mid not in seen:
                seen.add(mid)
                if sub:
                    self.sub_steps += 1
                else:
                    self.steps += 1
            for b in msg.get("content") or []:
                if b.get("type") == "tool_use":
                    self.tool_calls += 1
                    self.tools[b.get("name") or "?"] = self.tools.get(b.get("name") or "?", 0) + 1
                elif b.get("type") == "thinking":
                    self.thinking_blocks += 1
        elif t == "result":
            self.result = {k: ev.get(k) for k in ("subtype", "is_error", "num_turns", "duration_ms", "stop_reason")}


def continue_message(left_s: float, used_s: float, steps_left: int, steps: int, pred_rows: int | None) -> str:
    have = (f"It currently exists ({pred_rows} data rows) and is your answer so far." if pred_rows is not None
            else "It does NOT exist yet, so right now you would score nothing: write it.")
    return (f"The run is not over. You still have {_fmt(left_s)} of wall-clock time and {steps_left} agent steps "
            f"(used so far: {_fmt(used_s)} and {steps} steps). Your final submission is whatever "
            f"/workspace/predictions.csv holds when the time or steps run out. {have} Keep improving your "
            f"solution: check your own validation score, try stronger models, features, tuning or ensembling, "
            f"and keep /workspace/predictions.csv holding your best model's predictions for every test id in the "
            f"sample submission format. Do not stop early; the run ends automatically.")


def stop_reason(steps_left: int, left_s: float, min_rem: float, cont: int, max_cont: int, errs: int,
                max_errs: int, auto: bool) -> str | None:
    """Why the run ends after a segment, or None to continue it."""
    if steps_left <= 0:
        return "steps"
    if left_s < min_rem:
        return "time"
    if not auto:
        return "no_auto_continue"
    if errs >= max_errs:
        return "errors"
    if max_cont > 0 and cont >= max_cont:
        return "continues"
    return None


RESTART_NOTE = ("Note: the Claude Code process of this run was killed by a command you ran (e.g. a kill of every "
                "python process or of every PID) and has been restarted. To stop your own jobs, kill only their PIDs "
                "(save them with `echo $! > job.pid`, then `kill $(cat job.pid)`); never kill processes by a pattern "
                "or every PID in /proc.")


# --- process helpers (procfs; stdlib only) ------------------------------------------------------------------------
def proc_stat(pid: int) -> tuple[int, int] | None:
    """(parent PID, start time in clock ticks since boot) of a process (/proc/<pid>/stat fields 4 and 22)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return int(fields[1]), int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def proc_start(pid: int) -> int | None:
    """A process's start time in clock ticks since boot, None if it is gone."""
    st = proc_stat(pid)
    return st[1] if st else None


def agent_processes(since: int, exclude: set[int], spare_children_of: int | None = None) -> set[tuple[int, int]]:
    """(PID, start) of every live, non-zombie process of this user started at or after `since` that is not in
    `exclude`, not PID 1 and not a child of `spare_children_of`: the agent's own commands and jobs."""
    out, uid = set(), os.getuid()
    try:
        pids = [int(p) for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return out
    for pid in pids:
        if pid in exclude or pid == 1:
            continue
        try:
            with open(f"/proc/{pid}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            state, ppid, start = fields[0], int(fields[1]), int(fields[19])
        except (OSError, IndexError, ValueError):
            continue
        if state in ("Z", "X") or start < since or (spare_children_of is not None and ppid == spare_children_of):
            continue
        try:
            if os.stat(f"/proc/{pid}").st_uid != uid:  # another user's process (outside a sandbox's PID namespace)
                continue
        except OSError:
            continue
        out.add((pid, start))
    return out


def idle_wait(max_s: float, list_jobs, poll_s: float = 5.0) -> tuple[float, str]:
    """Wait up to `max_s`, waking early when a job listed by `list_jobs()` at the start has ended.
    Returns (seconds waited, "job_ended" | "timeout")."""
    t = time.time()
    before = list_jobs()
    while True:
        left = max_s - (time.time() - t)
        if left <= 0:
            return time.time() - t, "timeout"
        time.sleep(min(poll_s, left))
        if before and before - list_jobs():
            return time.time() - t, "job_ended"


def mark_oom_preferred(since: int, exclude: set[int], adj: int = 1000, spare_children_of: int | None = None) -> int:
    """Raise oom_score_adj to `adj` for every process started at or after `since` (clock ticks) that is not in
    `exclude` and not a child of `spare_children_of` (the runner: its children are claude, race-free); returns how
    many were raised. Raising needs no privilege; errors (gone, another user) are skipped."""
    n = 0
    try:
        pids = [int(p) for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return 0
    for pid in pids:
        if pid in exclude or pid == 1:
            continue
        st = proc_stat(pid)
        if st is None or st[1] < since or (spare_children_of is not None and st[0] == spare_children_of):
            continue
        try:
            with open(f"/proc/{pid}/oom_score_adj") as f:
                if int(f.read().strip() or 0) >= adj:
                    continue
            with open(f"/proc/{pid}/oom_score_adj", "w") as f:
                f.write(str(adj))
            n += 1
        except (OSError, ValueError):
            pass
    return n


def kill_stale_claude(pid: int | None, start: int | None) -> bool:
    """SIGKILL the process group of a previous runner's claude if it still runs (same PID and start time)."""
    if not pid or start is None or proc_start(pid) != start:
        return False
    for target in (lambda: os.killpg(pid, signal.SIGKILL), lambda: os.kill(pid, signal.SIGKILL)):
        try:
            target()
            return True
        except (ProcessLookupError, PermissionError):
            continue
    return False


def load_state(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save_state(path: str, state: dict) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, path)


def recount(transcript: str, counter: "StepCounter") -> None:
    """Feed every event of an earlier runner's transcript to `counter` (steps of a restarted run)."""
    try:
        f = open(transcript, errors="ignore")
    except OSError:
        return
    with f:
        for line in f:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if isinstance(ev, dict) and "_raw" not in ev:
                counter.feed(ev)
    counter.result = None


def pred_rows(path: str = "/workspace/predictions.csv") -> int | None:
    try:
        with open(path, "rb") as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return None


# --- egress guard -------------------------------------------------------------------------------------------------
def blocked(host: str) -> bool:
    h = host.lower().rstrip(".")
    return any(h == s or h.endswith("." + s) for s in BLOCKED_SUFFIXES)


class EgressGuard(threading.Thread):
    """HTTP CONNECT (and plain-HTTP) proxy on 127.0.0.1 that logs every host and refuses Anthropic's."""

    def __init__(self, log_path: str):
        super().__init__(daemon=True)
        self.log_path = log_path
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(256)
        self.port = self.sock.getsockname()[1]
        self.counts: dict[str, int] = {}
        self.lock = threading.Lock()

    def _log(self, **kw):
        with self.lock:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"ts": round(time.time(), 3), **kw}) + "\n")

    def run(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c: socket.socket):
        try:
            c.settimeout(60)
            head = b""
            while b"\r\n\r\n" not in head and len(head) < 65536:
                chunk = c.recv(4096)
                if not chunk:
                    return
                head += chunk
            line = head.split(b"\r\n", 1)[0].decode("latin-1")
            method, target = line.split(" ")[:2]
            if method == "CONNECT":
                host, _, port = target.rpartition(":")
                port = int(port or 443)
            else:  # absolute-form plain HTTP
                rest = target.split("://", 1)[-1]
                hp = rest.split("/", 1)[0]
                host, _, p = hp.partition(":")
                port = int(p or 80)
            with self.lock:
                self.counts[host] = self.counts.get(host, 0) + 1
            if blocked(host):
                self._log(event="blocked", host=host, port=port, method=method)
                c.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                return
            self._log(event="connect", host=host, port=port, method=method)
            u = socket.create_connection((host, port), timeout=30)
            if method == "CONNECT":
                c.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            else:
                u.sendall(head)
            c.settimeout(None)
            u.settimeout(None)
            socks = [c, u]
            while True:
                r, _, _ = select.select(socks, [], [], 3600)
                if not r:
                    return
                for s in r:
                    data = s.recv(65536)
                    if not data:
                        return
                    (u if s is c else c).sendall(data)
        except Exception:  # noqa: BLE001 - one connection
            pass
        finally:
            c.close()


# --- main ---------------------------------------------------------------------------------------------------------
def ancestors(pid: int) -> set[int]:
    """`pid` and its ancestors (/proc/<pid>/stat field 4), up to PID 1 of the namespace."""
    out = set()
    while pid and pid not in out:
        out.add(pid)
        try:
            with open(f"/proc/{pid}/stat") as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
    return out


def main() -> int:
    instruction = open(sys.argv[1]).read()
    env0 = dict(os.environ)
    budget = float(env0.get("LITE_AGENT_SECONDS") or 43200)
    cap = int(env0.get("MAX_ITERATIONS") or 3000)
    auto = env0.get("LITE_AUTO_CONTINUE", "1") == "1"
    max_cont = int(env0.get("LITE_MAX_CONTINUES") or 0)  # 0 = no cap: the time and step budgets end the run
    min_rem = float(env0.get("LITE_MIN_REMAINING_S") or 600)
    max_errs = int(env0.get("CC_MAX_ERRORS") or 5)
    grace = float(env0.get("CC_KILL_GRACE_S") or 20)
    mark_every = float(env0.get("CC_OOM_MARK_S") or 2)
    idle_steps = int(env0.get("CC_IDLE_STEPS") or 2)
    idle_base = float(env0.get("CC_IDLE_WAIT_S") if env0.get("CC_IDLE_WAIT_S") is not None else 300)
    idle_max = float(env0.get("CC_IDLE_WAIT_MAX_S") or 1800)
    os.makedirs(f"{LOGS}/sessions", exist_ok=True)
    state_path = f"{LOGS}/cc_runner_state.json"
    env = claude_env(env0)
    guard = None
    if env0.get("CC_EGRESS_GUARD", "0") == "1":
        guard = EgressGuard(f"{LOGS}/egress.jsonl")
        guard.start()
        px = f"http://127.0.0.1:{guard.port}"
        no_proxy = "localhost,127.0.0.1,::1,llm"
        env.update(HTTPS_PROXY=px, HTTP_PROXY=px, https_proxy=px, http_proxy=px, NO_PROXY=no_proxy, no_proxy=no_proxy)

    def log(**kw):
        line = json.dumps({"ts": round(time.time(), 3), **kw})
        print(f"[cc-runner] {line}", flush=True)
        with open(f"{LOGS}/cc_runner.jsonl", "a") as f:
            f.write(line + "\n")

    def ignore(signum, _frame):  # the agent's `kill <every pid>`: not the runner's end (a handler, not SIG_IGN)
        log(event="signal_ignored", signal=signal.Signals(signum).name)

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, ignore)

    counter = StepCounter()
    prev = load_state(state_path)
    if prev and prev.get("done"):  # the run already ended (a stray second start)
        log(event="already_done", session=prev.get("session"))
        return 0
    if prev and prev.get("t0"):  # a restart after the runner was killed: resume the same run
        t0, session = float(prev["t0"]), prev["session"]
        seg, cont, restarts = int(prev.get("seg", 0)), int(prev.get("cont", 0)), int(prev.get("restarts", 0)) + 1
        mark_since = prev.get("mark_since")
        stale = kill_stale_claude(prev.get("claude_pid"), prev.get("claude_start"))
        recount(f"{LOGS}/claude-code.jsonl", counter)
        resume = counter.steps > 0
        if not resume:  # no model call yet: start over with the instruction in a new session
            session = str(uuid.uuid4())
        log(event="restart", n=restarts, session=session, resume=resume, steps=counter.steps, seg=seg, continues=cont,
            elapsed_s=round(time.time() - t0), killed_stale_claude=stale)
    else:
        t0, session, seg, cont, restarts, resume = time.time(), str(uuid.uuid4()), 0, 0, 0, False
        mark_since = proc_start(os.getpid())
    log(event="start", session=session, budget_s=budget, max_steps=cap, auto_continue=auto, max_continues=max_cont,
        base_url_set=bool(env.get("ANTHROPIC_BASE_URL")), model=env["ANTHROPIC_MODEL"],
        egress_guard=guard is not None, restarts=restarts)
    st = {"t0": t0, "session": session, "seg": seg, "cont": cont, "restarts": restarts, "mark_since": mark_since,
          "claude_pid": None, "claude_start": None}
    save_state(state_path, st)
    try:
        v = subprocess.run([CLAUDE, "--version"], env=env, capture_output=True, text=True, timeout=60)
        log(event="version", version=(v.stdout or v.stderr).strip()[:200])
    except Exception as e:  # noqa: BLE001
        log(event="version", error=str(e)[:200])

    current = {"claude": None, "marked": 0}
    if mark_every > 0 and mark_since is not None:
        def marker():
            me = os.getpid()
            while True:
                try:
                    current["marked"] += mark_oom_preferred(mark_since, ancestors(me) | {current["claude"] or -1},
                                                            spare_children_of=me)
                except Exception:  # noqa: BLE001 - best effort
                    pass
                time.sleep(mark_every)

        threading.Thread(target=marker, daemon=True).start()

    errs, idle_streak, idle_note = 0, 0, ""
    jobs_since = mark_since if mark_since is not None else proc_start(os.getpid())

    def list_jobs():
        return agent_processes(jobs_since, ancestors(os.getpid()), spare_children_of=os.getpid())

    if resume:
        left = budget - (time.time() - t0)
        prompt = RESTART_NOTE + "\n\n" + continue_message(left, time.time() - t0, cap - counter.steps, counter.steps,
                                                           pred_rows())
    else:
        prompt = instruction
    why = stop_reason(cap - counter.steps, budget - (time.time() - t0), min_rem, 0, 0, 0, max_errs, True) \
        if restarts else None
    if why:
        log(event="stop", reason=why, steps=counter.steps, tool_calls=counter.tool_calls, continues=cont,
            elapsed_s=round(time.time() - t0), result=None)
    transcript = open(f"{LOGS}/claude-code.jsonl", "a")
    stderr_f = open(f"{LOGS}/claude-stderr.txt", "a")
    while not why:
        left = budget - (time.time() - t0)
        steps_before, tools_before = counter.steps, counter.tool_calls
        counter.result = None
        cmd = claude_cmd(session, resume=resume, max_turns=cap - counter.steps, seg=seg, base=env0)
        log(event="segment_start", seg=seg, resume=resume, max_turns=cap - counter.steps, left_s=round(left),
            steps=counter.steps)
        stderr_f.write(f"--- segment {seg} ({time.strftime('%F %T')}) ---\n")
        stderr_f.flush()
        p = subprocess.Popen(cmd, env=env, cwd="/workspace" if os.path.isdir("/workspace") else None,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr_f,
                             start_new_session=True, text=True, bufsize=1)
        current["claude"] = p.pid
        st.update(seg=seg, cont=cont, claude_pid=p.pid, claude_start=proc_start(p.pid))
        save_state(state_path, st)
        try:
            p.stdin.write(prompt)
            p.stdin.close()
        except OSError:  # claude died at once
            pass
        killed = {"why": None}

        def kill(why: str):
            if p.poll() is None and not killed["why"]:
                killed["why"] = why
                log(event="kill", seg=seg, why=why, steps=counter.steps)
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    return
                for _ in range(int(grace * 10)):
                    if p.poll() is not None:
                        break
                    time.sleep(0.1)
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        timer = threading.Timer(max(1.0, left), kill, args=("time",))
        timer.daemon = True
        timer.start()
        for line in p.stdout:
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                transcript.write(json.dumps({"_seg": seg, "_raw": line}) + "\n")
                continue
            ev["_seg"] = seg
            transcript.write(json.dumps(ev, ensure_ascii=False) + "\n")
            transcript.flush()
            counter.feed(ev)
            if counter.steps > cap:  # --max-turns not honoured: stop at the cap
                threading.Thread(target=kill, args=("steps",), daemon=True).start()
        rc = p.wait()
        timer.cancel()
        new_steps = counter.steps - steps_before
        used = time.time() - t0
        log(event="segment_end", seg=seg, rc=rc, killed=killed["why"], result=counter.result, new_steps=new_steps,
            new_tool_calls=counter.tool_calls - tools_before, steps=counter.steps, tool_calls=counter.tool_calls,
            elapsed_s=round(used), oom_marked=current["marked"])
        errs = errs + 1 if new_steps == 0 else 0
        resume = resume or counter.steps > 0
        if not resume:  # nothing recorded in the session yet: the next try starts a new one
            session = str(uuid.uuid4())
        seg += 1
        left = budget - used
        why = stop_reason(cap - counter.steps, left, min_rem, cont, max_cont, errs, max_errs, auto)
        if killed["why"] == "time":
            why = "time"
        if why:
            log(event="stop", reason=why, steps=counter.steps, tool_calls=counter.tool_calls, continues=cont,
                elapsed_s=round(used), result=counter.result)
            break
        if errs:  # Claude Code made no model call (e.g. the pool was briefly unreachable): back off, then retry
            time.sleep(min(300, 30 * errs))
            left = budget - (time.time() - t0)
            if left < min_rem:
                why = "time"
                log(event="stop", reason="time", steps=counter.steps, continues=cont, elapsed_s=round(time.time() - t0))
                break
        idle = (new_steps <= idle_steps and counter.tool_calls == tools_before and not killed["why"] and rc == 0
                and not errs)
        idle_streak = idle_streak + 1 if idle else 0
        idle_note = ""
        if idle and idle_base > 0:
            wmax = min(idle_max, idle_base * 2 ** (idle_streak - 1), budget - (time.time() - t0) - min_rem)
            if wmax > 0:
                n_jobs = len(list_jobs())
                waited, how = idle_wait(wmax, list_jobs)
                log(event="idle_wait", seg=seg - 1, streak=idle_streak, max_s=round(wmax), waited_s=round(waited),
                    woke=how, jobs=n_jobs)
                idle_note = (f"(You ended your last turn without running anything; the harness waited "
                             f"{_fmt(waited)}{' until one of your background processes ended' if how == 'job_ended' else ''}"
                             f" before this message.) ")
                left = budget - (time.time() - t0)
                if left < min_rem:
                    why = "time"
                    log(event="stop", reason="time", steps=counter.steps, continues=cont,
                        elapsed_s=round(time.time() - t0))
                    break
        cont += 1
        rows = pred_rows()
        prompt = (idle_note + continue_message(left, time.time() - t0, cap - counter.steps, counter.steps, rows)
                  if resume else instruction)
        log(event="continue", n=cont, after=(counter.result or {}).get("subtype"), steps=counter.steps,
            steps_left=cap - counter.steps, left_s=round(left), predictions_rows=rows)
        st.update(session=session, seg=seg, cont=cont, claude_pid=None, claude_start=None)
        save_state(state_path, st)
    transcript.close()
    stderr_f.close()
    final = {"steps": counter.steps, "sub_agent_steps": counter.sub_steps, "tool_calls": counter.tool_calls,
             "tools": counter.tools, "thinking_blocks": counter.thinking_blocks, "segments": seg, "continues": cont,
             "restarts": restarts, "session_id": counter.session_id or session, "elapsed_s": round(time.time() - t0),
             "egress_hosts": guard.counts if guard else None}
    with open(f"{LOGS}/steps.json", "w") as f:
        json.dump(final, f, indent=1)
    st.update(seg=seg, cont=cont, claude_pid=None, claude_start=None, done=True)
    save_state(state_path, st)
    log(event="done", **{k: v for k, v in final.items() if k != "tools"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
