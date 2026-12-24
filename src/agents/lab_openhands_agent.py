"""The MSL lab as an EXTERNAL Harbor agent (docs/agents/EXTERNAL_LAB_AGENT.md, option A).

    export MSL_LLM_API_KEY=...        # never on the command line
    harbor run -d <tasks> -m litellm_proxy/<model> -e src.sandbox.hpc_sandbox_env:HpcSandboxEnvironment \\
        -a src.agents.lab_openhands_agent:LabAgent --ak base_url=http://127.0.0.1:<forwarder port> --ak preset=deep

The loop runs on the host: the same OpenHands SDK agent, prompts, condenser and tool schemas as the in-sandbox runner
(src/rollout/lab_runner.py, whose pure functions it reuses), with the terminal on a tmux server in the sandbox
(remote_tmux), the file editor as a one-shot helper in the sandbox (remote_file_editor) and every model call's exact
tokens captured into the trial dir (capture, atif). The sandbox is driven only through Harbor's environment
(exec / upload / download); the model's key and URL never enter it.

Modes (--ak mode=): lab (eval; LAB_CONTINUOUS=1: experiments, then the selector, then the final answer in one trial),
experiment (training: one experiment), selector (training: one selector over the record store). Config: --ak keys are
today's LAB_* names in lower case without the prefix (parallel, exp_max_seconds, auto_submit, sel_top_m, ...), plus
condenser_max_events, condenser_keep_first, terminal_max_timeout, llm_timeout, llm_temperature, max_iterations;
preset=wide|deep fills parallel / exp_max_seconds / exp_max_iter / threads (explicit keys win); LAB_* environment
variables of the harbor process are the fallback (one migration period). tokens=on|off: ids / logprobs in the
trajectories (default on for experiment / selector, off for lab). record_store=<dir>: the lab record across visits
(training). session=<name>: the forwarder session (default: the trial's name); mode lab uses <session>.<tag> per
conversation (sticky engine per experiment, one spool file per experiment).
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shlex
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Before OpenHands is imported: its persistence root (profiles, caches, user-level agents / plugins) must not be the
# host user's ~/.openhands (it would change the prompt or the tools). An empty per-user dir.
os.environ.setdefault("OH_PERSISTENCE_DIR", f"/tmp/msl-oh-persist-{os.getuid()}")

from harbor.agents.base import BaseAgent  # noqa: E402
from harbor.agents.capabilities import AgentCapabilities  # noqa: E402
from harbor.environments.base import BaseEnvironment  # noqa: E402
from harbor.models.agent.context import AgentContext as HarborContext  # noqa: E402

from openhands.sdk import Agent, AgentContext, Conversation, Tool  # noqa: E402
from openhands.sdk.llm import TextContent  # noqa: E402
from openhands.sdk.tool import register_tool  # noqa: E402
from openhands.tools.file_editor import FileEditorTool  # noqa: E402
from openhands.tools.task_tracker import TaskTrackerTool  # noqa: E402
from openhands.tools.terminal import TerminalTool  # noqa: E402
from openhands.tools.terminal.definition import TerminalObservation  # noqa: E402
from openhands.tools.file_editor.definition import FileEditorObservation  # noqa: E402

from src.rollout import lab_runner as lr  # noqa: E402

from . import atif  # noqa: E402
from .bridge import Bridge, BridgeClosed  # noqa: E402
from .capture import CallSink, CapturingLLM  # noqa: E402
from .capture import CAPTURE_REQUEST  # noqa: E402
from .record_store import RecordStore  # noqa: E402
from .remote_file_editor import RemoteFileEditorExecutor  # noqa: E402
from .remote_tmux import RemoteTerminalExecutor, SandboxTmux, terminal_tool  # noqa: E402

SDK_VERSION = "1.62.0"
REPO = Path(__file__).resolve().parents[2]
ROLLOUT = REPO / "src" / "rollout"
SANDBOX_DIR = Path(__file__).resolve().parent / "sandbox"
LAB = "/var/lib/msl-lab"
HELPER = "/installed-agent/lab_sandbox.py"
# The helper imports lab_runner.py, which needs Python >= 3.10: the OpenHands venv's 3.12 (the setup installs it for the
# file editor anyway), not the image's python3 (3.9 in some task images). MSL_LAB_PURE=1: no OpenHands import.
HELPER_PY = "/opt/openhands-sdk-venv/bin/python"
LOGS = "/logs/agent"
PRESETS = {"wide": {"LAB_PARALLEL": "4", "LAB_EXP_MAX_SECONDS": "3600", "LAB_EXP_MAX_ITER": "200"},
           "deep": {"LAB_PARALLEL": "2", "LAB_EXP_MAX_SECONDS": "9000", "LAB_EXP_MAX_ITER": "500"}}
PLAIN_KEYS = ("CONDENSER_MAX_EVENTS", "CONDENSER_KEEP_FIRST", "TERMINAL_MAX_TIMEOUT", "LLM_TIMEOUT", "LLM_TEMPERATURE",
              "MAX_ITERATIONS")
ZERO_IS_DEFAULT = ("LLM_TIMEOUT", "CONDENSER_MAX_EVENTS", "TERMINAL_MAX_TIMEOUT", "MAX_ITERATIONS", "LLM_TEMPERATURE")
CHECKPOINT_EVERY = int(os.environ.get("MSL_TRAJ_CHECKPOINT_CALLS") or 20)
_FORK_RE = re.compile(r"(?:^|[\s;&|(`])experiments\s+fork\s+([A-Za-z0-9_-]+)")


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "on", "true", "yes")


def resolve_config(kwargs: dict, environ: dict | None = None) -> dict:
    """The trial's LAB_* / plain configuration as env-style strings: --ak kwargs > LAB_* environment > preset.
    Pure (tests)."""
    environ = dict(os.environ if environ is None else environ)
    cfg: dict[str, str] = {k: v for k, v in environ.items() if k.startswith("LAB_") or k in PLAIN_KEYS}
    # The launchers export "0" for "the agent's default" (dispatch passes LLM_TIMEOUT / CONDENSER_MAX_EVENTS /
    # TERMINAL_MAX_TIMEOUT to the installed agent only when non-zero): never read them as 0 (an LLM timeout of 0 s made
    # every model call of the first GPU smoke fail at once with "Connection error").
    for k in ZERO_IS_DEFAULT:
        if str(cfg.get(k, "")).strip() in ("0", "0.0", ""):
            cfg.pop(k, None)
    explicit: dict[str, str] = {}
    for k, v in kwargs.items():
        if v is None:
            continue
        K = k.upper()
        explicit[K if (K in PLAIN_KEYS or K.startswith("LAB_")) else f"LAB_{K}"] = str(v)
    preset = str(kwargs.get("preset") or environ.get("LAB_PRESET") or "").lower()
    if preset:
        if preset not in PRESETS:
            raise ValueError(f"preset must be one of {sorted(PRESETS)}, got {preset!r}")
        for k, v in PRESETS[preset].items():
            if k not in explicit and k not in environ:
                cfg[k] = v
        if "LAB_THREADS" not in explicit and "LAB_THREADS" not in environ:
            cfg["LAB_THREADS"] = str(20 // int(cfg.get("LAB_PARALLEL") or PRESETS[preset]["LAB_PARALLEL"]))
    cfg.update({k: v for k, v in explicit.items() if not (k in ZERO_IS_DEFAULT and v.strip() in ("0", "0.0"))})
    mode = str(kwargs.get("mode") or "").lower() or (
        "selector" if cfg.get("LAB_MODE") == "selector" else "lab" if cfg.get("LAB_CONTINUOUS") == "1" else "experiment")
    if mode not in ("lab", "experiment", "selector"):
        raise ValueError(f"mode must be lab, experiment or selector, got {mode!r}")
    cfg["LAB_MODE_EXT"] = mode
    if mode == "lab":
        cfg["LAB_CONTINUOUS"] = "1"
        cfg.pop("LAB_MODE", None)
    elif mode == "selector":
        cfg["LAB_MODE"] = "selector"
        cfg.pop("LAB_CONTINUOUS", None)
    else:
        cfg.pop("LAB_CONTINUOUS", None)
        cfg.pop("LAB_MODE", None)
    for k in ("LAB_PRESET", "LAB_TOKENS", "LAB_RECORD_STORE", "LAB_SESSION", "LAB_BASE_URL", "LAB_API_KEY_ENV",
              "LAB_MODE_EXT_"):
        cfg.pop(k, None)
    tok = kwargs.get("tokens")
    cfg["LAB_TOKENS_EXT"] = "1" if (_truthy(tok) if tok is not None else mode != "lab") else "0"
    return cfg


# --- tools bound to one experiment's sandbox context --------------------------------------------------------------
_CTX: dict[str, "ExpContext"] = {}
_CTX_LOCK = threading.Lock()
_REMOTE_DIRS: set[str] = set()


def _patch_conversation_paths() -> None:
    """LocalConversation mkdirs its workspace on the host; the workspace is a SANDBOX path (/workspace/exp_...), which
    also appears in the file editor's tool description. Its module's Path becomes a Path whose exists() / mkdir()
    treat the registered sandbox dirs as present. Nothing else changes."""
    import openhands.sdk.conversation.impl.local_conversation as lc
    if getattr(lc, "_msl_remote_paths", False):
        return
    base = type(Path("/"))

    class _P(base):
        def exists(self, *a, **k):
            return True if str(self) in _REMOTE_DIRS else super().exists(*a, **k)

        def mkdir(self, *a, **k):
            if str(self) in _REMOTE_DIRS:
                return None
            return super().mkdir(*a, **k)

    lc.Path = _P
    lc._msl_remote_paths = True


class ExpContext:
    """One conversation's sandbox side: its tmux server, user, folders, deadline key, stop flag and bridge."""

    def __init__(self, run: "LabRun", tag: str, d: str, kind: str, user, jail: dict | None):
        self.run, self.tag, self.d, self.kind, self.user, self.jail = run, tag, d, kind, user, jail
        self.key = uuid.uuid4().hex
        self.bridge = run.bridge
        self.sbx = SandboxTmux(run.bridge, f"{LAB}/tmux/{Path(d).name}.sock", run.sandbox_env, nice=run.nice,
                               python=HELPER_PY)
        self.stopping = False
        self.stop_cb = None
        self.executors: list = []
        self.uploaded_keep: set[str] = set()
        with _CTX_LOCK:
            _CTX[self.key] = self
        _REMOTE_DIRS.add(d)

    def exists(self, name: str) -> bool:
        try:
            r = self.bridge.exec(f"test -e {shlex.quote(self.d + '/' + name)}", kind="lab", timeout=60)
            return r.return_code == 0
        except Exception:
            return False

    def after_action(self) -> None:
        """Submit / nominate detection: one `test -e` after each terminal / file action (no poller)."""
        if self.stopping or self.stop_cb is None:
            return
        mark = ".nominated" if self.kind == "selector" else ".submitted"
        if self.exists(mark):
            self.stop_cb("nominate" if self.kind == "selector" else "submit")

    def before_command(self, command: str) -> None:
        """`experiments fork ID` of an archived record whose kept files were not uploaded: upload them first."""
        for rid in _FORK_RE.findall(command or ""):
            self.run.ensure_keep(rid)

    def close(self) -> None:
        for ex in self.executors:
            try:
                ex.close()
            except Exception:
                pass
        self.sbx.kill_server()
        with _CTX_LOCK:
            _CTX.pop(self.key, None)
        _REMOTE_DIRS.discard(self.d)


class LabTerminalExecutor(RemoteTerminalExecutor):
    """The remote terminal with lab v2's command caps, time notes and no-timeout interrupt (the in-sandbox runner's
    cap_terminal wrapper, per trial)."""

    def __init__(self, ctx: ExpContext, working_dir: str, env=None):
        self.ctx = ctx
        super().__init__(ctx.sbx, working_dir, env=env)
        ctx.executors.append(self)

    def __call__(self, action, conversation=None):
        ctx = self.ctx
        if ctx.stopping:
            return TerminalObservation.from_text(text="[lab] this experiment is over; nothing was run.",
                                                 command=action.command, is_error=True)
        info = lr.DEADLINES.get(lr._deadline_key(self._env) or "")
        timeout, guard = lr.command_limits(action.timeout, time.time(), info, ctx.run.cap)
        upd = {}
        if timeout is not None and timeout != action.timeout:
            upd["timeout"] = timeout
        if info is not None and info.get("killall") and not getattr(action, "is_input", False):
            info["killall"] = False
            upd["command"] = lr.KILLALL + action.command
        if upd:
            action = action.model_copy(update=upd)
        if not getattr(action, "is_input", False):
            ctx.before_command(action.command)
        timer = None
        if guard is not None and guard > 0:
            timer = threading.Timer(guard + 5, lambda: lr._interrupt(self, info))
            timer.daemon = True
            timer.start()
        try:
            obs = super().__call__(action, conversation)
        except BridgeClosed:
            return TerminalObservation.from_text(text="[lab] this experiment is over.", command=action.command,
                                                 is_error=True)
        finally:
            if timer is not None:
                timer.cancel()
        note = lr.time_note(info, time.time()) if info is not None else None
        if note:
            obs = obs.model_copy(update={"content": list(obs.content) + [TextContent(text="\n" + note)]})
        ctx.after_action()
        return obs


class LabTerminalTool(TerminalTool):
    name = "terminal"

    @classmethod
    def create(cls, conv_state, lab_ctx: str | None = None, env=None, **_):
        with _CTX_LOCK:
            ctx = _CTX[lab_ctx]
        return [terminal_tool(LabTerminalExecutor(ctx, conv_state.workspace.working_dir, env=env))]


class LabFileEditorExecutor(RemoteFileEditorExecutor):
    def __init__(self, ctx: ExpContext, workspace_root: str):
        self.ctx = ctx
        super().__init__(ctx.bridge, workspace_root, f"{LAB}/fe/{Path(ctx.d).name}", user=ctx.user,
                         hang_log=ctx.run.host_dir / "fe_slow.jsonl")
        ctx.executors.append(self)

    def __call__(self, action, conversation=None):
        if self.ctx.stopping:
            return FileEditorObservation.from_text(text="[lab] this experiment is over; nothing was changed.",
                                                   command=action.command, is_error=True)
        try:
            obs = super().__call__(action, conversation)
        except BridgeClosed:
            return FileEditorObservation.from_text(text="[lab] this experiment is over.", command=action.command,
                                                   is_error=True)
        self.ctx.after_action()
        return obs


class LabFileEditorTool(FileEditorTool):
    name = "file_editor"

    @classmethod
    def create(cls, conv_state, lab_ctx: str | None = None, **_):
        with _CTX_LOCK:
            ctx = _CTX[lab_ctx]
        tools = FileEditorTool.create(conv_state)
        return [t.set_executor(LabFileEditorExecutor(ctx, conv_state.workspace.working_dir)) for t in tools]


def task_from_trial_config(trial_dir: Path) -> str | None:
    """The task's name from Harbor's <trial dir>/config.json (task.path's last part), or None."""
    try:
        path = json.loads((Path(trial_dir) / "config.json").read_text())["task"]["path"]
        return Path(str(path).rstrip("/")).name or None
    except Exception:
        return None


def install_tools() -> None:
    _patch_conversation_paths()
    register_tool("terminal", LabTerminalTool)
    register_tool("file_editor", LabFileEditorTool)


# --- crash back-off ------------------------------------------------------------------------------------------------
class CrashGuard:
    """The continuous lab must not spin when experiments cannot run (Stage 2b: the model pool went down and 12,831
    experiments "ended by crash" within seconds of starting, each one counted as one step against the budget). After
    `limit` crashes in a row (LAB_CRASH_LIMIT, default 3) every new experiment first waits, `base` seconds doubled per
    further crash up to `cap` (LAB_CRASH_BACKOFF_S 60, LAB_CRASH_BACKOFF_MAX_S 900); after `give_up` crashes in a row
    (LAB_CRASH_GIVE_UP, default 12) the lab starts no more experiments. Any experiment that does not crash resets it.
    Pure apart from `sleep` (tests)."""

    def __init__(self, limit=3, base=60.0, cap=900.0, give_up=12, sleep=time.sleep, log=print):
        self.limit, self.base, self.cap, self.give_up_n = int(limit), float(base), float(cap), int(give_up)
        self.sleep, self.log = sleep, log
        self.streak = 0
        self.total = 0
        self.lock = threading.Lock()

    @staticmethod
    def crashed(result: dict | None) -> bool:
        return bool(result) and (result.get("ended_by") == "crash" or str(result.get("status", "ok")).startswith("error"))

    def record(self, result: dict | None) -> None:
        with self.lock:
            if self.crashed(result):
                self.streak += 1
                self.total += 1
            else:
                self.streak = 0

    @property
    def give_up(self) -> bool:
        return self.give_up_n > 0 and self.streak >= self.give_up_n

    def wait_s(self) -> float:
        if self.streak < self.limit:
            return 0.0
        return min(self.cap, self.base * 2 ** (self.streak - self.limit))

    def before_start(self, deadline: float | None = None) -> None:
        w = self.wait_s()
        if deadline is not None:
            w = max(0.0, min(w, deadline - time.time()))
        if w > 0:
            self.log(f"[lab] {self.streak} experiment(s) in a row crashed: waiting {w:.0f}s before the next one")
            self.sleep(w)


# --- the lab on the host -------------------------------------------------------------------------------------------
class LabRun:
    """lab_runner.main / run_experiment / run_selector / run_continuous on the host (same budgets, watchdog, nudges,
    auto-submit, publishing and final answer; the filesystem side runs in the sandbox through lab_sandbox.py)."""

    def __init__(self, agent: "LabAgent", bridge: Bridge, instruction: str):
        self.agent, self.bridge, self.cfg = agent, bridge, agent.cfg
        self.instruction = instruction
        self.trial, self.session = agent.trial, agent.session
        self.mode = self.cfg["LAB_MODE_EXT"]
        self.tokens = self.cfg.get("LAB_TOKENS_EXT") == "1"
        self.tito = agent.renderer is not None  # TITO (src/agents/tito.py): one TitoClient per conversation
        self.tito_stats: dict[str, dict] = {}
        self.tito_clients: dict = {}
        self.sandbox_env, self.nice, self.user, self.tz = agent.sandbox_env, agent.nice, agent.user, agent.tz
        self.cap = float(self.cfg["TERMINAL_MAX_TIMEOUT"]) if self.cfg.get("TERMINAL_MAX_TIMEOUT") else None
        self.host_dir = agent.logs_dir / "lab"
        self.traj_dir = agent.logs_dir / "trajectories"
        self.results: dict = {}
        self.convs: list[dict] = []  # root trajectory entries, in start order
        self.active: dict[str, ExpContext] = {}
        self.stopping = False
        self.fatal: str | None = None
        self._lock = threading.Lock()
        self.selection = None
        self.final = None
        self.done = threading.Event()

    # helpers -----------------------------------------------------------------------------------------------------
    def overlay(self):
        lr.env_overlay({k: v for k, v in self.cfg.items()})

    def thread(self, target, *args, name="lab", **kw) -> threading.Thread:
        def wrapped():
            self.overlay()
            try:
                target(*args, **kw)
            finally:
                lr.env_overlay(None)
        th = threading.Thread(target=wrapped, daemon=True, name=name)
        th.start()
        return th

    def helper(self, *args, env: dict | None = None, timeout: float = 600.0):
        """lab_sandbox.py <args> as root with the trial's LAB_* config -> its JSON result."""
        e = {k: v for k, v in self.cfg.items() if k.startswith("LAB_")}
        e.update(env or {}, MSL_LAB_PURE="1")
        r = self.bridge.exec(shlex.join([HELPER_PY, HELPER, *[str(a) for a in args]]), user="root", env=e,
                             timeout=timeout, kind="lab")
        out = r.stdout or ""
        i = out.rfind("@@MSL_LAB@@")
        if i < 0:
            raise RuntimeError(f"lab_sandbox {args[0]} failed (exit {r.return_code}): "
                               f"{((r.stderr or '') + out).strip()[-1500:]}")
        return json.loads(out[i + len("@@MSL_LAB@@"):].strip())

    def stream(self, sink: CallSink, kind: str):
        """Attach an experience-service stream to a training conversation's sink (None in lab mode or without one)."""
        if self.agent.experience is None or self.mode == "lab":
            return None
        from src.experience.stream import ExperienceStream

        st = ExperienceStream(self.agent.experience, self.session,
                              {"task": self.agent.task, "kind": kind, "t": self.agent.t,
                               "record_ids": sorted(self.agent.snapshot_ids), "agent": "msl-lab-openhands",
                               **(self.agent.episode or {})})
        sink.listeners.append(st.on_call)
        return st

    def stream_close(self, st, ended_by: str | None) -> None:
        if st is not None:
            got = st.close(ended_by)
            print(f"[lab] experience stream {self.session}: {got}", flush=True)

    def base_url(self, tag: str) -> str:
        sess = f"{self.session}.{tag}" if self.mode == "lab" else self.session
        return f"{self.agent.base_url.rstrip('/')}/sessions/{sess}/v1", sess

    def ensure_keep(self, rid: str) -> None:
        store = self.agent.store
        if store is None or rid in self.agent.keep_uploaded or rid not in self.agent.snapshot_ids:
            return
        src = store.task_dir(self.agent.task) / rid / "keep"
        self.agent.keep_uploaded.add(rid)
        if not src.is_dir():
            return
        dest = f"{LAB}/archive/{rid}/keep"
        self.bridge.upload_dir(src, dest)
        self.bridge.exec(f"chown -R root:root {shlex.quote(dest)} && chmod -R a+rX,go-w {shlex.quote(dest)}",
                         kind="lab")

    def make_agent(self, ctx: ExpContext, sink: CallSink, exp: str | None = None, sel_dir: str | None = None):
        url, _ = self.base_url(ctx.tag)
        kw = {"model": self.agent.model_name, "api_key": self.agent.api_key, "base_url": url,
              "timeout": float(self.cfg.get("LLM_TIMEOUT") or 60)}
        if self.cfg.get("LLM_TEMPERATURE"):
            kw["temperature"] = float(self.cfg["LLM_TEMPERATURE"])
        tito = None
        if self.tito:
            from .tito import TitoClient
            tito = TitoClient(self.agent.renderer, self.agent.template_kwargs,
                              stitch=self.cfg.get("LAB_TITO_STITCH") or "suffix")
            self.tito_clients[ctx.tag] = tito
        if self.tokens or tito is not None:
            # token capture (and TITO, which stitches on the previous call's ids even with tokens off): ask the
            # forwarder for this call's ids, logprobs and version (per request)
            kw["litellm_extra_body"] = dict(CAPTURE_REQUEST)
        llm = CapturingLLM(**kw).attach(sink, tokens=self.tokens, tito=tito, template_kwargs=self.agent.template_kwargs)
        env = None
        if exp:
            env = {"LAB_EXP": exp, "LAB_STAGE": f"/workspace/{exp}/.records", "TMPDIR": f"/workspace/{exp}/.tmp",
                   "XDG_CACHE_HOME": f"/workspace/{exp}/.cache", "MPLCONFIGDIR": f"/workspace/{exp}/.cache/matplotlib",
                   **lr._thread_env()}
        if sel_dir:
            env = {"LAB_SEL_DIR": str(sel_dir), "TMPDIR": f"{sel_dir}/.tmp", "XDG_CACHE_HOME": f"{sel_dir}/.cache",
                   "MPLCONFIGDIR": f"{sel_dir}/.cache/matplotlib", **lr._thread_env()}
        if env is not None and ctx.jail:
            env.update({"LAB_JAIL_PID1": ctx.jail["LAB_JAIL_PID1"], "LAB_JAIL_USER": ctx.jail["LAB_JAIL_USER"]})
        params = {"lab_ctx": ctx.key, **({"env": env} if env else {})}
        agent_kwargs = {"llm": llm, "tools": [Tool(name=TerminalTool.name, params=params),
                                              Tool(name=FileEditorTool.name, params={"lab_ctx": ctx.key}),
                                              Tool(name=TaskTrackerTool.name)],
                        "agent_context": AgentContext(skills=[], current_datetime=datetime.now(self.tz))}
        if self.cfg.get("CONDENSER_MAX_EVENTS"):
            from openhands.sdk.context.condenser import LLMSummarizingCondenser
            agent_kwargs["condenser"] = LLMSummarizingCondenser(
                llm=llm.model_copy(update={"usage_id": "condenser"}), max_size=int(self.cfg["CONDENSER_MAX_EVENTS"]),
                keep_first=int(self.cfg.get("CONDENSER_KEEP_FIRST") or 4))
        return Agent(**agent_kwargs)

    def write_conv(self, tag: str, kind: str, sink: CallSink, conv, extra: dict) -> None:
        try:
            events = list(conv.state.events) if conv is not None else []
        except Exception:
            events = []
        tid = f"{self.trial}/{tag}"
        t = self.tito_clients.get(tag)
        if t is not None:
            self.tito_stats[tag] = t.stats.summary()
        if tag in self.tito_stats:
            extra = {**extra, "tito": self.tito_stats[tag]}
        d = atif.conversation_trajectory(tid, sink.snapshot(), events, {"kind": kind, "tag": tag, **extra},
                                         self.agent.model_name, self.tokens, SDK_VERSION)
        atif.write_json(self.traj_dir / f"{tag}.json", d)

    def jail_start(self, name: str):
        try:
            j = self.helper("jail-start", name, self.user).get("jail")
        except Exception as e:
            print(f"[lab] {name}: no isolation ({e})", flush=True)
            return None
        return j

    def jail_kill(self, jail) -> None:
        if not jail:
            return
        try:
            self.helper("jail-kill", jail["holder"], jail["pid1"], timeout=60)
        except Exception as e:
            print(f"[lab] jail kill failed: {e}", flush=True)

    # one conversation (experiment or selector) ---------------------------------------------------------------------
    def _conversation(self, ctx: ExpContext, sink: CallSink, prompt: str, cap: int, t_end: float, force_at: float,
                      grace_join: float, nudges_max: int, nudge_text, nudge_min_s: float, nudge_min_it: int,
                      mark: str, exp=None, sel_dir=None, box: dict | None = None) -> dict:
        """Run the conversation in its own thread under the watchdog (lab_runner.run_experiment's structure). Returns
        {conv, status, why, nudges, watchdog}."""
        st = box if box is not None else {}
        st.update(conv=None, status="ok", nudges=0)
        why: dict = {}

        def stop(reason):
            why.setdefault("r", reason)
            lr._async_pause(st["conv"])
        ctx.stop_cb = stop

        def body():
            try:
                agent = self.make_agent(ctx, sink, exp=exp, sel_dir=sel_dir)
                conv = Conversation(agent=agent, workspace=ctx.d, max_iteration_per_run=cap)
                st["conv"] = conv
                conv.send_message(prompt)
                conv.run()
                while (st["nudges"] < nudges_max and "r" not in why and not self.stopping and not ctx.exists(mark)):
                    left_s, left_it = t_end - time.time(), cap - lr._count_calls(conv)
                    if left_s < nudge_min_s or left_it < nudge_min_it:
                        break
                    st["nudges"] += 1
                    print(f"[lab] {ctx.tag}: nudge {st['nudges']} ({left_s / 60:.0f} min, {left_it} steps left)",
                          flush=True)
                    try:
                        conv.max_iteration_per_run = left_it
                    except Exception:
                        pass
                    conv.send_message(nudge_text(left_s, left_it))
                    conv.run()
            except Exception as e:
                st["status"] = f"error: {type(e).__name__}: {e}"[:500]

        th = self.thread(body, name=f"lab-{ctx.tag}")
        while th.is_alive() and time.time() < t_end and not self.stopping and not sink.fatal:
            th.join(1.0)
        if sink.fatal and not self.fatal:
            self.fatal = sink.fatal
            print(f"[lab] {ctx.tag}: FATAL: {sink.fatal}", flush=True)
            self.stop_all("fatal")
        watchdog = None
        if th.is_alive():
            stop("time" if not self.stopping else "stopped")
            while th.is_alive() and time.time() < force_at and not self.stopping:
                th.join(1.0)
        if th.is_alive():
            watchdog = "forced"
            print(f"[lab] {ctx.tag}: watchdog: still running {time.time() - t_end:.0f}s after its deadline: killing its "
                  f"processes", flush=True)
            self.jail_kill(ctx.jail)
            ctx.jail = None
            ctx.stopping = True
            lr._async_pause(st["conv"])
            th.join(5.0 if self.stopping else grace_join)
            if th.is_alive():
                watchdog = "abandoned"
                print(f"[lab] {ctx.tag}: watchdog: the conversation does not return; abandoned", flush=True)
        return {"conv": st["conv"], "status": st["status"], "why": why.get("r"), "nudges": st["nudges"],
                "watchdog": watchdog}

    def run_experiment(self, tag, d, prompt, results, max_iter=None, max_seconds=None, hard_deadline=None):
        d = str(d)
        name = Path(d).name
        t0 = time.time()
        cap = int(max_iter or self.cfg.get("LAB_EXP_MAX_ITER") or 100)
        secs = float(max_seconds or self.cfg.get("LAB_EXP_MAX_SECONDS") or 5400)
        t_end = t0 + secs
        force_at = t_end + lr._grace()
        if hard_deadline is not None:
            force_at = max(t_end, min(force_at, hard_deadline))
        self.helper("exp-init", d, self.user)
        jail = self.jail_start(name)
        ctx = ExpContext(self, tag, d, "exp", self.user, jail)
        self.active[tag] = ctx
        lr.DEADLINES[name] = {"t_end": t_end, "warn": lr.warn_seconds(), "dir": d, "tag": tag, "kind": "exp",
                              "auto": lr.auto_submit_on(), "warned": False,
                              "killall": bool(self.cfg.get("LAB_TEST_KILLALL")) and self.cfg["LAB_TEST_KILLALL"] in (tag, "all")}
        url, sess = self.base_url(tag)
        entry = {"tag": tag, "kind": "experiment", "path": f"trajectories/{tag}.json",
                 "trajectory_id": f"{self.trial}/{tag}", "ts": t0}
        with self._lock:
            self.convs.append(entry)
        conv_box = {"conv": None}
        extra = {"dir": d, "session": sess, "t": self.agent.t, "trial": self.trial,
                 **({"episode": self.agent.episode} if self.agent.episode else {})}
        sink = CallSink(tag, require_ids=self.tokens,
                        on_call=lambda n: (n % CHECKPOINT_EVERY == 0) and self.write_conv(tag, "experiment", sink,
                                                                                         conv_box["conv"], extra))
        exp_stream = self.stream(sink, "experiment")

        def nudge_text(left_s, left_it):
            msg = lr.NUDGE.format(minutes=max(1, round(left_s / 60)), steps=left_it)
            if lr.auto_submit_on():
                msg = msg.replace("If you do not submit, your work is lost to the lab.",
                                  "If you do not submit, the lab submits your best validated file without your "
                                  "write-up (and nothing if you validated none).")
            return msg

        try:
            out = self._conversation(ctx, sink, prompt, cap, t_end, force_at,
                                     float(self.cfg.get("LAB_FORCE_JOIN_SECONDS") or 30),
                                     int(self.cfg.get("LAB_NUDGES") or 0), nudge_text,
                                     float(self.cfg.get("LAB_NUDGE_MIN_SECONDS") or 180),
                                     int(self.cfg.get("LAB_NUDGE_MIN_STEPS") or 5), ".submitted", exp=name,
                                     box=conv_box)
        finally:
            ctx.stopping = True
            self.jail_kill(ctx.jail)
        conv = out["conv"]
        conv_box["conv"] = conv
        calls = lr._count_calls(conv) if conv is not None else 0
        ended_by = out["why"] or "agent"
        if ended_by == "agent" and calls >= cap:
            ended_by = "steps"
        if out["status"] != "ok":
            ended_by = "crash"
        events = []
        try:
            events = list(conv.state.events) if conv is not None else []
        except Exception:
            pass
        self.dump_events(tag, events)
        secs_used = round(time.time() - t0)
        notes = base64.b64encode(lr._last_notes(events).encode()).decode() or "-"
        end = {}
        try:
            end = self.helper("exp-end", d, tag, self.trial, calls, secs_used, ended_by, notes,
                              env={"LAB_LOGS_DIR": LOGS})
        except Exception as e:
            print(f"[lab] {tag}: record / publish failed: {e}", flush=True)
        ctx.close()
        self.active.pop(tag, None)
        dl = lr.DEADLINES.pop(name, None) or {}
        submitted, auto = bool(end.get("submitted")), end.get("auto")
        # A trial that is being cancelled (Harbor's timeout or SIGTERM; `harbor job resume` deletes such trials and runs
        # them again) keeps its record in its own logs only: appending it would leave a record of a deleted trial in
        # the store next to its rerun's (seen in the resume test).
        appended = [] if self.stopping else self.append_records(end.get("ids") or [])
        results[tag] = {"dir": d, "seconds": secs_used, "status": out["status"], "submitted": submitted,
                        "auto_submitted": bool(auto), "ended_by": ended_by if not submitted else "submit",
                        "calls": calls, "records": end.get("ids") or [], "nudges": out["nudges"],
                        "warned": bool(dl.get("warned")), "watchdog": out["watchdog"], "isolated": jail is not None,
                        "model_calls": len(sink.calls), "appended": appended}
        extra.update(ended_by=results[tag]["ended_by"], watchdog=out["watchdog"], record_ids=end.get("ids") or [],
                     seconds=secs_used, submitted=submitted, auto_submitted=bool(auto), status=out["status"])
        self.write_conv(tag, "experiment", sink, conv, extra)
        self.stream_close(exp_stream, results[tag]["ended_by"])
        entry.update(result=results[tag], summary=f"{results[tag]['ended_by']}, {calls} steps, {secs_used}s")
        how = "submitted" if submitted else ("auto-submitted" if auto else "no submission")
        print(f"[lab] experiment {tag} done in {secs_used}s ({out['status']}; {how}, ended by "
              f"{results[tag]['ended_by']}" + (f"; watchdog {out['watchdog']}" if out["watchdog"] else "") + ")",
              flush=True)

    def append_records(self, ids: list[str]) -> list[str]:
        store = self.agent.store
        if store is None or not ids:
            return []
        done = []
        for rid in ids:
            tmp = Path(tempfile.mkdtemp(prefix=f".rec-{rid}-", dir=self.agent.logs_dir))
            try:
                self.bridge.download_dir(f"{LAB}/store/{rid}", tmp / rid)
                if store.append(self.agent.task, tmp / rid, self.trial, self.agent.t) is not None:
                    done.append(rid)
            except Exception as e:
                print(f"[lab] record store append {rid} failed: {type(e).__name__}: {e}", flush=True)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        return done

    def dump_events(self, tag: str, events) -> None:
        try:
            p = self.host_dir / tag / "events.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "w") as fh:
                for ev in events:
                    try:
                        fh.write(json.dumps({"type": type(ev).__name__, "text": str(ev)[:20000]}) + "\n")
                    except Exception:
                        pass
        except Exception:
            pass

    def run_selector(self, max_iter=None, max_seconds=None) -> dict:
        cands = self.helper("candidates")
        sel = {"selector": True, "candidates": cands, "best_val": cands[0]["id"] if cands else None, "nominee": None,
               "reason": None, "calls": 0, "seconds": 0, "ended_by": None, "skipped": None, "status": "ok",
               "nudges": 0}
        it0, secs0 = lr.sel_limits()
        max_iter, max_seconds = int(max_iter or it0), float(max_seconds or secs0)
        if len(cands) < 2:
            sel["skipped"] = f"{len(cands)} candidate(s): nothing to choose"
            print(f"[lab] selector skipped: {sel['skipped']}", flush=True)
        else:
            d = f"/workspace/sel_{lr._code()}"
            name = Path(d).name
            self.helper("exp-init", d, self.user)
            t0 = time.time()
            print(f"[lab] selector: {len(cands)} candidates {[c['id'] for c in cands]}; {max_iter} steps, "
                  f"{max_seconds / 60:.0f} min", flush=True)
            jail = self.jail_start(name)
            ctx = ExpContext(self, "selector", d, "selector", self.user, jail)
            self.active["selector"] = ctx
            t_end = t0 + max_seconds
            lr.DEADLINES[name] = {"t_end": t_end, "warn": min(lr.warn_seconds(), max_seconds / 3), "kind": "selector",
                                  "tag": "selector", "warned": False}
            _, sess = self.base_url("selector")
            entry = {"tag": "selector", "kind": "selector", "path": "trajectories/selector.json",
                     "trajectory_id": f"{self.trial}/selector", "ts": t0}
            with self._lock:
                self.convs.append(entry)
            extra = {"dir": d, "session": sess, "t": self.agent.t, "trial": self.trial}
            conv_box = {"conv": None}
            sink = CallSink("selector", require_ids=self.tokens,
                            on_call=lambda n: (n % CHECKPOINT_EVERY == 0) and self.write_conv(
                                "selector", "selector", sink, conv_box["conv"], extra))
            sel_stream = self.stream(sink, "selector")
            try:
                out = self._conversation(
                    ctx, sink, lr.selector_prompt(self.instruction, len(cands), max_seconds, max_iter), max_iter,
                    t_end, t_end + float(self.cfg.get("LAB_SEL_GRACE_SECONDS") or 60),
                    float(self.cfg.get("LAB_FORCE_JOIN_SECONDS") or 30), int(self.cfg.get("LAB_SEL_NUDGES") or 0),
                    lambda s, i: lr.SEL_NUDGE.format(minutes=max(1, round(s / 60)), steps=i),
                    float(self.cfg.get("LAB_SEL_NUDGE_MIN_SECONDS") or 60),
                    int(self.cfg.get("LAB_SEL_NUDGE_MIN_STEPS") or 2), ".nominated", sel_dir=d, box=conv_box)
            finally:
                ctx.stopping = True
                self.jail_kill(ctx.jail)
            conv = out["conv"]
            conv_box["conv"] = conv
            sel.update(status=out["status"], nudges=out["nudges"], ended_by=out["why"] or "agent")
            if out["watchdog"]:
                sel["watchdog"] = out["watchdog"]
            sel["calls"] = lr._count_calls(conv) if conv is not None else 0
            try:
                self.dump_events("selector", list(conv.state.events) if conv is not None else [])
            except Exception:
                pass
            sel["seconds"] = round(time.time() - t0)
            nom = None
            try:
                r = self.bridge.exec(f"cat {shlex.quote(d + '/.nominated')}", kind="lab", timeout=60)
                nom = json.loads(r.stdout) if r.return_code == 0 else None
            except Exception:
                nom = None
            if nom and nom.get("id") in {c["id"] for c in cands}:
                sel["nominee"], sel["reason"], sel["ended_by"] = nom["id"], nom.get("reason"), "nominate"
            ctx.close()
            self.active.pop("selector", None)
            lr.DEADLINES.pop(name, None)
            extra.update(ended_by=sel["ended_by"], watchdog=sel.get("watchdog"), seconds=sel["seconds"],
                         nominee=sel["nominee"], status=sel["status"])
            self.write_conv("selector", "selector", sink, conv, extra)
            self.stream_close(sel_stream, sel["ended_by"])
            entry.update(result=sel, summary=f"nominee {sel['nominee']}, ended by {sel['ended_by']}")
            print(f"[lab] selector done in {sel['seconds']}s ({sel['status']}; nominee {sel['nominee']}, best-val "
                  f"{sel['best_val']}, ended by {sel['ended_by']})", flush=True)
        sel["t"] = self.agent.t
        self.selection = sel
        (self.host_dir).mkdir(parents=True, exist_ok=True)
        (self.host_dir / "selection.json").write_text(json.dumps(sel, indent=1))
        return sel

    def stop_all(self, why: str = "stopped") -> None:
        """Stop everything now (Harbor's cancellation, a fatal capture check): no new tool calls, pending sandbox calls
        cancelled (they return at once), conversations paused."""
        self.stopping = True
        for ctx in list(self.active.values()):
            ctx.stopping = True
            if ctx.stop_cb:
                try:
                    ctx.stop_cb(why)
                except Exception:
                    pass
        self.bridge.cancel_pending()

    # the trial --------------------------------------------------------------------------------------------------------
    def main(self) -> None:
        self.overlay()
        try:
            self._main()
        finally:
            lr.env_overlay(None)
            self.done.set()

    def _main(self) -> None:
        cfg = self.cfg
        print(f"[lab] trial {self.trial}: mode {self.mode}; the record holds {self.agent.t} finished experiment(s); "
              f"tokens {'on' if self.tokens else 'off'}; session {self.session}", flush=True)
        if self.mode == "selector":
            self.run_selector()
            return
        if self.mode == "lab":
            ccfg = lr.continuous_cfg()
            self.run_t_end = time.time() + ccfg["total_seconds"]
            crash = CrashGuard(cfg.get("LAB_CRASH_LIMIT") or 3, cfg.get("LAB_CRASH_BACKOFF_S") or 60,
                               cfg.get("LAB_CRASH_BACKOFF_MAX_S") or 900, cfg.get("LAB_CRASH_GIVE_UP") or 12,
                               log=lambda m: print(m, flush=True))
            self.crash_guard = crash

            def runner(tag, d, prompt, *a, **kw):
                self.overlay()
                try:
                    if crash.give_up:
                        self.results[tag] = {"dir": str(d), "status": "skipped: crash limit", "calls": 0}
                        return
                    crash.before_start(self.run_t_end - 300)
                    self.run_experiment(tag, d, prompt, self.results, hard_deadline=self.run_t_end, **kw)
                    crash.record(self.results.get(tag))
                    if crash.give_up:
                        print(f"[lab] {crash.streak} experiments in a row crashed: starting no more experiments",
                              flush=True)
                        ccfg["total_steps"] = 0  # plan_next starts nothing more; run_continuous ends with the runners
                finally:
                    lr.env_overlay(None)
            print(f"[lab] continuous lab {ccfg}", flush=True)
            lr.run_continuous(self.instruction, self.agent.model_name, None, None, self.trial, None, self.results,
                              cfg=ccfg, runner=self.guard(runner))
            self.end_running("run deadline")
        else:
            d = f"/workspace/exp_{lr._code()}"
            self.run_experiment(lr.EXP_TAG, d, lr.lab_prompt(self.instruction, Path(d)), self.results)
        if self.stopping:
            return
        if (cfg.get("LAB_FINAL") or "best") == "best":
            if self.mode == "lab" and cfg.get("LAB_SELECTOR") == "1":
                sel = self.run_selector()
                self.final = self.helper("final", sel.get("nominee") or "-", sel.get("best_val") or "-",
                                         env={"LAB_FINAL_MODE": "selector"}).get("final")
            else:
                self.final = self.helper("final", "-", "-").get("final")

    def guard(self, runner):
        """run_continuous's runner, skipped once the trial is stopping."""
        def g(tag, d, prompt, *a, **kw):
            if self.stopping:
                self.results[tag] = {"dir": str(d), "status": "skipped", "calls": 0}
                return
            return runner(tag, d, prompt, *a, **kw)
        return g

    def end_running(self, why: str) -> None:
        """Experiments still running past the run's guard (run_continuous moved on): stop them; their records are
        written by their own run_experiment when the thread returns (bounded by its watchdog)."""
        for tag, ctx in list(self.active.items()):
            print(f"[lab] {tag}: still running at the {why}: stopping it", flush=True)
            ctx.stopping = True
            if ctx.stop_cb:
                ctx.stop_cb("time")
            self.jail_kill(ctx.jail)

    def finish(self, context: HarborContext | None) -> None:
        """Write the root trajectory and the lab files; fill Harbor's context. Never raises."""
        if not self.done.wait(45):  # stopped: the experiments' records are being written (bounded by their watchdog)
            print("[lab] the lab did not end within 45 s of the stop; writing what there is", flush=True)
        try:
            recs = self.helper("records", timeout=120)
        except Exception as e:
            recs = {"store": [], "archive": [], "error": str(e)}
        keep = ("id", "seq", "status", "score", "signed", "sha256")
        lab = {"lab": True, "accum": True, "external": True, "mode": self.mode, "trial": self.trial,
               "session": self.session, "t": self.agent.t, "snapshot": sorted(self.agent.snapshot_ids),
               "async": self.mode == "experiment", "continuous": self.mode == "lab", "selector": self.mode == "selector",
               "experiments": self.results, "store": recs.get("store") or [],
               "archive": [{k: r.get(k) for k in keep} for r in recs.get("archive") or []],
               "final": self.final, "selection": self.selection, "fatal": self.fatal,
               "exec": self.bridge.stats.summary(), "host": self.agent.host_usage(),
               "tito": self.tito_stats if self.tito else None,
               "episode": self.agent.episode,   # task groups: {group, wave, slot, visit}
               "crashes": ({"total": self.crash_guard.total, "streak": self.crash_guard.streak,
                            "gave_up": self.crash_guard.give_up} if getattr(self, "crash_guard", None) else None)}
        try:
            self.host_dir.mkdir(parents=True, exist_ok=True)
            (self.host_dir / "lab.json").write_text(json.dumps(lab, indent=1, default=str))
            root = atif.root_trajectory(self.trial, self.instruction, sorted(self.convs, key=lambda c: c["ts"]), lab,
                                        self.agent.model_name, SDK_VERSION)
            atif.write_json(self.agent.logs_dir / "trajectory.json", root)
        except Exception as e:
            print(f"[lab] cannot write the root trajectory: {type(e).__name__}: {e}", flush=True)
        if context is not None:
            try:
                n_in = n_out = n_cache = 0
                details = []
                for c in self.convs:
                    p = self.traj_dir / Path(c["path"]).name
                    try:
                        t = json.loads(p.read_text())
                    except Exception:
                        continue
                    fm = t.get("final_metrics") or {}
                    n_in += fm.get("total_prompt_tokens") or 0
                    n_out += fm.get("total_completion_tokens") or 0
                    n_cache += fm.get("total_cached_tokens") or 0
                    details.append({"tag": c["tag"], "path": f"agent/{c['path']}", "calls": (t.get("extra") or {}).get("calls")})
                context.n_input_tokens, context.n_output_tokens, context.n_cache_tokens = n_in, n_out, n_cache
                context.metadata = {**(context.metadata or {}), "lab": {"mode": self.mode, "conversations": details,
                                                                        "final": self.final, "fatal": self.fatal}}
            except Exception as e:
                print(f"[lab] cannot fill the agent context: {e}", flush=True)


class LabAgent(BaseAgent):
    """The lab, external (see the module docstring)."""

    capabilities = AgentCapabilities(atif=True)

    def __init__(self, logs_dir: Path, model_name: str | None = None, *args, base_url: str | None = None,
                 api_key_env: str = "MSL_LLM_API_KEY", record_store: str | None = None, session: str | None = None,
                 task: str | None = None, experience_url: str | None = None, experience_run: str | None = None,
                 experience_token_file: str | None = None, group: str | None = None, wave=None, slot=None, visit=None,
                 **kwargs):
        base_keys = {"logger", "mcp_servers", "skills_dir", "extra_env", "load_trajectory", "environment_logs_dir"}
        base_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in base_keys}
        for k in list(kwargs):  # harbor-internal kwargs we do not use
            if k.startswith("override_") or k in ("registry_spec", "version"):
                kwargs.pop(k)
        super().__init__(logs_dir, model_name, *args, **base_kw)
        self.cfg = resolve_config(kwargs)
        self.base_url = base_url or os.environ.get("MSL_LLM_BASE_URL") or ""
        # TITO (opt-in): --ak tito=on / LAB_TITO=1, with the served model's tokenizer + chat template
        # (--ak tito_tokenizer=<HF dir> / LAB_TITO_TOKENIZER).
        # preserve_thinking (opt-in, text mode or TITO): --ak preserve_thinking=on / LAB_PRESERVE_THINKING=1 sends
        # chat_template_kwargs={"preserve_thinking": true}: templates that read it (Qwen3.6) keep every assistant
        # turn's <think> instead of only those after the last real user message. Qwen3.5-9B's template ignores it.
        self.template_kwargs = ({"preserve_thinking": True} if _truthy(self.cfg.get("LAB_PRESERVE_THINKING", "0"))
                                else {})
        self.renderer = None
        if _truthy(self.cfg.get("LAB_TITO", "0")):
            path = self.cfg.get("LAB_TITO_TOKENIZER")
            if not path:
                raise ValueError("tito=on needs tito_tokenizer=<the served model's HF dir> (LAB_TITO_TOKENIZER)")
            from .tito import ChatRenderer
            self.renderer = ChatRenderer(path)
            if self.template_kwargs and not self.renderer.template_knows("preserve_thinking"):
                print(f"[lab] WARNING: preserve_thinking is set but {path}'s chat template ignores it", flush=True)
        self.api_key = os.environ.get(api_key_env) or os.environ.get("MSL_LLM_API_KEY") or ""
        self.store = RecordStore(record_store) if record_store else None
        # Training: stream every captured call to the experience service (docs/agents/EXPERIENCE_AND_CREDIT.md §3);
        # the trial dir keeps the ATIF either way. Off unless experience_url is given.
        self.experience = None
        if experience_url:
            from src.experience.client import ExperienceClient

            self.experience = ExperienceClient.from_options(experience_url, experience_run, experience_token_file)
        # The trial's id: the forwarder session (the dispatcher's trial id = Harbor's job name, which keys the run's
        # trials/ dir and the records' `trial`, as the in-sandbox runner's URL did), else Harbor's trial dir name.
        self.session = session or Path(logs_dir).parent.name
        self.trial = self.session
        # Task groups (docs/agents/EXPERIENCE_AND_CREDIT.md §3.11; the dispatcher's --ak group / wave / slot / visit):
        # where this episode belongs, in its experience stream and its trajectories. None outside groups.
        self.episode = None if not group else {
            "group": str(group), **{k: (int(v) if v not in (None, "") else None)
                                    for k, v in (("wave", wave), ("slot", slot), ("visit", visit))}}
        # The record store's task key: --ak task (the dispatcher's), else the task dir of Harbor's trial config (the
        # trial dir name is the task name cut to 32 characters: a plain `harbor run` would key the store by it).
        self._task_given = bool(task)
        self.task = task or task_from_trial_config(Path(logs_dir).parent) or self.session.split("__")[0]
        self.t = 0
        self.snapshot_ids: set[str] = set()
        self.keep_uploaded: set[str] = set()
        self.sandbox_env: dict = {}
        self.nice = "/usr/bin/nice"
        self.user = "root"
        self.tz = timezone.utc
        self.bridge: Bridge | None = None
        self._usage0 = None

    @staticmethod
    def name() -> str:
        return "msl-lab-openhands"

    def version(self) -> str | None:
        return SDK_VERSION

    def host_usage(self) -> dict:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF)
        cpu = ru.ru_utime + ru.ru_stime
        out = {"cpu_s": round(cpu, 1), "max_rss_mb": round(ru.ru_maxrss / 1024, 1)}
        if self._usage0 is not None:
            out["cpu_s_run"] = round(cpu - self._usage0[0], 1)
            out["wall_s_run"] = round(time.time() - self._usage0[1], 1)
            out["cpu_frac_run"] = round(out["cpu_s_run"] / max(out["wall_s_run"], 1e-9), 4)
        return out

    async def _x(self, environment: BaseEnvironment, command: str, timeout: int = 600, check: bool = True, env=None):
        r = await environment.exec(command=command, user="root", timeout_sec=timeout, env=env)
        if check and r.return_code != 0:
            raise RuntimeError(f"setup command failed ({r.return_code}): {command[:200]}: "
                               f"{((r.stderr or '') + (r.stdout or '')).strip()[-1500:]}")
        return r

    async def setup(self, environment: BaseEnvironment) -> None:
        if not self.base_url:
            raise ValueError("LabAgent needs --ak base_url=<forwarder URL> (or MSL_LLM_BASE_URL)")
        if not self.api_key:
            raise ValueError("LabAgent needs the model key in the environment (MSL_LLM_API_KEY)")
        cfg = self.cfg
        x = self._x
        if not self._task_given:  # Harbor writes the trial's config.json after creating the agent
            self.task = task_from_trial_config(self.logs_dir.parent) or self.task
        # tmux (the task images have it; install like Terminus2 if missing) and the OpenHands tools for the file editor
        await x(environment, "command -v tmux >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq tmux) "
                             ">/dev/null 2>&1 || (apk add --no-cache tmux) >/dev/null 2>&1; command -v tmux", 900)
        chk = await x(environment, '[ -f /opt/openhands-sdk-venv/bin/python ] && /opt/openhands-sdk-venv/bin/python '
                                   '-c "import openhands.tools.file_editor" 2>/dev/null', 120, check=False)
        if chk.return_code != 0:
            user = getattr(environment, "default_user", None) or "root"
            q = shlex.quote(str(user))
            await x(environment, f"mkdir -p /opt/openhands-sdk-venv && (chown {q}:{q} /opt/openhands-sdk-venv || "
                                 f"chown {q} /opt/openhands-sdk-venv)", 60, check=False)
            await environment.exec(
                command=("set -euo pipefail; command -v curl >/dev/null || (apt-get update -qq && apt-get install -y "
                         "-qq curl) >/dev/null 2>&1; curl -LsSf https://astral.sh/uv/install.sh | sh && "
                         'if [ -f "$HOME/.local/bin/env" ]; then source "$HOME/.local/bin/env"; fi && '
                         "uv python install 3.12 && uv venv /opt/openhands-sdk-venv --python 3.12 --clear && "
                         "source /opt/openhands-sdk-venv/bin/activate && "
                         f"uv pip install openhands-sdk=={SDK_VERSION} openhands-tools=={SDK_VERSION} fastapi"),
                user=user, timeout_sec=1800)
            await x(environment, '/opt/openhands-sdk-venv/bin/python -c "import openhands.tools.file_editor"', 300)
        # the lab's sandbox side: as LabOpenHandsSDK.install
        uploads = [(ROLLOUT / "lab_runner.py", "/installed-agent/lab_runner.py"),
                   (SANDBOX_DIR / "lab_sandbox.py", HELPER),
                   (SANDBOX_DIR / "oh_file_editor.py", "/installed-agent/oh_file_editor.py"),
                   (ROLLOUT / "experiments_cli.py", "/usr/local/bin/experiments"),
                   (ROLLOUT / "lab_validate_wrapper.sh", "/tmp/msl-validate-wrapper")]
        for src, dst in uploads:
            await environment.upload_file(source_path=src, target_path=dst)
        validate = cfg.get("LAB_VALIDATE", "on")
        await x(environment,
                "chmod 755 /installed-agent /installed-agent/*.py /usr/local/bin/experiments && "
                f"mkdir -p {LAB}/store {LAB}/archive && chmod 1777 {LAB} {LAB}/store && "
                + ("" if cfg.get("LAB_LIST_WORKSPACE") == "1" else "chmod 1733 /workspace && ")
                + ("rm -f /usr/local/bin/validate /usr/local/bin/validate.orig /usr/local/bin/validate-root "
                   "/workspace/validate.py /etc/sudoers.d/validate" if validate == "off" else
                   "if [ -x /usr/local/bin/validate ] && [ ! -e /usr/local/bin/validate.orig ]; then "
                   "mv /usr/local/bin/validate /usr/local/bin/validate.orig; fi && "
                   "install -m 755 /tmp/msl-validate-wrapper /usr/local/bin/validate"), 300)
        env = cfg.get
        conf = {"validate": env("LAB_VALIDATE", "on") != "off", "lower_is_better": env("LAB_LOWER_IS_BETTER") == "1",
                "min_field_chars": int(env("LAB_MIN_FIELD_CHARS") or 20), "validate_cap": int(env("LAB_VALIDATE_CAP") or 0),
                "keep_max_mb": float(env("LAB_KEEP_MAX_MB") or 200), "code_max_mb": float(env("LAB_CODE_MAX_MB") or 10),
                "code_file_max_mb": float(env("LAB_CODE_FILE_MAX_MB") or 2),
                "submission_max_mb": float(env("LAB_SUBMISSION_MAX_MB") or 500), "sel_top_m": int(env("LAB_SEL_TOP_M") or 8),
                "sel_tagsets": env("LAB_SEL_TAGSETS") == "1", "sel_field_chars": int(env("LAB_SEL_FIELD_CHARS") or 400),
                "auto_submit": env("LAB_AUTO_SUBMIT", "1") != "0", "continuous": env("LAB_CONTINUOUS") == "1"}
        r = await x(environment, shlex.join([HELPER_PY, HELPER, "config", base64.b64encode(json.dumps(conf).encode()).decode()]),
                    120, env={"MSL_LAB_PURE": "1"})
        if "@@MSL_LAB@@" not in (r.stdout or ""):
            raise RuntimeError(f"lab_sandbox config failed: {(r.stderr or '')[-1000:]}")
        # the record (training): the task's record folders without keep/, root-owned, world-readable
        if self.store is not None:
            stage = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=self.logs_dir))
            try:
                self.t, ids = self.store.stage_snapshot(self.task, stage)
                self.snapshot_ids = set(ids)
                if ids:
                    await environment.upload_dir(source_dir=stage, target_dir=f"{LAB}/archive")
            finally:
                shutil.rmtree(stage, ignore_errors=True)
            await x(environment, f"rm -f {LAB}/archive/.lock {LAB}/archive/seq; chown -R root:root {LAB}/archive && "
                                 f"chmod -R a+rX,go-w {LAB}/archive", 600)
        # the sandbox's clock zone, environment, nice and default user
        self.user = str(getattr(environment, "default_user", None) or "root")
        r = await x(environment, "date +%z; command -v nice || true", 60)
        lines = (r.stdout or "").split()
        try:
            z = lines[0]
            sign = -1 if z.startswith("-") else 1
            self.tz = timezone(sign * timedelta(hours=int(z[1:3]), minutes=int(z[3:5])))
        except Exception:
            self.tz = timezone.utc
        self.nice = lines[1] if len(lines) > 1 else None
        r = await x(environment, "env -0", 60)
        senv = {}
        for item in (r.stdout or "").split("\0"):
            if "=" in item:
                k, v = item.split("=", 1)
                senv[k] = v
        for k in ("PWD", "OLDPWD", "SHLVL", "_"):
            senv.pop(k, None)
        self.sandbox_env = senv
        print(f"[lab] setup done: user {self.user}, tz {self.tz}, {len(senv)} env vars, record t={self.t}", flush=True)

    async def run(self, instruction: str, environment: BaseEnvironment, context: HarborContext) -> None:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF)
        self._usage0 = (ru.ru_utime + ru.ru_stime, time.time())
        install_tools()
        loop = asyncio.get_running_loop()
        self.bridge = Bridge(environment, loop)
        labrun = LabRun(self, self.bridge, instruction)
        self.labrun = labrun
        try:
            await asyncio.to_thread(labrun.main)
        except asyncio.CancelledError:
            print("[lab] cancelled (Harbor's agent timeout): stopping the lab", flush=True)
            labrun.stop_all("cancelled")
            raise
        finally:
            async def _finish():
                await asyncio.to_thread(labrun.finish, context)
            try:
                await asyncio.shield(asyncio.wait_for(_finish(), 60))
            except BaseException as e:  # noqa: BLE001
                print(f"[lab] finish did not complete: {type(e).__name__}: {e}", flush=True)
            self.bridge.close()
        if labrun.fatal:
            raise RuntimeError(f"lab agent: {labrun.fatal}")
