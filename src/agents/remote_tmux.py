"""OpenHands' terminal on a tmux server in the sandbox (docs/agents/EXTERNAL_LAB_AGENT.md §2, option A).

OpenHands 1.62 keeps all terminal semantics (PS1 JSON markers, 30 s no-change timeout, hard timeout, follow-up input,
C-c, output truncation, the pane pool's "a running command keeps its pane") in TerminalSession / TerminalExecutor /
TmuxPanePool, above libtmux. libtmux runs the tmux binary in one place, ``libtmux.common.tmux_cmd``; here that call is
routed through Harbor's ``environment.exec("tmux -S <socket> ...", user="root")`` for every libtmux Server whose
``tmux_bin`` is a ``msl-remote:<key>`` token (any other Server is untouched). The OpenHands classes are reused as they
are; the host couplings are replaced:

- the shells' environment is the SANDBOX's (captured at setup with ``env`` as root) + the experiment's env, never the
  host's (``build_terminal_env`` would copy the harness process's environment, API keys included); the tmux server is
  started under ``env -i`` with exactly that environment;
- the shell prefix is the sandbox's ``nice -n 10`` (OpenHands' process_priority_prefix) after the experiment's jail
  (src/rollout/lab_runner.jail_argv: nsenter into its PID namespace + setpriv to the experiment's user);
- no host socket lock / owner mark (one server per experiment, root, at /var/lib/msl-lab/tmux/<name>.sock);
- read_screen while a command runs waits in the sandbox for the pane to change (lab_sandbox.py ``screen``, up to
  READ_WAIT_S) instead of one exec per 0.5 s poll, so an idle long command costs <= ~0.5 exec/s.
"""
from __future__ import annotations

import hashlib
import shlex
import threading
import time
import uuid
from collections.abc import Mapping
from contextlib import suppress

import libtmux
import libtmux.common as _ltc

from openhands.sdk.tool import ToolAnnotations
from openhands.tools.terminal.constants import HISTORY_LIMIT, TMUX_SESSION_HEIGHT, TMUX_SESSION_WIDTH
from openhands.tools.terminal.definition import TerminalAction, TerminalObservation, TerminalTool
from openhands.tools.terminal.descriptions import UNIX_TOOL_DESCRIPTION
from openhands.tools.terminal.env import normalize_terminal_env
from openhands.tools.terminal.impl import TerminalExecutor
from openhands.tools.terminal.terminal.process_priority import should_lower_process_priority
from openhands.tools.terminal.terminal.tmux_pane_pool import DEFAULT_MAX_PANES, PooledTmuxTerminal, TmuxPanePool

REMOTE = "msl-remote:"
READ_WAIT_S = 2.0          # longest in-sandbox wait for a pane change (one exec)
WAIT_IF_POLLED_WITHIN = 1.5  # wait only inside a poll loop: the previous read was this recent and returned the same
HELPER = "/installed-agent/lab_sandbox.py"

_SANDBOXES: dict[str, "SandboxTmux"] = {}
_LOCK = threading.Lock()


class SandboxTmux:
    """One experiment's tmux server in the sandbox: its socket, the shells' environment and prefix, the bridge."""

    def __init__(self, bridge, socket_path: str, base_env: Mapping[str, str], nice: str | None = "/usr/bin/nice",
                 python: str = "python3"):
        self.bridge, self.socket_path, self.nice, self.python = bridge, socket_path, nice, python
        self.base_env = dict(base_env)
        self.key = uuid.uuid4().hex
        self.start_env: dict[str, str] | None = None
        with _LOCK:
            _SANDBOXES[self.key] = self

    @property
    def tmux_bin(self) -> str:
        return REMOTE + self.key

    def terminal_env(self, extra: Mapping[str, str] | None) -> dict[str, str]:
        """OpenHands' build_terminal_env with the sandbox's environment as the base (sanitized_env adds AI_AGENT;
        ensure_utf8_locale's fallback becomes LC_CTYPE=C.UTF-8 when the sandbox has no UTF-8 locale)."""
        env = dict(self.base_env)
        loc = next((env[k] for k in ("LC_ALL", "LC_CTYPE", "LANG") if env.get(k)), "")
        if "TMUX" not in env and not ("utf-8" in loc.lower() or "utf8" in loc.lower()):
            env["LC_ALL" if env.get("LC_ALL") else "LC_CTYPE"] = "C.UTF-8"
        env.update(normalize_terminal_env(extra) or {})
        if not env.get("AI_AGENT", "").strip():
            env["AI_AGENT"] = "openhands"
        return env

    def prefix(self, env: Mapping[str, str]) -> list[str]:
        """jail_argv(env) + process_priority_prefix(env), as the in-sandbox runner's install_jail builds it."""
        from src.rollout.lab_runner import jail_argv
        nice = [self.nice, "-n", "10"] if (self.nice and should_lower_process_priority(env)) else []
        return list(jail_argv(dict(env))) + nice

    def run(self, args: list[str], timeout: float | None = None, kind: str = "tmux"):
        """tmux <args> in the sandbox as root -> (returncode, stdout, stderr)."""
        argv = ["tmux", *[str(a) for a in args]]
        if self.start_env is not None and "new-session" in argv:
            argv = ["env", "-i", *[f"{k}={v}" for k, v in self.start_env.items()], *argv]
        r = self.bridge.exec(shlex.join(argv), user="root", env={"LC_ALL": "C.UTF-8"}, timeout=timeout or 60.0,
                             kind=kind)
        return r.return_code, r.stdout or "", r.stderr or ""

    def screen(self, pane_id: str, since: str | None, wait_s: float) -> str:
        """capture-pane -J -pS - of the pane, waiting in the sandbox up to wait_s for it to differ from `since`
        (md5 of the last raw capture)."""
        if not since or wait_s <= 0:
            rc, out, err = self.run(["-S", self.socket_path, "capture-pane", "-J", "-pS", "-", "-t", pane_id],
                                    kind="read")
        else:
            cmd = shlex.join([self.python, HELPER, "screen", self.socket_path, pane_id, since, f"{wait_s:g}"])
            r = self.bridge.exec(cmd, user="root", env={"LC_ALL": "C.UTF-8"}, timeout=wait_s + 60, kind="read_wait")
            rc, out, err = r.return_code, r.stdout or "", r.stderr or ""
        if rc != 0:
            raise libtmux.exc.LibTmuxException(err.strip() or f"capture-pane failed (rc {rc})")
        return out

    def kill_server(self) -> None:
        with suppress(Exception):
            self.run(["-S", self.socket_path, "kill-server"], timeout=30)
        with _LOCK:
            _SANDBOXES.pop(self.key, None)


class _RemoteTmuxCmd:
    """libtmux.common.tmux_cmd for a remote server: same attributes (cmd, returncode, stdout, stderr)."""

    def __init__(self, sbx: SandboxTmux, *args, timeout=None):
        self.cmd = ["tmux", *(str(a) for a in args)]
        rc, out, err = sbx.run(list(args), timeout=timeout)
        self.returncode = rc
        stdout_split = out.split("\n")
        while stdout_split and stdout_split[-1] == "":
            stdout_split.pop()
        self.stderr = [x for x in err.split("\n") if x]
        if "has-session" in self.cmd and len(self.stderr) and not stdout_split:
            self.stdout = [self.stderr[0]]
        else:
            self.stdout = stdout_split


_ORIG_TMUX_CMD = _ltc.tmux_cmd


class _DispatchTmuxCmd(_ORIG_TMUX_CMD):
    """Drop-in for libtmux's tmux_cmd: remote for msl-remote tmux_bin tokens, the original otherwise."""

    def __new__(cls, *args, tmux_bin=None, timeout=None, **kw):
        if tmux_bin is not None and str(tmux_bin).startswith(REMOTE):
            with _LOCK:
                sbx = _SANDBOXES.get(str(tmux_bin)[len(REMOTE):])
            if sbx is None:
                raise libtmux.exc.LibTmuxException("remote tmux server is gone (the experiment ended)")
            return _RemoteTmuxCmd(sbx, *args, timeout=timeout)
        return super().__new__(cls)

    def __init__(self, *args, tmux_bin=None, timeout=None, **kw):
        if tmux_bin is not None and str(tmux_bin).startswith(REMOTE):
            return
        super().__init__(*args, tmux_bin=tmux_bin, timeout=timeout, **kw)


def install() -> None:
    """Route libtmux's tmux_cmd (in every module that imported it) through _DispatchTmuxCmd. Idempotent."""
    import importlib
    if getattr(_ltc, "_msl_remote", False):
        return
    for name in ("libtmux.common", "libtmux.server", "libtmux.session", "libtmux.window", "libtmux.pane",
                 "libtmux.neo", "libtmux.options", "libtmux.hooks"):
        try:
            m = importlib.import_module(name)
        except ImportError:
            continue
        if getattr(m, "tmux_cmd", None) is _ORIG_TMUX_CMD:
            m.tmux_cmd = _DispatchTmuxCmd
    with suppress(Exception):
        _ltc.get_version.cache_clear()
    _ltc._msl_remote = True


class RemoteServer(libtmux.Server):
    """A libtmux Server whose commands run in the sandbox (tmux_bin = msl-remote token, -S socket in the sandbox)."""

    def __init__(self, sbx: SandboxTmux, **kw):
        install()
        super().__init__(socket_path=sbx.socket_path, tmux_bin=sbx.tmux_bin, **kw)
        self._sbx = sbx

    def is_alive(self) -> bool:
        try:
            return self._sbx.run(["-S", self._sbx.socket_path, "list-sessions"])[0] == 0
        except Exception:
            return False

    def raise_if_dead(self) -> None:
        if not self.is_alive():
            raise libtmux.exc.LibTmuxException("remote tmux server is not running")


class _RemotePane(libtmux.Pane):
    """libtmux's Pane.__repr__ queries tmux for the window and session (2 commands); OpenHands' pool formats the
    pane into debug messages on every checkout / checkin (f-strings are evaluated even when debug is off): 4 remote
    execs per terminal call. Same object, cheap repr."""

    def __repr__(self) -> str:
        return f"Pane({self.pane_id})"


PREFETCH_S = 1.0  # a capture taken with the keys is used by a read_screen this soon after


class RemoteTmuxTerminal(PooledTmuxTerminal):
    """A pooled pane whose read_screen may wait in the sandbox for the pane to change, and whose send_keys sends the
    keys (+ Enter) and captures the pane in ONE exec (tmux commands joined by ';'): TerminalSession reads the screen
    right after sending, and that read uses the capture (one exec per command instead of three)."""

    _sbx: SandboxTmux | None = None

    def send_keys(self, text: str, enter: bool = True) -> None:
        """TmuxTerminal.send_keys (same key handling: named specials, Ctrl-<letter>, literal text + Enter unless it
        ends in a newline), batched with a capture-pane."""
        from libtmux.common import escape_trailing_separator
        from openhands.tools.terminal.terminal.interface import parse_ctrl_key
        from openhands.tools.terminal.terminal.tmux_terminal import _TMUX_SPECIALS
        if not self._initialized or not isinstance(self.pane, libtmux.Pane):
            raise RuntimeError("Tmux terminal is not initialized")
        pid = self.pane.pane_id
        upper = text.strip().upper()
        ctrl = parse_ctrl_key(text)
        if upper in _TMUX_SPECIALS:
            cmds = [["send-keys", "-t", pid, _TMUX_SPECIALS[upper]]]
        elif ctrl is not None:
            cmds = [["send-keys", "-t", pid, ctrl]]
        else:
            cmds = [["send-keys", "-t", pid, "-l", "--", escape_trailing_separator(text)]]
            if enter and not text.endswith("\n"):
                cmds.append(["send-keys", "-t", pid, "Enter"])
        cmds.append(["capture-pane", "-J", "-p", "-S", "-", "-t", pid])
        argv = ["-S", self._sbx.socket_path]
        for i, c in enumerate(cmds):
            argv += ([";"] if i else []) + c
        rc, out, err = self._sbx.run(argv, kind="tmux")
        if rc != 0:
            self._prefetch = None
            raise libtmux.exc.LibTmuxException(err.strip() or f"send-keys failed (rc {rc})")
        self._prefetch = (out, time.monotonic())

    def clear_screen(self) -> None:
        """TmuxTerminal.clear_screen (`clear` + Enter, 0.1 s, clear-history) with the two keys in one exec."""
        if not self._initialized or not isinstance(self.pane, libtmux.Pane):
            raise RuntimeError("Tmux terminal is not initialized")
        pid = self.pane.pane_id
        self._prefetch = None
        rc, _, err = self._sbx.run(["-S", self._sbx.socket_path, "send-keys", "-t", pid, "--", "clear", ";",
                                    "send-keys", "-t", pid, "Enter"], kind="tmux")
        if rc != 0:
            raise libtmux.exc.LibTmuxException(err.strip() or f"send-keys failed (rc {rc})")
        time.sleep(0.1)
        rc, _, err = self._sbx.run(["-S", self._sbx.socket_path, "clear-history", "-t", pid], kind="tmux")
        if rc != 0:
            raise libtmux.exc.LibTmuxException(err.strip() or f"clear-history failed (rc {rc})")

    def read_screen(self) -> str:
        if not self._initialized or not isinstance(self.pane, libtmux.Pane):
            raise RuntimeError("Tmux terminal is not initialized")
        now = time.monotonic()
        st = getattr(self, "_rs", None) or {"t": 0.0, "h": None, "same": False}
        pre, self._prefetch = getattr(self, "_prefetch", None), None
        wait = READ_WAIT_S if (st["h"] and st["same"] and now - st["t"] < WAIT_IF_POLLED_WITHIN) else 0.0
        if pre is not None and now - pre[1] < PREFETCH_S:
            raw = pre[0]
        else:
            raw = self._sbx.screen(self.pane.pane_id, st["h"], wait)
        h = hashlib.md5(raw.encode("utf-8", "backslashreplace")).hexdigest()
        self._rs = {"t": time.monotonic(), "h": h, "same": h == st["h"]}
        lines = raw.split("\n")
        while lines and lines[-1] == "":
            lines.pop()
        return "\n".join(line.rstrip() for line in lines)


class RemoteTmuxPanePool(TmuxPanePool):
    """TmuxPanePool on the sandbox's tmux server (initialize / _create_pane without host couplings)."""

    def initialize(self) -> None:
        if self._initialized:
            return
        sbx: SandboxTmux = self._sbx
        env = sbx.terminal_env(self.env)
        sbx.start_env = env  # the server starts with exactly this environment (env -i): nothing else to unset
        session_name = f"openhands-pool-{self.username}-{uuid.uuid4()}"
        sbx.run(["-S", sbx.socket_path, "kill-server"])  # a stale server of a crashed earlier attempt
        self._server = RemoteServer(sbx)
        self._session = self._server.new_session(session_name=session_name, start_directory=self.work_dir,
                                                 kill_session=True, x=TMUX_SESSION_WIDTH, y=TMUX_SESSION_HEIGHT)
        # OpenHands also copies env into the session environment; the server's global environment already is env.
        self._session.set_option("history-limit", str(HISTORY_LIMIT))
        self._initial_window = self._session.active_window
        self._env_full = env
        self._initialized = True

    def _create_pane(self) -> PooledTmuxTerminal:
        assert self._session is not None
        shell_command = ["/bin/bash"]
        if self.username in ["root", "openhands"]:
            shell_command = ["su", self.username, "-"]
        priority_prefix = self._sbx.prefix(self._env_full)
        window = self._session.new_window(window_name=f"pane-{len(self._all_panes)}",
                                          window_shell=shlex.join([*priority_prefix, *shell_command]),
                                          start_directory=self.work_dir)
        active_pane = window.active_pane
        assert active_pane is not None
        if self._initial_window is not None:
            with suppress(Exception):
                self._initial_window.kill()
            self._initial_window = None
        terminal = RemoteTmuxTerminal(work_dir=self.work_dir, username=self.username, env=self.env)
        terminal._sbx = self._sbx
        terminal.server = self._server
        terminal.session = self._session
        terminal.window = window
        active_pane.__class__ = _RemotePane
        terminal.pane = active_pane
        ps1 = terminal.PS1
        active_pane.send_keys(f'set +H; export PROMPT_COMMAND=\'export PS1="{ps1}"\'; export PS2=""')
        time.sleep(0.1)
        terminal._initialized = True
        terminal.clear_screen()
        return terminal


class RemoteTerminalExecutor(TerminalExecutor):
    """TerminalExecutor (pool mode, always) on the sandbox's tmux. Same arguments as OpenHands' plus the SandboxTmux."""

    def __init__(self, sbx: SandboxTmux, working_dir: str, username: str | None = None,
                 no_change_timeout_seconds: int | None = None, env: Mapping[str, str] | None = None,
                 full_output_save_dir: str | None = None, max_panes: int = DEFAULT_MAX_PANES,
                 max_observation_wait_seconds: float | None = None):
        self._sbx = sbx
        self._max_observation_wait_seconds = max_observation_wait_seconds
        self.shell_path = None
        self._working_dir = working_dir
        self._username = username
        self._no_change_timeout_seconds = no_change_timeout_seconds
        self._terminal_type = "tmux"
        self._env = normalize_terminal_env(env)
        self._max_panes = max_panes
        self.full_output_save_dir = full_output_save_dir
        self._pool = None
        self._session = None
        self._sessions = {}
        self._sessions_lock = threading.Lock()
        self._pool_recovery_lock = threading.Lock()
        self._unfinished_pane = None
        self._initialize_pool()

    def _initialize_pool(self) -> None:
        pool = RemoteTmuxPanePool(self._working_dir, self._username, env=self._env, max_panes=self._max_panes)
        pool._sbx = self._sbx
        pool.initialize()
        self._pool = pool

    def close(self) -> None:
        with suppress(Exception):
            super().close()
        self._sbx.kill_server()


def terminal_tool(executor: TerminalExecutor) -> TerminalTool:
    """The tool TerminalTool.create builds (Unix description), around our executor (create itself checks the
    working dir on the host)."""
    return TerminalTool(action_type=TerminalAction, observation_type=TerminalObservation,
                        description=UNIX_TOOL_DESCRIPTION,
                        annotations=ToolAnnotations(title="terminal", readOnlyHint=False, destructiveHint=True,
                                                    idempotentHint=False, openWorldHint=True),
                        executor=executor)
