"""OpenHands' FileEditor run in the sandbox, one call per action (docs/agents/EXTERNAL_LAB_AGENT.md §2, §15 decision 2).

The editor (879 lines of direct open / stat / is_binary) is not shimmed: every action runs the UNCHANGED
FileEditorExecutor in the sandbox (src/agents/sandbox/oh_file_editor.py, under the openhands-tools 1.62.0 that the
setup installs at /opt/openhands-sdk-venv, as Harbor's installed OpenHands agent does) AS THE EXPERIMENT'S USER, and
returns the observation as JSON. Undo history persists across calls in a per-experiment directory
(/var/lib/msl-lab/fe/<experiment dir name>, owned by that user).

Payloads up to INLINE_MAX bytes travel base64-encoded in the command (one argv string: Linux caps it at 128 KiB);
larger ones (a big `create`) are uploaded as a file first.
"""
from __future__ import annotations

import base64
import json
import shlex
import tempfile
import uuid
from pathlib import Path

from openhands.sdk.tool import ToolExecutor
from openhands.tools.file_editor.definition import FileEditorAction, FileEditorObservation

PY = "/opt/openhands-sdk-venv/bin/python"
HELPER = "/installed-agent/oh_file_editor.py"
INLINE_MAX = 60_000
MARK = "@@MSL_FE_OBS@@"


class RemoteFileEditorExecutor(ToolExecutor):
    def __init__(self, bridge, workspace_root: str, history_dir: str, user: str | int | None = None,
                 python: str = PY, helper: str = HELPER, timeout: float = 1200.0, server: bool = True,
                 hang_log: Path | None = None, slow_s: float = 60.0):
        self.bridge, self.workspace_root, self.history_dir, self.user = bridge, workspace_root, history_dir, user
        # timeout: one action may take long in-process too (Stage 2: `view /workspace/public` of
        # histopathologic-cancer-detection lists ~220k mounted files 2 levels deep: > 180 s, the old limit, 5 times);
        # an action that times out is logged (hang_log: action, path, argument sizes; never contents), the server
        # (still busy with it) is restarted, and the action is tried once more with the one-shot helper.
        self.python, self.helper, self.timeout = python, helper, timeout
        self.hang_log, self.slow_s = hang_log, slow_s
        # server: a per-experiment helper process imports OpenHands once (~4 s) and serves every action over a unix
        # socket (a stdlib client per action, ~30 ms); started at the first action, restarted once if it died, and
        # the one-shot helper is the fallback.
        self.server, self.sock, self.server_up, self.server_failures = server, f"{history_dir}/fe.sock", False, 0

    def _exec(self, cmd, **kw):
        """bridge.exec, with the bridge's own timeout (the sandbox call never returned) read as hpc-sandbox's 124."""
        try:
            return self.bridge.exec(cmd, **kw)
        except TimeoutError as e:
            from types import SimpleNamespace
            return SimpleNamespace(return_code=124, stdout="", stderr=str(e))

    def log_hang(self, action: FileEditorAction, where: str, seconds: float, rc) -> None:
        """One JSON line per slow / timed-out action: the command, path, view range and the SIZES of the other
        arguments (no file contents)."""
        if self.hang_log is None:
            return
        try:
            a = action.model_dump(mode="json")
            rec = {"ts": __import__("time").time(), "where": where, "seconds": round(seconds, 1), "rc": rc,
                   "command": a.get("command"), "path": a.get("path"), "view_range": a.get("view_range"),
                   "sizes": {k: len(str(v)) for k, v in a.items()
                             if k in ("file_text", "old_str", "new_str") and v is not None}}
            self.hang_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.hang_log, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    def start_server(self) -> bool:
        q = shlex.quote
        cmd = (f"mkdir -p {q(self.history_dir)} && rm -f {q(self.sock)} && "
               f"{q(self.python)} {q(self.helper)} --daemon {q(self.sock)} {q(self.history_dir + '/server.log')} "
               f"< /dev/null > /dev/null 2>&1; for i in $(seq 1200); do [ -S {q(self.sock)} ] && exit 0; sleep 0.1; done; "
               f"exit 1")
        try:
            r = self.bridge.exec(cmd, user=self.user, timeout=150, kind="fe_start")
            self.server_up = r.return_code == 0
        except Exception:
            self.server_up = False
        if not self.server_up:
            self.server_failures += 1
        return self.server_up

    def close(self) -> None:
        if self.server_up:
            try:
                self.bridge.exec(f"kill $(cat {shlex.quote(self.sock)}.pid) 2>/dev/null; rm -f {shlex.quote(self.sock)}",
                                 user="root", timeout=30, kind="fe")
            except Exception:
                pass
            self.server_up = False

    def payload(self, action: FileEditorAction) -> str:
        return json.dumps({"action": action.model_dump(mode="json"), "workspace_root": self.workspace_root,
                           "history_dir": self.history_dir})

    def __call__(self, action: FileEditorAction, conversation=None) -> FileEditorObservation:  # noqa: ARG002
        data = self.payload(action)
        enc = base64.b64encode(data.encode()).decode()
        remote_in = None
        if len(enc) <= INLINE_MAX:
            arg = ["--b64", enc]
        else:
            remote_in = f"{self.history_dir}/in-{uuid.uuid4().hex}.json"
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
                fh.write(data)
                local = fh.name
            try:
                self.bridge.upload_file(local, remote_in)
            finally:
                Path(local).unlink(missing_ok=True)
            self.bridge.exec(f"chmod 644 {shlex.quote(remote_in)}", user="root", kind="fe")
            arg = ["--file", remote_in]
        import time as _time
        t0 = _time.monotonic()
        try:
            r = None
            if self.server and self.server_failures < 2 and (self.server_up or self.start_server()):
                r = self._exec(shlex.join([self.python, self.helper, "--client", self.sock, *arg]), user=self.user,
                                     timeout=self.timeout, kind="fe")
                if r.return_code == 3:  # the server is gone (e.g. killed): once more after a restart, else one-shot
                    self.server_up = False
                    self.server_failures += 1
                    r = None
                    if self.server_failures < 2 and self.start_server():
                        r = self._exec(shlex.join([self.python, self.helper, "--client", self.sock, *arg]),
                                             user=self.user, timeout=self.timeout, kind="fe")
                if r is not None and r.return_code == 124:  # hpc-sandbox's timeout: the server is stuck on this action
                    self.log_hang(action, "server", _time.monotonic() - t0, r.return_code)
                    self.close()
                    self.server_failures += 1
                    r = None
            if r is None:
                r = self._exec(shlex.join([self.python, self.helper, *arg]), user=self.user, timeout=self.timeout,
                                     kind="fe_oneshot")
                if r.return_code == 124:
                    self.log_hang(action, "oneshot", _time.monotonic() - t0, r.return_code)
        finally:
            if remote_in:
                try:
                    self.bridge.exec(f"rm -f {shlex.quote(remote_in)}", user="root", kind="fe")
                except Exception:
                    pass
        if _time.monotonic() - t0 > self.slow_s:
            self.log_hang(action, "slow", _time.monotonic() - t0, r.return_code)
        out = r.stdout or ""
        i = out.rfind(MARK)
        if i < 0:
            err = (r.stderr or out or "").strip()[-2000:]
            return FileEditorObservation.from_text(
                text=f"ERROR: the file editor failed in the sandbox (exit {r.return_code}): {err}",
                command=action.command, is_error=True)
        return FileEditorObservation.model_validate_json(out[i + len(MARK):].strip())
