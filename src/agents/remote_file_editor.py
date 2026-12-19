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
                 python: str = PY, helper: str = HELPER, timeout: float = 180.0):
        self.bridge, self.workspace_root, self.history_dir, self.user = bridge, workspace_root, history_dir, user
        self.python, self.helper, self.timeout = python, helper, timeout

    def payload(self, action: FileEditorAction) -> str:
        return json.dumps({"action": action.model_dump(mode="json"), "workspace_root": self.workspace_root,
                           "history_dir": self.history_dir})

    def __call__(self, action: FileEditorAction, conversation=None) -> FileEditorObservation:  # noqa: ARG002
        data = self.payload(action)
        enc = base64.b64encode(data.encode()).decode()
        remote_in = None
        if len(enc) <= INLINE_MAX:
            cmd = shlex.join([self.python, self.helper, "--b64", enc])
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
            cmd = shlex.join([self.python, self.helper, "--file", remote_in])
        try:
            r = self.bridge.exec(cmd, user=self.user, timeout=self.timeout, kind="fe")
        finally:
            if remote_in:
                try:
                    self.bridge.exec(f"rm -f {shlex.quote(remote_in)}", user="root", kind="fe")
                except Exception:
                    pass
        out = r.stdout or ""
        i = out.rfind(MARK)
        if i < 0:
            err = (r.stderr or out or "").strip()[-2000:]
            return FileEditorObservation.from_text(
                text=f"ERROR: the file editor failed in the sandbox (exit {r.return_code}): {err}",
                command=action.command, is_error=True)
        return FileEditorObservation.model_validate_json(out[i + len(MARK):].strip())
