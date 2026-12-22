#!/usr/bin/env python3
"""OpenHands FileEditor actions in the sandbox (src/agents/remote_file_editor.py).

    PY oh_file_editor.py --b64 <base64 json> | --file <json path>        one action in this process (fallback)
    PY oh_file_editor.py --serve SOCK | --daemon SOCK LOG                                    a per-experiment server: imports OpenHands
                                                                          once, then serves actions over a unix socket
    PY oh_file_editor.py --client SOCK --b64 <data> | --file <path>       one action through the server (stdlib only:
                                                                          ~30 ms instead of ~4 s of OpenHands import)

Payload: {"action": FileEditorAction as JSON, "workspace_root": str, "history_dir": str}. The unchanged
FileEditorExecutor (same messages, same ToolError handling) runs with its undo history in history_dir; the server
keeps one executor per (workspace_root, history_dir), so its file cache / encoding state persists as in-process.
Prints the observation as JSON after the @@MSL_FE_OBS@@ mark. Client exit 3: no server (the host restarts it or falls
back to one-shot).
"""
import base64
import json
import os
import socket
import struct
import sys
from pathlib import Path

MARK = "@@MSL_FE_OBS@@"
# litellm (imported by openhands.sdk) fetches its model cost map from the internet at import unless told not to: in a
# sandbox or node without direct egress that import hangs for minutes. The file editor never needs it.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
_EX = {}


def run_action(p: dict) -> str:
    import logging
    logging.disable(logging.WARNING)
    from openhands.tools.file_editor.definition import FileEditorAction
    from openhands.tools.file_editor.impl import FileEditorExecutor
    from openhands.tools.file_editor.utils.history import FileHistoryManager

    key = (p["workspace_root"], p["history_dir"])
    ex = _EX.get(key)
    if ex is None:
        ex = FileEditorExecutor(workspace_root=p["workspace_root"])
        hd = Path(p["history_dir"])
        hd.mkdir(parents=True, exist_ok=True)
        ex.editor._history_manager = FileHistoryManager(max_history_per_file=10, history_dir=hd)
        _EX[key] = ex
    return ex(FileEditorAction.model_validate(p["action"])).model_dump_json()


def _send(conn, data: bytes):
    conn.sendall(struct.pack("!Q", len(data)) + data)


def _recv(conn) -> bytes:
    def exact(n):
        buf = b""
        while len(buf) < n:
            chunk = conn.recv(min(1 << 20, n - len(buf)))
            if not chunk:
                raise ConnectionError("closed")
            buf += chunk
        return buf
    (n,) = struct.unpack("!Q", exact(8))
    return exact(n)


def serve(sock: str) -> int:
    import traceback
    from openhands.tools.file_editor.impl import FileEditorExecutor  # noqa: F401  (import once, before listening)
    try:
        os.unlink(sock)
    except OSError:
        pass
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(sock + ".tmp")
    os.chmod(sock + ".tmp", 0o600)
    os.rename(sock + ".tmp", sock)  # the socket appears only once the server can answer
    s.listen(8)
    Path(sock + ".pid").write_text(str(os.getpid()))
    while True:
        conn, _ = s.accept()
        with conn:
            try:
                p = json.loads(_recv(conn))
                try:
                    out = {"obs": run_action(p)}
                except Exception:
                    out = {"error": traceback.format_exc()[-3000:]}
                _send(conn, json.dumps(out).encode())
            except Exception:
                pass


def payload(kind: str, val: str) -> str:
    return base64.b64decode(val).decode() if kind == "--b64" else Path(val).read_text()


def daemon(sock: str, log: str) -> int:
    """Detach completely (double fork, new session, every inherited descriptor closed: an exec that waits for its
    pipes to close must not wait for the server), then serve."""
    if os.fork():
        return 0
    os.setsid()
    if os.fork():
        os._exit(0)
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    nul = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nul, 0)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.closerange(3, 65536)
    sys.stdout = os.fdopen(1, "w", buffering=1)
    sys.stderr = os.fdopen(2, "w", buffering=1)
    try:
        serve(sock)
    finally:
        os._exit(0)


def main(argv):
    if len(argv) == 3 and argv[1] == "--serve":
        return serve(argv[2])
    if len(argv) == 4 and argv[1] == "--daemon":
        return daemon(argv[2], argv[3])
    if len(argv) == 5 and argv[1] == "--client" and argv[3] in ("--b64", "--file"):
        data = payload(argv[3], argv[4]).encode()
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            c.connect(argv[2])
        except OSError as e:
            print(f"no file-editor server at {argv[2]}: {e}", file=sys.stderr)
            return 3
        with c:
            _send(c, data)
            out = json.loads(_recv(c))
        if "error" in out:
            sys.stderr.write(out["error"])
            return 1
        sys.stdout.write(MARK + out["obs"] + "\n")
        return 0
    if len(argv) == 3 and argv[1] in ("--b64", "--file"):
        sys.stdout.write(MARK + run_action(json.loads(payload(argv[1], argv[2]))) + "\n")
        sys.stdout.flush()
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
