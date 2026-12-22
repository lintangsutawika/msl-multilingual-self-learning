"""Stage 0(d): the file-editor helper (src/agents/sandbox/oh_file_editor.py via remote_file_editor) gives the SAME
observations as OpenHands' in-process FileEditorExecutor, action for action, including undo across separate helper
processes (history on disk) and a payload too big for one argv string (uploaded first)."""
import sys
from pathlib import Path

import pytest

from conftest import REPO


def actions(root):
    from openhands.tools.file_editor.definition import FileEditorAction as A
    f = f"{root}/a.py"
    big = "x = 1\n" * 30000                                       # ~180 kB: uploaded, not inline
    return [A(command="create", path=f, file_text="print('hi')\nvalue = 1\n"),
            A(command="view", path=f),
            A(command="str_replace", path=f, old_str="value = 1", new_str="value = 2"),
            A(command="insert", path=f, insert_line=1, new_str="# inserted"),
            A(command="view", path=f, view_range=[1, 2]),
            A(command="undo_edit", path=f),
            A(command="view", path=f),
            A(command="str_replace", path=f, old_str="nothing like this", new_str="y"),   # error
            A(command="view", path=str(root)),
            A(command="create", path=f"{root}/big.py", file_text=big),
            A(command="view", path=f"{root}/big.py", view_range=[29999, 30000]),
            A(command="create", path=f, file_text="again"),                               # error: exists
            ]


@pytest.mark.parametrize("server", [True, False])
def test_remote_equals_local(bridge, tmp_path, server):
    from openhands.tools.file_editor.impl import FileEditorExecutor
    from src.agents.remote_file_editor import RemoteFileEditorExecutor
    local_root, remote_root = tmp_path / "L", tmp_path / "R"
    local_root.mkdir()
    remote_root.mkdir()
    local = FileEditorExecutor(workspace_root=str(local_root))
    import uuid
    hist = Path(f"/tmp/fehist-{uuid.uuid4().hex[:8]}")           # a unix socket path must stay < 108 bytes
    remote = RemoteFileEditorExecutor(bridge, str(remote_root), str(hist), user=None,
                                      python=sys.executable, helper=str(REPO / "src/agents/sandbox/oh_file_editor.py"),
                                      server=server)
    for la, ra in zip(actions(local_root), actions(remote_root)):
        lo, ro = local(la), remote(ra)
        norm = lambda o, r: o.text.replace(str(r), "<ROOT>")
        assert norm(lo, local_root) == norm(ro, remote_root), la.command
        assert lo.is_error == ro.is_error and lo.command == ro.command
        assert lo.prev_exist == ro.prev_exist
    assert (remote_root / "a.py").read_text() == (local_root / "a.py").read_text()
    assert (remote_root / "big.py").read_text() == (local_root / "big.py").read_text()
    assert any("--file" in c for c in bridge.fake.calls)              # the big create went through an upload
    kinds = bridge.stats.summary()["kinds"]
    if server:
        log = (hist / "server.log").read_text() if (hist / "server.log").exists() else ""
        dbg = (remote.server_failures, [c[:160] for c in bridge.fake.calls if "--client" in c or "--serve" in c][:30], log[-2000:])
        assert kinds["fe_start"]["n"] == 1 and "fe_oneshot" not in kinds and remote.server_up, dbg
        assert kinds["fe"]["p50_ms"] < 1000, kinds["fe"]                 # vs ~4 s with the one-shot helper
        import subprocess
        subprocess.run(["kill", (hist / "fe.sock.pid").read_text()])   # killed: restarted once
        import time
        time.sleep(0.5)
        o = remote(actions(remote_root)[1])
        assert "hi" in o.text and kinds is not None and bridge.stats.summary()["kinds"]["fe_start"]["n"] == 2
        remote.close()
    else:
        assert kinds["fe_oneshot"]["n"] >= len(actions(remote_root))


def test_server_timeout_logged_and_retried_one_shot(bridge, tmp_path, monkeypatch):
    """An action whose server call times out (hpc-sandbox's 124) is logged (command, path, argument sizes; no
    contents), the server is restarted, and the action is run once more by the one-shot helper."""
    import json
    import uuid
    from openhands.tools.file_editor.definition import FileEditorAction as A
    from src.agents.remote_file_editor import RemoteFileEditorExecutor
    root = tmp_path / "R"
    root.mkdir()
    hist = Path(f"/tmp/fehist-{uuid.uuid4().hex[:8]}")
    log = tmp_path / "fe_slow.jsonl"
    ex = RemoteFileEditorExecutor(bridge, str(root), str(hist), python=sys.executable,
                                  helper=str(REPO / "src/agents/sandbox/oh_file_editor.py"), hang_log=log)
    real = ex._exec
    seen = []

    def fake(cmd, **kw):
        seen.append(kw.get("kind"))
        if "--client" in cmd and seen.count("fe") == 1:
            from types import SimpleNamespace
            return SimpleNamespace(return_code=124, stdout="", stderr="hpc-sandbox: command timed out after 1200 s")
        return real(cmd, **kw)
    monkeypatch.setattr(ex, "_exec", fake)
    o = ex(A(command="create", path=f"{root}/x.py", file_text="secret-contents\n" * 10))
    assert not o.is_error and (root / "x.py").is_file()
    assert seen[:2] == ["fe", "fe_oneshot"]
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec["where"] == "server" and rec["command"] == "create" and rec["sizes"] == {"file_text": 160}
    assert "secret-contents" not in log.read_text()
    o = ex(A(command="view", path=f"{root}/x.py"))           # the server is restarted for the next action
    assert not o.is_error and seen[-1] == "fe" and ex.server_up
    ex.close()
