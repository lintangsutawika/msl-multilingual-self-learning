#!/usr/bin/env python3
"""One OpenHands FileEditor action in the sandbox (src/agents/remote_file_editor.py).

    /opt/openhands-sdk-venv/bin/python oh_file_editor.py --b64 <base64 json> | --file <json path>

Payload: {"action": FileEditorAction as JSON, "workspace_root": str, "history_dir": str}. Runs the unchanged
FileEditorExecutor (same messages, same ToolError handling) with its undo history in history_dir, and prints the
observation as JSON after the @@MSL_FE_OBS@@ mark (anything the editor logs goes before it or to stderr).
"""
import base64
import json
import logging
import sys
from pathlib import Path

MARK = "@@MSL_FE_OBS@@"


def main(argv):
    if len(argv) != 3 or argv[1] not in ("--b64", "--file"):
        print("usage: oh_file_editor.py --b64 DATA | --file PATH", file=sys.stderr)
        return 2
    raw = base64.b64decode(argv[2]).decode() if argv[1] == "--b64" else Path(argv[2]).read_text()
    p = json.loads(raw)
    logging.disable(logging.WARNING)
    from openhands.tools.file_editor.definition import FileEditorAction
    from openhands.tools.file_editor.impl import FileEditorExecutor
    from openhands.tools.file_editor.utils.history import FileHistoryManager

    ex = FileEditorExecutor(workspace_root=p["workspace_root"])
    hd = Path(p["history_dir"])
    hd.mkdir(parents=True, exist_ok=True)
    ex.editor._history_manager = FileHistoryManager(max_history_per_file=10, history_dir=hd)
    obs = ex(FileEditorAction.model_validate(p["action"]))
    sys.stdout.write(MARK + obs.model_dump_json() + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
