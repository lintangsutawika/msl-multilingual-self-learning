"""Stage 0 (docs/agents/EXTERNAL_LAB_AGENT.md §13) fixtures: a local fake Harbor environment whose exec runs shell
commands on this machine with a SANDBOX environment of its own (never this process's), driven from an asyncio loop in
a background thread, as Harbor's is. Needs the external agent's venv (openhands-sdk/tools 1.62.0) and tmux."""
import asyncio
import os
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# compute nodes have no tmux: a copy of the login node's (~/msl-ext-venv/tmux/bin/tmux, a wrapper setting its libs)
TMUX_DIR = os.path.expanduser("~/msl-ext-venv/tmux/bin")
SANDBOX_ENV = {"PATH": f"{TMUX_DIR}:/usr/local/bin:/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"), "LANG": "C.UTF-8",
               "SANDBOX_MARK": "in-the-sandbox", "TERM": "xterm"}


class FakeEnv:
    """Harbor-environment stand-in: exec = /bin/bash -c in the SANDBOX_ENV (+ env), uploads = copies."""

    def __init__(self, base_env=None):
        self.base_env = dict(base_env or SANDBOX_ENV)
        self.calls = []
        self.default_user = None

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.calls.append(command)
        e = {**self.base_env, **(env or {})}
        p = await asyncio.create_subprocess_exec("/bin/bash", "-c", command, cwd=cwd, env=e,
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(p.communicate(), timeout_sec)
        except asyncio.TimeoutError:
            p.kill()
            out, err = await p.communicate()
            return SimpleNamespace(stdout=out.decode(errors="replace"), stderr=err.decode(errors="replace"),
                                   return_code=124)
        return SimpleNamespace(stdout=out.decode(errors="replace"), stderr=err.decode(errors="replace"),
                               return_code=p.returncode)

    async def upload_file(self, source_path, target_path):
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source_path, target_path)

    async def upload_dir(self, source_dir, target_dir):
        shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)

    async def download_dir(self, source_dir, target_dir):
        shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)

    async def download_file(self, source_path, target_path):
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source_path, target_path)


@pytest.fixture
def loop_thread():
    loop = asyncio.new_event_loop()
    th = threading.Thread(target=loop.run_forever, daemon=True)
    th.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    th.join(5)


@pytest.fixture
def bridge(loop_thread):
    from src.agents.bridge import Bridge
    env = FakeEnv()
    b = Bridge(env, loop_thread, default_timeout=120)
    b.fake = env
    yield b
    b.close()


@pytest.fixture
def sock():
    p = f"/tmp/msltx-{uuid.uuid4().hex[:10]}.sock"
    yield p
    subprocess.run(["tmux", "-S", p, "kill-server"], capture_output=True, env=SANDBOX_ENV)
    Path(p).unlink(missing_ok=True)


def need_tmux():
    if not shutil.which("tmux", path=SANDBOX_ENV["PATH"]):
        pytest.skip("no tmux on this node")
