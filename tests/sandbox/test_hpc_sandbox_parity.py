"""Docker-parity fixes in src/sandbox/hpc_sandbox_env.py (science-rl tbs tasks: separate verifier, unprivileged agent
user). No sandbox is started: the environment's root exec, uploads and sandbox exec are recorded fakes."""
import asyncio
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.sandbox import hpc_sandbox_env as hse
from src.sandbox.hpc_sandbox_env import (DockerfileInfo, HpcSandboxEnvironment, Step, copy_chown, logs_setup_command,
                                         ownership_only, prepared_signature)


def R(code=0, out="", err=""):
    return SimpleNamespace(exit_code=code, stdout=out, stderr=err, timed_out=False)


def make_env(tmp_path, dockerfile: str, workdir=None, stat_out=None):
    """An HpcSandboxEnvironment without __init__ (no harbor trial): root commands and uploads are recorded."""
    d = tmp_path / "environment"
    d.mkdir(exist_ok=True)
    (d / "Dockerfile").write_text(dockerfile)
    env = object.__new__(HpcSandboxEnvironment)
    env.environment_dir = d
    env.task_env_config = SimpleNamespace(docker_image=None, workdir=workdir)
    env._dockerfile = DockerfileInfo(d / "Dockerfile")
    env._dockerfile_steps = "run"
    env._mounts = []
    env._infra = None
    env._url_rewrites = []
    env._exec_timeout_s = 60.0
    env.calls = []

    async def root_exec(command, *, cwd=None, env=None, timeout_s=None):
        env_.calls.append(("root", command, cwd))
        if command.startswith("stat ") and stat_out is not None:
            return R(0, stat_out)
        return R(1) if command.startswith("stat ") else R()

    async def upload_dir(src, dst):
        env_.calls.append(("upload_dir", str(src), dst))

    async def upload_file(src, dst):
        env_.calls.append(("upload_file", str(src), dst))

    env_ = env
    env._root_exec = root_exec
    env.upload_dir = upload_dir
    env.upload_file = upload_file
    return env


def roots(env):
    return [c[1] for c in env.calls if c[0] == "root"]


TBS = """FROM python:3.11-slim
RUN pip install numpy==1.26.4
RUN mkdir /work && chown 65534:65534 /work
COPY --chown=65534:65534 data/ /work/
WORKDIR /work
"""


# --- fix 1: mkdir of the final WORKDIR before its WORKDIR line is idempotent -------------------------------------

def test_replay_mkdir_of_workdir_is_idempotent(tmp_path):
    env = make_env(tmp_path, "FROM x\nRUN mkdir /work && chown 65534:65534 /work\nWORKDIR /work\n")
    asyncio.run(env._replay_steps(env._dockerfile.steps))
    assert "mkdir -p /work && chown 65534:65534 /work" in roots(env)


def test_replay_mkdir_rewrite_only_touches_the_workdir(tmp_path):
    env = make_env(tmp_path, "FROM x\nRUN mkdir /workspace /data && mkdir -p /work/a && mkdir /work\nWORKDIR /work\n")
    asyncio.run(env._replay_steps(env._dockerfile.steps))
    # /workspace and /data keep Docker's semantics (they must not exist); /work/a already had -p
    assert "mkdir /workspace /data && mkdir -p /work/a && mkdir -p /work" in roots(env)


def test_replay_mkdir_rewrite_follows_task_workdir(tmp_path):
    env = make_env(tmp_path, "FROM x\nRUN mkdir /app && mkdir /work\nWORKDIR /work\n", workdir="/app")
    asyncio.run(env._replay_steps(env._dockerfile.steps))
    assert "mkdir -p /app && mkdir /work" in roots(env)


# --- fix 3: a numeric task user is a uid --------------------------------------------------------------------------

@pytest.mark.parametrize("user,expect", [
    ("65534", "su $(getent passwd 65534 | cut -d: -f1) -s /bin/bash -c"),
    (65534, "su $(getent passwd 65534 | cut -d: -f1) -s /bin/bash -c"),
    ("agent", "su agent -s /bin/bash -c"),
])
def test_exec_numeric_user_is_a_uid(tmp_path, user, expect):
    env = make_env(tmp_path, "FROM x\n")
    seen = []

    async def sb_exec(argv, timeout_s=None, env=None, cwd=None):
        seen.append(argv[-1])
        return R(0, "ok")

    env._sandbox = SimpleNamespace(exec=sb_exec)
    env._resolve_user = lambda u: u
    env._merge_env = lambda e: e
    r = asyncio.run(env.exec("id -u", user=user))
    assert r.return_code == 0
    assert seen[0].startswith(expect), seen[0]
    assert "su '65534'" not in seen[0]


@pytest.mark.parametrize("user", [None, "root", "0", 0])
def test_exec_root_user_runs_directly(tmp_path, user):
    env = make_env(tmp_path, "FROM x\n")
    seen = []

    async def sb_exec(argv, timeout_s=None, env=None, cwd=None):
        seen.append(argv[-1])
        return R()

    env._sandbox = SimpleNamespace(exec=sb_exec)
    env._resolve_user = lambda u: u
    env._merge_env = lambda e: e
    asyncio.run(env.exec("id -u", user=user))
    assert seen == ["id -u"]


# --- fix 4a: baked mkdir/chown/chmod-only steps are replayed on a prepared image ----------------------------------

@pytest.mark.parametrize("cmd,ok", [
    ("mkdir /work && chown 65534:65534 /work", True),
    ("mkdir -p /a; chmod 700 /a", True),
    ('["chown", "1:1", "/x"]', True),
    ("pip install numpy", False),
    ("mkdir /a && pip install x", False),
    ("chown 1 /a && rm -rf /", False),
])
def test_ownership_only(cmd, ok):
    assert ownership_only(Step("RUN", cmd, None, {})) is ok


def test_ownership_only_rejects_non_run():
    assert not ownership_only(Step("COPY", "mkdir /a", None, {}))


def test_prepared_image_replays_baked_ownership_steps(tmp_path, monkeypatch):
    env = make_env(tmp_path, TBS)
    sig, n = prepared_signature(env._dockerfile.steps, env._dockerfile.image)
    assert n == 2  # both leading RUNs are baked into the prepared SIF
    prep = tmp_path / "prepared"
    prep.mkdir()
    (prep / f"{sig}.sif").write_bytes(b"")
    monkeypatch.setenv("HPCSB_PREPARED_DIR", str(prep))
    steps = env._pending_steps()
    assert [(s.ins, s.args) for s in steps] == [
        ("RUN", "mkdir -p /work && chown 65534:65534 /work"),  # baked, owner-only: replayed with -p
        ("COPY", "--chown=65534:65534 data/ /work/"),  # not baked
    ]


def test_prepared_image_without_ownership_steps_is_unchanged(tmp_path, monkeypatch):
    env = make_env(tmp_path, "FROM python:3.11-slim\nRUN pip install x\nRUN apt-get install -y y\nCOPY a /a\n")
    (tmp_path / "environment" / "a").write_text("a")
    sig, n = prepared_signature(env._dockerfile.steps, env._dockerfile.image)
    prep = tmp_path / "prepared"
    prep.mkdir()
    (prep / f"{sig}.sif").write_bytes(b"")
    monkeypatch.setenv("HPCSB_PREPARED_DIR", str(prep))
    assert [(s.ins, s.args) for s in env._pending_steps()] == [("COPY", "a /a")]


def test_unprepared_image_replays_all_steps(tmp_path, monkeypatch):
    monkeypatch.delenv("HPCSB_PREPARED_DIR", raising=False)
    env = make_env(tmp_path, TBS)
    assert len(env._pending_steps()) == 3


# --- fix 4b: a directory COPY keeps an existing dst's owner and mode -----------------------------------------------

def test_dir_copy_restores_existing_dst_owner_and_mode(tmp_path):
    env = make_env(tmp_path, "FROM x\nCOPY data/ /work/\nWORKDIR /work\n", stat_out="65534:65534 755\n")
    (tmp_path / "environment" / "data").mkdir()
    (tmp_path / "environment" / "data" / "f.txt").write_text("x")
    asyncio.run(env._replay_steps(env._dockerfile.steps))
    kinds = [c[0] for c in env.calls]
    assert "upload_dir" in kinds
    after = env.calls[kinds.index("upload_dir") + 1:]
    assert ("root", "chown 65534:65534 /work/ && chmod 755 /work/", None) in after
    assert not any("chown -R" in c[1] for c in env.calls)  # no --chown: entries keep the upload's owner


def test_dir_copy_to_new_dst_leaves_owner_alone(tmp_path):
    env = make_env(tmp_path, "FROM x\nCOPY data/ /new/\n", stat_out=None)  # stat fails: dst did not exist
    (tmp_path / "environment" / "data").mkdir()
    (tmp_path / "environment" / "data" / "f.txt").write_text("x")
    asyncio.run(env._replay_steps(env._dockerfile.steps))
    assert not any(c[1].startswith("chown") for c in env.calls if c[0] == "root")


# --- fix 4c: COPY --chown is applied to the copied entries ---------------------------------------------------------

@pytest.mark.parametrize("args,owner", [
    ("--chown=65534:65534 a /b", "65534:65534"),
    ("--chown=agent a /b", "agent"),
    ("--chmod=644 a /b", None),
    ("a /b", None),
    ('["a", "/b"]', None),
])
def test_copy_chown(args, owner):
    assert copy_chown(args) == owner


def test_copy_chown_dir_applies_to_entries_not_dst(tmp_path):
    env = make_env(tmp_path, "FROM x\nCOPY --chown=65534:65534 data/ /work/\n", stat_out="0:0 755")
    d = tmp_path / "environment" / "data"
    d.mkdir()
    (d / "f.txt").write_text("x")
    (d / "sub").mkdir()
    asyncio.run(env._replay_steps(env._dockerfile.steps))
    chowns = [c.split() for c in roots(env) if c.startswith("chown -R")]
    assert len(chowns) == 1 and chowns[0][:3] == ["chown", "-R", "65534:65534"]
    assert sorted(chowns[0][3:]) == ["/work/f.txt", "/work/sub"]  # not /work/ itself


def test_copy_chown_file(tmp_path):
    env = make_env(tmp_path, "FROM x\nCOPY --chown=1000:1000 run.sh /opt/run.sh\n")
    (tmp_path / "environment" / "run.sh").write_text("echo")
    asyncio.run(env._replay_steps(env._dockerfile.steps))
    assert ("upload_file", str(tmp_path / "environment" / "run.sh"), "/opt/run.sh") in env.calls
    assert "chown -R 1000:1000 /opt/run.sh" in roots(env)


def test_copy_chown_failure_fails_the_step(tmp_path):
    env = make_env(tmp_path, "FROM x\nCOPY --chown=nosuch a /a\n")
    (tmp_path / "environment" / "a").write_text("a")

    async def root_exec(command, *, cwd=None, env=None, timeout_s=None):
        return R(1, err="chown: invalid user") if command.startswith("chown") else R()

    env._root_exec = root_exec
    with pytest.raises(RuntimeError, match="COPY --chown=nosuch failed"):
        asyncio.run(env._replay_steps(env._dockerfile.steps))


# --- fix 5: /logs stays 755, its subdirectories 1777 ---------------------------------------------------------------

def test_logs_setup_command_default_is_the_sandbox_path():
    assert logs_setup_command() == ("mkdir -p /logs/agent /logs/verifier /logs/artifacts && chmod 755 /logs && "
                                    "chmod 1777 /logs/agent /logs/verifier /logs/artifacts")


def test_logs_setup_command_modes(tmp_path):
    root = tmp_path / "logs"
    root.mkdir()
    os.chmod(root, 0o1777)  # what the old setup left
    subprocess.run(["/bin/sh", "-c", logs_setup_command(str(root))], check=True)
    assert stat.S_IMODE(root.stat().st_mode) == 0o755
    for sub in ("agent", "verifier", "artifacts"):
        assert stat.S_IMODE((root / sub).stat().st_mode) == 0o1777


def test_start_uses_logs_setup_command():
    import inspect
    assert "logs_setup_command()" in inspect.getsource(hse.HpcSandboxEnvironment.start)
    assert "chmod 1777 /logs " not in inspect.getsource(hse.HpcSandboxEnvironment.start)
