"""src/infra/pool + launch: MSL's own pool code (moved from the vendored harnessforge copy, now deleted; docs/port/infra-ownership.md S1)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.infra import contracts  # noqa: E402
from src.infra.launch import LocalLauncher, PBSLauncher, make_launcher  # noqa: E402
from src.infra.pool import SGLangPool, from_config  # noqa: E402
from src.infra.pool.state import PoolDir  # noqa: E402

SPEC = {"pool_id": "msl-test-infra", "sif": "/x/miles.sif", "binds": ["/groups"], "python": "python3",
        "policy": {"id": "0", "path": "/x/base", "base_model": "Qwen/Qwen3.5-9B"},
        "spec": {"nodes": 2, "gpus_per_node": 8, "tp": 1,
                 "launcher": {"kind": "pbs", "queue": "Q", "account": "A", "resource_type": "rt_HF"}}}


def test_no_harnessforge_imported():
    code = ("import sys; sys.path.insert(0, %r); import src.infra.pool, src.infra.pool.agent, src.infra.launch, "
            "src.infra.pool.summary; bad = [m for m in sys.modules if m.split('.')[0] == 'harnessforge']; "
            "print(bad); sys.exit(1 if bad else 0)" % str(REPO))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_contracts_trimmed():
    for name in ("PolicyRef", "PoolSpec", "ModelPool", "JobSpec", "JobState", "JobStatus", "Launcher"):
        assert hasattr(contracts, name)
    for name in ("Candidate", "EvalRequest", "EvalRun", "EvalBackend", "TrialRecord"):
        assert not hasattr(contracts, name)


def test_launchers():
    assert isinstance(make_launcher("pbs"), PBSLauncher)
    assert isinstance(make_launcher("local"), LocalLauncher)
    with pytest.raises(ValueError):
        make_launcher("slurm")


def test_node_job_runs_msl_agent(tmp_path):
    p = from_config({**SPEC, "state_root": str(tmp_path)})
    job = p.node_job(1)
    cmd = list(job.command)
    assert cmd[:3] == [cmd[0], "exec", "--nv"] and "/x/miles.sif" in cmd
    i = cmd.index("-m")
    assert cmd[i + 1] == "src.infra.pool.agent" and cmd[i + 2:] == ["--pool-dir", str(p.dir.dir), "--node", "1"]
    assert job.env["PYTHONPATH"] == str(REPO)
    assert job.options["resource_type"] == "rt_HF" and job.gpus == 8


def test_msl_build_config_points_container_at_repo(tmp_path):
    sys.path.insert(0, str(REPO / "src" / "pool"))
    import msl_pool
    cfg = msl_pool.build_config({**SPEC, "state_root": str(tmp_path), "msl": {"single_key": True}})
    assert cfg["job_env"]["APPTAINERENV_PYTHONPATH"] == str(REPO)
    assert cfg["job_env"]["SINGULARITYENV_PYTHONPATH"] == str(REPO)
    assert "msl" not in cfg and cfg["engine_cmd"][1].endswith("src/pool/keyed_launch.py")


def test_reads_pool_dir_written_by_the_vendored_code(tmp_path):
    """A pool started by the old (harnessforge) controller stays controllable: same pool.json / nodes/<i>.json."""
    d = PoolDir(tmp_path, "msl-old")
    d.dir.mkdir(parents=True)
    (d.dir / "nodes").mkdir()
    old = {"pool_id": "msl-old", "spec": {**SPEC["spec"], "engine": "sglang", "served_name": "policy",
                                          "max_context": None, "engine_args": {}},
           "sif": "/x/miles.sif", "policy": {"id": "3", "path": "/x/hf/step_2", "base_model": "Qwen/Qwen3.5-9B"},
           "engine_cmd": None, "router_cmd": None, "router_args": {}, "engine_env": {}, "advertise": "auto",
           "startup_timeout": 1800, "engine_port": 31000, "router_port": 30000,
           "options": {"binds": ["/groups"], "python": "python3", "job_env": {}, "container_bin": None},
           "status": "ready", "jobs": {"0": "1.pbs1"}, "history": [], "created_at": 0.0,
           "lent": {"0": {"to": "run-a", "forward": True, "policy_file": "/r/engine_restart_policy.json"}}}
    (d.dir / "pool.json").write_text(json.dumps(old))
    (d.dir / "nodes" / "0.json").write_text(json.dumps({"index": 0, "host": "h", "features": ["lend"], "t": 1e18,
                                                       "engines": [{"url": "http://h:31000", "alive": True,
                                                                    "ready": True}]}))
    p = SGLangPool.attach("msl-old", tmp_path)
    assert p.policy().id == "3" and p.lent() == {0: old["lent"]["0"]}
    assert p.dir.node(0)["features"] == ["lend"]
