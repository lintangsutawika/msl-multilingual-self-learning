"""MSL's sandbox-host fleet (src/infra/fleet, from harnessforge sandboxhost): host jobs run this repo's daemon, and
src.sandbox.fleet_client round-trips through a host serving a fake provider (no containers)."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "tests" / "infra" / "fixtures")):
    if p not in sys.path:
        sys.path.insert(0, p)

pytest.importorskip("platoon.sandbox.base")   # the daemon's pod provider is platoon's hpc-sandbox

import fake_sandboxhost as fake  # noqa: E402
from src.infra.contracts import JobState, JobStatus  # noqa: E402
from src.infra.fleet import fleet, wire  # noqa: E402
from src.infra.fleet.daemon import SandboxHost  # noqa: E402


def test_host_jobs_run_this_repos_daemon(tmp_path):
    spec_file = tmp_path / "fleet.json"
    spec_file.write_text(json.dumps({"fleet_id": "f1", "state_root": str(tmp_path / "state"), "hosts": 2,
                                     "python": "/venv/bin/python", "harnessforge_src": "/legacy/ignored",
                                     "launcher": {"kind": "pbs", "queue": "Q", "account": "A",
                                                  "resource_type": "rt_HC", "walltime": "12:00:00"}}))
    spec = fleet.load_spec(spec_file)
    job = fleet.host_job(spec, fleet.FleetDir(tmp_path / "state" / "f1"), 1)
    assert job.command[:3] == ["/venv/bin/python", "-m", "src.infra.fleet"]
    assert job.env["PYTHONPATH"] == str(REPO) and job.options["resource_type"] == "rt_HC"

    class FakeLauncher:
        submitted: list = []

        def submit(self, s):
            self.submitted.append(s)
            return f"{len(self.submitted)}.pbs"

        def status(self, j):
            return JobStatus(JobState.RUNNING)

    launcher = FakeLauncher()
    cfg = fleet.start(spec, launcher=launcher, wait=False, log=lambda *_: None)
    assert cfg["jobs"] == {"0": "1.pbs", "1": "2.pbs"}
    fleet.start(spec, launcher=launcher, wait=False, log=lambda *_: None)   # running jobs are not resubmitted
    assert len(launcher.submitted) == 2


def test_fleet_client_round_trip_through_a_host(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_SANDBOXHOST_SHARED_ROOTS", str(tmp_path))
    from src.sandbox import fleet_client as FC
    fd = fleet.FleetDir(tmp_path / "state" / "t")
    fd.dir.mkdir(parents=True)
    wire.new_token(fd.token_file)
    fleet.write_json(fd.fleet_file, {"fleet_id": "t", "spec": {"fleet_id": "t"}, "jobs": {"0": "j0"}})

    class Running:
        def status(self, j):
            return JobStatus(JobState.RUNNING)
    spec_file = tmp_path / "fleet.json"
    spec_file.write_text(json.dumps({"fleet_id": "t", "state_root": str(tmp_path / "state"), "hosts": 1}))

    async def go():
        host = SandboxHost(token=wire.read_token(fd.token_file), slots=2, scratch=tmp_path / "h0", name="t/0",
                           provider_factory=fake.FakeProvider, status_file=fd.host_file(0),
                           provider_options={"base": str(tmp_path / "boxes")}, info={"index": 0, "job_id": "j0"})
        await host.start_server("127.0.0.1", 0)
        host._write_status("ready")
        try:
            # the controller's ping (src.infra.fleet.rpc) sees the host
            st = await asyncio.to_thread(fleet.status, fd, launcher=Running())
            assert [h["ping"] for h in st["hosts"]] == ["ok"], st
            client = FC.FleetClient(str(spec_file))
            sb = await client.start({"image": "docker://ubuntu:22.04", "network": "host"}, {"fakeroot": True})
            r = await sb.exec("echo hi; echo err >&2; exit 3")
            assert (r.exit_code, r.stdout, r.stderr) == (3, "hi\n", "err\n")
            r = await sb.exec(["cat"], stdin=b"from stdin")
            assert r.stdout == "from stdin"
            f = tmp_path / "a.txt"
            f.write_text("A")
            await sb.upload(f, "/work/a.txt")
            await sb.download("/work/a.txt", tmp_path / "back.txt")
            assert (tmp_path / "back.txt").read_text() == "A"
            await sb.stop()
        finally:
            await host.shutdown()
    asyncio.run(go())
