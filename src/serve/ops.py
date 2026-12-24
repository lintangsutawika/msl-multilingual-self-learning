"""The side effects of the launch, behind one class (tests substitute a fake): PBS (qsub / qstat / qdel), the pool
CLI (scripts/port/pool.sh -> src/pool/msl_pool.py, msl_lend.py), the fleet controller (harnessforge.sandboxhost), the
experience service's admin calls (src/experience/admin.py) and the files the PBS jobs write."""
from __future__ import annotations

import getpass
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from src.serve.config import REPO

PBS_BIN = "/opt/pbs/bin"


def _pbs(cmd: str) -> str:
    p = Path(PBS_BIN) / cmd
    return str(p) if p.exists() else cmd


class Ops:
    def __init__(self, log=print):
        self.log = log

    # --- time ---------------------------------------------------------------------------------------------------------
    def sleep(self, s: float) -> None:
        time.sleep(s)

    def now(self) -> float:
        return time.monotonic()

    # --- PBS ----------------------------------------------------------------------------------------------------------
    def qsub(self, args: list[str], env: dict | None = None) -> str:
        p = subprocess.run([_pbs("qsub"), *args], cwd=REPO, env=env, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"qsub {' '.join(args[-1:])}: {p.stderr.strip() or p.stdout.strip()}")
        return p.stdout.strip().split(".")[0]

    def job_state(self, job: str) -> str | None:
        """PBS job_state (Q, R, H, E, F, ...); None = unknown to PBS; "?" = PBS unreachable (not an ending)."""
        if not job:
            return None
        p = subprocess.run([_pbs("qstat"), "-x", "-f", job], capture_output=True, text=True)
        if p.returncode == 0:
            m = re.search(r"job_state = (\w)", p.stdout)
            return m.group(1) if m else "?"
        return None if "unknown job id" in (p.stdout + p.stderr).lower() else "?"

    def qdel(self, job: str) -> bool:
        return bool(job) and subprocess.run([_pbs("qdel"), job], capture_output=True).returncode == 0

    def user_jobs(self) -> dict[str, str]:
        """{job id: job name} of this user's live jobs (for leftover cleanup by run name)."""
        p = subprocess.run([_pbs("qstat"), "-u", getpass.getuser()], capture_output=True, text=True)
        ids = [ln.split(".")[0] for ln in p.stdout.splitlines() if re.match(r"^\d+\.", ln)]
        if not ids:
            return {}
        p = subprocess.run([_pbs("qstat"), "-f", *ids], capture_output=True, text=True)
        out, cur = {}, None
        for ln in p.stdout.splitlines():
            m = re.match(r"Job Id: (\d+)", ln)
            if m:
                cur = m.group(1)
            m = re.match(r"\s+Job_Name = (\S+)", ln)
            if m and cur:
                out[cur] = m.group(1)
        return out

    # --- pool ---------------------------------------------------------------------------------------------------------
    def pool(self, spec: str, *args: str, timeout: float | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(REPO / "scripts/port/pool.sh"), *args], cwd=REPO,
                              env={**os.environ, "POOL_SPEC": spec}, capture_output=True, text=True, timeout=timeout)

    def pool_wait(self, spec: str, timeout: float) -> bool:
        try:
            return self.pool(spec, "wait", timeout=timeout).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def pool_lent(self, spec: str) -> dict:
        p = self.pool(spec, "lent")
        return json.loads(p.stdout) if p.returncode == 0 and p.stdout.strip() else {"lent": {}}

    # --- fleet --------------------------------------------------------------------------------------------------------
    def fleet(self, spec: str, *args: str) -> subprocess.CompletedProcess:
        s = json.loads(Path(spec).read_text())
        py, src = os.path.expanduser(s["python"]), os.path.expanduser(s["harnessforge_src"])
        return subprocess.run([py, "-m", "harnessforge.sandboxhost", args[0], "--spec", spec, *args[1:]],
                              env={**os.environ, "PYTHONPATH": src}, capture_output=True, text=True)

    def fleet_ready_hosts(self, spec: str) -> int:
        p = self.fleet(spec, "status", "--json")
        try:
            d = json.loads(p.stdout)
        except ValueError:
            return 0
        hosts = d.get("hosts", d) if isinstance(d, dict) else d
        hosts = hosts.values() if isinstance(hosts, dict) else hosts
        return sum(1 for h in hosts if isinstance(h, dict) and h.get("status") == "ready")

    # --- experience service -------------------------------------------------------------------------------------------
    def exp_url(self, store: str, timeout: float) -> str | None:
        from src.experience import admin
        return admin.wait_url(Path(store), timeout)

    def exp_create(self, store: str, run: str, cfg: dict) -> str:
        from src.experience import admin
        return str(admin.create_run(Path(store), run, cfg))

    def exp_metrics(self, store: str, run: str, out: Path) -> bool:
        from src.experience import admin
        return admin.main(["metrics", "--store", store, "--run", run, "--out", str(out)]) == 0

    # --- harness prerequisites ----------------------------------------------------------------------------------------
    def ext_imports(self, venv: str) -> str:
        """'' when the external agent's venv imports harbor + the OpenHands SDK + litellm, else the error."""
        py = Path(venv) / "bin" / "python"
        if not os.access(py, os.X_OK):
            return f"{py} missing"
        p = subprocess.run([str(py), "-c", "import harbor, openhands.sdk, litellm"], capture_output=True, text=True,
                           timeout=600)
        return "" if p.returncode == 0 else (p.stderr.strip().splitlines() or ["import failed"])[-1]

    # --- files --------------------------------------------------------------------------------------------------------
    def read_json(self, path: Path) -> dict | None:
        try:
            return json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return None

    def touch(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).touch()

    def remove(self, *paths: Path) -> None:
        for p in paths:
            try:
                Path(p).unlink()
            except FileNotFoundError:
                pass

    def spawn_autostop(self, env: dict, logfile: Path) -> None:
        with open(logfile, "a") as f:
            subprocess.Popen([env.get("SERVE_PYTHON") or sys.executable, "-m", "src.serve", "_autostop"], cwd=REPO,
                             env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
