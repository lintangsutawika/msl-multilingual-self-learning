"""TrainerEngineJob: the trainer engine (miles-tinker's Tinker server) as one 1-node PBS job, attached to engines MSL
lent (from harnessforge.train.gateway.run_gateway_job, external mode; no driver, no lend/unlend: MSL lends before
and unlends after, scripts/port/backend.pbs).

Inside the job (host python, stdlib only):

    python -m src.infra.trainer_job run --run-dir <trainer run>/backend

  1. starts the head container (`python3 -m src.infra.trainer_job.container inner-head`: Ray head + serve_tinker);
  2. waits for GET /api/v1/healthz, then 30 s and the warmup check (serve_tinker answers before its first weight
     sync), writes gateway.json {status ready, url, ...};
  3. tears down on <run>/STOP, SIGTERM, or when the server dies; gateway.json status stopped.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from .container import container_argv, tinker_port, weight_sync
from .run import TrainerRun

HEALTH = "/api/v1/healthz"
WARMUP_FAILED = "backend warmup failed"


def _log(path: Path, msg: str) -> None:
    line = f"[trainer-engine {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


def write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def node_ip_ifname() -> tuple[str, str]:
    """This node's 10.0.x.y address and interface (ABCI compute network)."""
    try:
        out = subprocess.run(["ip", "-o", "-4", "addr", "show"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) > 3 and parts[3].startswith("10.0."):
                return parts[3].split("/")[0], parts[1]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return socket.gethostbyname(socket.gethostname()), ""


def node_local_dir(min_free_gb: float = 40.0) -> str:
    """Node-local scratch: $PBS_LOCALDIR, else /local/<jobid>, else the roomiest of $TMPDIR and /tmp/<user>-<job>."""
    job = os.environ.get("PBS_JOBID", "local")
    for c in (os.environ.get("PBS_LOCALDIR", ""), f"/local/{job}"):
        if c and os.path.isdir(c) and os.access(c, os.W_OK):
            return c
    best, free = f"/tmp/{os.environ.get('USER', 'u')}-{job}", -1.0
    for c in (os.environ.get("TMPDIR", ""), best):
        if not c:
            continue
        try:
            os.makedirs(c, exist_ok=True)
            f = shutil.disk_usage(c).free / 2**30
        except OSError:
            continue
        if f > free:
            best, free = c, f
    if free < min_free_gb:
        print(f"WARNING: node-local dir {best} has only {free:.0f} GB free", flush=True)
    return best


def warmup_failed(head_log: Path) -> str | None:
    """serve_tinker answers /healthz even when its warmup (first weight sync) failed; the head log says so."""
    try:
        with open(head_log, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - (8 << 20)))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    i = tail.rfind(WARMUP_FAILED)
    return tail[i:i + 300].splitlines()[0] if i >= 0 else None


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + HEALTH, timeout=10) as r:
            return r.status == 200
    except Exception:
        return False


def collect_ray_logs(ray_tmp: Path, dest: Path, max_bytes: int = 50 << 20) -> None:
    try:
        logs = sorted(ray_tmp.glob("session_*/logs"))
        if not logs:
            return
        dest.mkdir(parents=True, exist_ok=True)
        for f in logs[-1].iterdir():
            if f.is_file() and f.suffix in (".err", ".out", ".log") and 0 < f.stat().st_size <= max_bytes:
                shutil.copy2(f, dest / f.name)
    except OSError:
        pass


def run_job(run_dir: str | Path, *, health_timeout: float = 3600, settle_s: float = 30.0) -> int:
    run = TrainerRun.load(Path(run_dir) / "run.json")
    P = run.paths
    P.logs.mkdir(parents=True, exist_ok=True)
    log = P.logs / "gateway.log"
    job_id = os.environ.get("PBS_JOBID", "local")
    node_local = node_local_dir()
    os.makedirs(f"{node_local}/tmp", exist_ok=True)
    ip, ifname = node_ip_ifname()
    host = socket.gethostname()
    port = tinker_port(run, job_id)
    url = f"http://{ip}:{port}"
    P.secrets.mkdir(mode=0o700, parents=True, exist_ok=True)
    tok = P.secrets / "ray_token"
    if not tok.exists():
        fd = os.open(tok, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.write(fd, os.urandom(32).hex().encode())
        os.close(fd)
    if weight_sync(run) == "disk-delta":
        # miles wipes the delta dir at warmup (a new stream from the base): keep an earlier launch's stream aside
        if P.delta_dir.is_dir() and any(P.delta_dir.iterdir()):
            os.replace(P.delta_dir, P.delta_dir.with_name(f"delta.{time.strftime('%Y%m%d-%H%M%S')}"))
        P.delta_dir.mkdir(parents=True, exist_ok=True)
    P.tinker_root.mkdir(parents=True, exist_ok=True)
    local_ckpt = f"{node_local}/hf-local"
    base = {"job_id": job_id, "host": host, "ip": ip, "port": port, "url": url, "hosts": [host]}
    write_json(P.gateway_file, {"status": "starting", **base, "started_at": time.time()})
    _log(log, f"job {job_id} host {host} ({ip} {ifname}) port {port} node-local {node_local}")
    head_cmd = container_argv(run, node_local=node_local, ifname=ifname, master=ip) + [
        "python3", "-m", "src.infra.trainer_job.container", "inner-head", "--run-dir", str(run.dir),
        "--ip", ip, "--port", str(port), "--local-ckpt", local_ckpt]
    procs: list[subprocess.Popen] = []
    with open(P.logs / "gateway.head.log", "ab") as out:
        head = subprocess.Popen(head_cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    procs.append(head)
    try:
        gmon = open(P.logs / f"gpu_mem.{job_id.split('.')[0]}.csv", "ab")
        procs.append(subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits", "-l", "5"], stdout=gmon, stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL, start_new_session=True))
    except OSError:
        pass
    rc = 0
    stopping = {"flag": False}

    def _term(*_: Any) -> None:
        stopping["flag"] = True
    signal.signal(signal.SIGTERM, _term)
    try:
        t0 = time.time()
        while not healthy(url):
            if head.poll() is not None:
                _log(log, f"ERROR: head container exited rc={head.returncode} before the server answered")
                return (rc := 1)
            if time.time() - t0 > health_timeout or P.stop_file.exists() or stopping["flag"]:
                _log(log, "ERROR: trainer engine not healthy (timeout or STOP)")
                return (rc := 1)
            time.sleep(10)
        time.sleep(settle_s)
        if (why := warmup_failed(P.logs / "gateway.head.log")):
            _log(log, f"ERROR: {why}")
            return (rc := 1)
        write_json(P.gateway_file, {"status": "ready", **base, "ready_after_s": round(time.time() - t0),
                                    "ready_at": time.time()})
        _log(log, f"trainer engine healthy at {url} after {time.time() - t0:.0f}s")
        while True:
            if P.stop_file.exists() or stopping["flag"]:
                _log(log, "STOP requested")
                break
            if head.poll() is not None:
                _log(log, f"ERROR: head container exited rc={head.returncode}")
                rc = 1
                break
            time.sleep(15)
    finally:
        for p in procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        time.sleep(10)
        for p in procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        collect_ray_logs(Path(node_local) / "ray", P.logs / f"ray-head-{job_id.split('.')[0]}")
        g = json.loads(P.gateway_file.read_text()) if P.gateway_file.exists() else {}
        g.update(status="stopped", stopped_at=time.time(), returncode=rc)
        write_json(P.gateway_file, g)
        _log(log, f"trainer engine job done rc={rc}")
    return rc
