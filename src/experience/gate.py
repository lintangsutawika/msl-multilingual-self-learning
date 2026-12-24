"""The trainer algorithm's start gates (docs/port/README.md "Production sequence"), run by src/experience/frontend.py
before platoon's first step when the Trainer job was started staged (ALGORITHM_GATE=1, scripts/port/backend.pbs):

  connected   the trainer engine is ready (gateway.json) and the experience service answers for the run (its token)
  GO          the launcher's `up train` writes <run dir>/GO: initiate training
  registered  the handshake: the run's ready policy / config in the service (version_shift, max_staleness,
              critic_only_steps, ready policy + options, kinds) must equal this run config's, and the current policy
              version is sent (steps trained; a fresh run 0, a resumed one keeps the service's)
  waiting     until trainer.min_ready experiences (default one batch) are ready for this consumer: no step before
  training    platoon starts

Each state is written to <run dir>/algorithm.json (no secrets) for `python -m src.serve status` and the launcher's gates.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

from src.experience import runconfig as RC

STATUS_FILE = "algorithm.json"
GO_FILE = "GO"
LIVE = ("connected", "registered", "waiting", "training")


class GateError(RuntimeError):
    pass


def write_status(run_dir: Path, status: str, **kw) -> dict:
    d = {"status": status, "at": round(time.time(), 1), **kw}
    tmp = Path(run_dir) / (STATUS_FILE + ".tmp")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, Path(run_dir) / STATUS_FILE)
    return d


def read_status(run_dir: Path) -> dict | None:
    try:
        return json.loads((Path(run_dir) / STATUS_FILE).read_text())
    except (OSError, ValueError):
        return None


def connect(client, run_dir: Path) -> dict:
    info = client.run_info()   # the service is up and this run's token is accepted
    write_status(run_dir, "connected", run=info.get("run"), policy_version=info.get("policy_version"))
    return info


def wait_go(run_dir: Path, poll: float = 10.0, log: Callable = print, sleep: Callable = time.sleep,
            timeout: float = 0.0) -> None:
    t0, said = time.monotonic(), False
    while not (Path(run_dir) / GO_FILE).exists():
        if not said:
            log(f"[gate] connected; waiting for `up train` ({Path(run_dir) / GO_FILE})")
            said = True
        if timeout and time.monotonic() - t0 > timeout:
            raise GateError(f"no GO after {timeout:.0f}s")
        sleep(poll)


def register(client, rc: dict, run_dir: Path, log: Callable = print) -> int:
    """The handshake; returns the policy version sent (steps trained)."""
    want = RC.service_run_config(rc)
    info = client.run_info()
    have = info.get("config") or {}
    diff = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
    if diff:
        raise GateError(f"handshake: the service's run {info.get('run')} has another ready policy / config: {diff}")
    pv = info.get("policy_version")
    pv = 0 if pv is None else int(pv)
    client.set_version(pv)
    write_status(run_dir, "registered", policy_version=pv, ready_policy=want["ready_policy"],
                 ready_options=want["ready_options"], kinds=want["kinds"], max_staleness=want["max_staleness"])
    log(f"[gate] registered: policy version {pv}, ready policy {want['ready_policy']} {want['ready_options']}, "
        f"max_staleness {want['max_staleness']}, kinds {want['kinds']}")
    return pv


def wait_ready(client, run_dir: Path, consumer: str, policy_version: int, threshold: int, poll: float = 30.0,
               timeout: float = 0.0, log: Callable = print, sleep: Callable = time.sleep) -> int:
    """Block until `threshold` experiences are ready for `consumer`; logs progress. timeout 0 = no limit."""
    t0, last = time.monotonic(), None
    while True:
        n = client.ready_count(consumer, policy_version)
        if n != last:
            log(f"[gate] {n}/{threshold} ready units (task groups, or experiences without groups)")
            last = n
        write_status(run_dir, "waiting" if n < threshold else "training", ready=n, threshold=threshold,
                     policy_version=policy_version)
        if n >= threshold:
            return n
        if timeout and time.monotonic() - t0 > timeout:
            raise GateError(f"only {n}/{threshold} ready experiences after {timeout:.0f}s")
        sleep(poll)


def run_gates(client, rc: dict, run_dir: Path, poll: float = 10.0, log: Callable = print,
              sleep: Callable = time.sleep) -> int:
    """connected -> GO -> registered -> enough ready experiences. Returns the ready count at the start."""
    connect(client, run_dir)
    wait_go(run_dir, poll=poll, log=log, sleep=sleep)
    pv = register(client, rc, run_dir, log=log)
    x = rc["experience"]
    return wait_ready(client, run_dir, x["consumer"], pv, RC.min_ready(rc), poll=max(poll, 1.0) * 3,
                      timeout=float(rc["trainer"]["min_ready_timeout_s"] or 0), log=log, sleep=sleep)
