"""Host-local weight work done by each pool node's agent for the WeightPusher (docs/port/infra-ownership.md S7).

The pusher runs on the trainer node; the lent engines' hosts are pool nodes. Through the pool state dir (the shared
filesystem the pool already uses) the pusher asks the agents of the lent nodes to:

    adapter   copy a LoRA adapter dir once per host to host-local storage (the engines then load it from there instead
              of all reading /groups at once)
    delta     bring the host-local checkpoint to a delta-stream version (host_apply.HostCheckpoint: stock SGLang only,
              no sglang-miles /pull_weights)
    remove    delete host-local dirs (retired adapters; at unlend, the run's whole host-local dir)

    <pool dir>/weights/requests/<id>.json           {"id", "kind", "nodes": [...], ...}       (pusher)
    <pool dir>/weights/done/<id>.<node>.json        {"ok", "error", "s", "host", ...}         (each node's agent)

An agent advertises "weights" in its node file's features; the pusher uses this channel only when every lent node does.
Host-local paths must lie under /dev/shm/<user>- or /local/ (the agent refuses anything else).
"""
from __future__ import annotations

import getpass
import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

FEATURE = "weights"
POLL_S = 0.3


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def host_local_ok(path: str) -> bool:
    """/dev/shm/<user>-..., /local/... (PBS node-local), or a prefix in MSL_WEIGHTS_LOCAL_ROOTS (tests)."""
    p = os.path.realpath(path)
    roots = [f"/dev/shm/{getpass.getuser()}-", "/local/",
             *[r for r in os.environ.get("MSL_WEIGHTS_LOCAL_ROOTS", "").split(",") if r]]
    return any(p.startswith(os.path.realpath(r) if not r.endswith("-") else r) for r in roots)


class WeightsWorker:
    """Inside a node agent: process the requests naming this node, once each."""

    def __init__(self, pool_dir: str | Path, node: int, log: Callable[[str], None] = lambda s: None):
        self.root = Path(pool_dir) / "weights"
        self.node = int(node)
        self.log = log
        self._stop = threading.Event()

    def done_path(self, req_id: str) -> Path:
        return self.root / "done" / f"{req_id}.{self.node}.json"

    def pending(self) -> list[dict]:
        out = []
        for f in sorted((self.root / "requests").glob("*.json")):
            r = _read(f)
            if r and self.node in r.get("nodes", []) and not self.done_path(r["id"]).exists():
                out.append(r)
        return sorted(out, key=lambda r: r.get("t", 0))

    def process(self, r: dict) -> dict:
        t0 = time.time()
        kind = r["kind"]
        if kind == "adapter":
            src, dest = Path(r["src"]), Path(r["dest"])
            if not host_local_ok(str(dest)):
                raise ValueError(f"{dest} is not host-local")
            if not (dest / "adapter_config.json").exists():
                # own temp dir: several agents may share a host (then the first to finish wins, the others drop theirs)
                tmp = dest.with_name(f".{dest.name}.partial-{self.node}-{os.getpid()}")
                shutil.rmtree(tmp, ignore_errors=True)
                tmp.mkdir(parents=True)
                n = 0
                for f in sorted(src.iterdir()):
                    if f.is_file():
                        shutil.copyfile(f, tmp / f.name)
                        n += f.stat().st_size
                os.chmod(tmp, 0o755)
                try:
                    os.replace(tmp, dest)
                except OSError:
                    if not (dest / "adapter_config.json").exists():
                        raise
                    shutil.rmtree(tmp, ignore_errors=True)
                return {"bytes": n, "s": round(time.time() - t0, 3)}
            return {"bytes": 0, "cached": True, "s": round(time.time() - t0, 3)}
        if kind == "delta":
            if not host_local_ok(r["local_dir"]):
                raise ValueError(f"{r['local_dir']} is not host-local")
            from .host_apply import HostCheckpoint  # numpy + zstandard: inside the SGLang image
            out = HostCheckpoint(r["local_dir"]).pull(r["base_dir"], r["source_dir"], int(r["target_version"]),
                                                      r["stream_id"])
            return {"seeded": out["seeded"], "applied": [a["version"] for a in out["applied"]],
                    "s": round(time.time() - t0, 3)}
        if kind == "remove":
            removed = []
            for p in r.get("paths", []):
                if not host_local_ok(p):
                    raise ValueError(f"{p} is not host-local")
                if os.path.lexists(p):
                    shutil.rmtree(p, ignore_errors=True)
                    removed.append(p)
            return {"removed": removed, "s": round(time.time() - t0, 3)}
        raise ValueError(f"unknown weights request kind {kind!r}")

    def run_once(self) -> int:
        n = 0
        for r in self.pending():
            try:
                res = {"ok": True, **self.process(r)}
            except Exception as e:  # noqa: BLE001 - reported to the pusher
                res = {"ok": False, "error": f"{type(e).__name__}: {e}"[:2000]}
            res.update(host=os.uname().nodename, node=self.node, kind=r["kind"])
            _write(self.done_path(r["id"]), res)
            self.log(f"weights {r['kind']} {r['id']}: {'ok' if res['ok'] else res['error']}")
            n += 1
        return n

    def loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.run_once()
            except Exception as e:  # noqa: BLE001 - never take the agent down
                self.log(f"weights worker: {type(e).__name__}: {e}")
            self._stop.wait(POLL_S)

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.loop, name="weights-worker", daemon=True)
        t.start()
        return t

    def stop(self) -> None:
        self._stop.set()


class ChannelError(RuntimeError):
    pass


class AgentChannel:
    """The pusher's side: submit a request to the agents of `nodes`, wait for every one of them."""

    def __init__(self, pool_dir: str | Path, nodes: list[int]):
        self.root = Path(pool_dir) / "weights"
        self.nodes = sorted(int(n) for n in nodes)

    @staticmethod
    def supported(pool_dir: str | Path, nodes: list[int]) -> bool:
        for n in nodes:
            info = _read(Path(pool_dir) / "nodes" / f"{int(n)}.json") or {}
            if FEATURE not in (info.get("features") or []):
                return False
        return bool(nodes)

    def submit(self, kind: str, **payload: Any) -> str:
        req_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        _write(self.root / "requests" / f"{req_id}.json",
               {"id": req_id, "kind": kind, "nodes": self.nodes, "t": time.time(), **payload})
        return req_id

    def wait(self, req_id: str, timeout: float = 1800.0, poll: float = 0.2) -> dict[int, dict]:
        deadline = time.time() + timeout
        out: dict[int, dict] = {}
        while True:
            for n in self.nodes:
                if n not in out:
                    d = _read(self.root / "done" / f"{req_id}.{n}.json")
                    if d is not None:
                        out[n] = d
            if len(out) == len(self.nodes):
                break
            if time.time() > deadline:
                raise ChannelError(f"weights request {req_id}: no answer from nodes "
                                   f"{sorted(set(self.nodes) - set(out))} within {timeout:.0f}s")
            time.sleep(poll)
        try:
            (self.root / "requests" / f"{req_id}.json").unlink()
        except OSError:
            pass
        bad = {n: d.get("error") for n, d in out.items() if not d.get("ok")}
        if bad:
            raise ChannelError(f"weights request {req_id} failed on nodes {bad}")
        return out

    def run(self, kind: str, timeout: float = 1800.0, **payload: Any) -> dict[int, dict]:
        return self.wait(self.submit(kind, **payload), timeout=timeout)
