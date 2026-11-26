"""MSL client of a harnessforge sandbox-host fleet: start hpc-sandbox pods on rt_HC "sandbox host" jobs.

harnessforge's own client (`harnessforge.sandboxhost.provider.RemotePodProvider`) is a platoon sandbox provider and
imports platoon, which our harbor venv does not have. This module is the minimum of it that HpcSandboxEnvironment
needs, speaking the same wire protocol: it imports the protocol (`wire`), the socket helpers (`net`) and the fleet
state reader (`fleet.FleetDir`) from the harnessforge checkout named by the fleet spec's `harnessforge_src`, so client
and hosts always run the same protocol code. Vendored from harnessforge `sandboxhost/provider.py` (rpc, UpstreamRelay,
host choice, keepalive, RemoteSandbox); kept close to it on purpose.

    client = FleetClient.for_spec("/path/fleet.json")       # one per process and fleet
    sb = await client.start(spec_dict, options)             # a RemoteSandbox on the host with the most free slots
    await sb.exec([...]); await sb.upload(p, "/dst"); await sb.download("/src", p); await sb.stop()

What crosses to the host: the sandbox spec (platoon's SandboxSpec fields: image, workdir, env, mounts, network, cpus,
memory_mb, labels, upstreams, file_owners), a few provider options (daemon.FORWARDED_OPTIONS), and for each unix-socket
upstream a dial-back target: the host makes a socket of its own whose connections it relays over TCP to this
process's UpstreamRelay (token-authenticated), which connects them to the real socket here (the forwarder's llm.sock).
Paths (images, mounts) must be on shared storage (/groups, $HOME): nothing is mirrored.

Failures: a host that dies under a sandbox (refused/broken connection, or no heartbeat for 40 s during an op) makes
that call and every later one raise SandboxLost (hpc_sandbox.SandboxLostError when hpc-sandbox is installed);
`RemoteSandbox.lost` then says why. A host that cannot be reached when placing is skipped for 60 s.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import random
import secrets
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_S = 10.0
HEARTBEAT_TIMEOUT_S = 40.0     # 4 x the daemon's HEARTBEAT_S
STATUS_TIMEOUT_S = 5.0
DEAD_FOR_S = 60.0
RENEW_S = 60.0
PLACE_POLL_S = (2.0, 5.0)
HOSTS_CACHE_S = 3.0
#: options a host applies on top of its own (harnessforge daemon.FORWARDED_OPTIONS, subset we use)
FORWARDED = ("fakeroot", "allow_network_none", "pod_users", "default_timeout_s", "start_timeout_s",
             "output_limit_bytes", "image_cache", "stage_images")


def shared_roots() -> tuple[str, ...]:
    if raw := os.environ.get("HF_SANDBOXHOST_SHARED_ROOTS"):
        return tuple(p for p in raw.split(os.pathsep) if p)
    return tuple(dict.fromkeys(["/groups", "/home", os.path.realpath(os.path.expanduser("~"))]))


def is_shared(path: str) -> bool:
    real = os.path.realpath(path)
    return any(real == r.rstrip("/") or real.startswith(r.rstrip("/") + "/") for r in shared_roots())


def _load_spec(path: str | os.PathLike) -> dict[str, Any]:
    spec = json.loads(Path(path).expanduser().read_text())
    if "fleet_id" not in spec:
        raise ValueError(f"fleet spec {path} has no fleet_id")
    return spec


def _import_harnessforge(spec: dict[str, Any]):
    """harnessforge's wire, net and fleet modules, from the checkout the fleet's hosts run."""
    src = os.path.expanduser(os.path.expandvars(str(spec.get("harnessforge_src") or "")))
    if src and src not in sys.path:
        sys.path.append(src)  # appended: never shadows anything of ours
    from harnessforge.sandboxhost import fleet, net, wire  # noqa: PLC0415
    return fleet, net, wire


class HostUnreachable(ConnectionError):
    """The host could not be reached before the request went out: nothing happened there."""


@dataclasses.dataclass
class Result:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


@dataclasses.dataclass(frozen=True)
class Host:
    index: int
    addr: tuple[str, int]
    job: str

    @property
    def label(self) -> str:
        return f"host {self.index} ({self.job})"


class UpstreamRelay:
    """Token-guarded TCP listener connecting each authenticated connection to the unix socket its key names
    (harnessforge provider.UpstreamRelay)."""

    def __init__(self, client: "FleetClient") -> None:
        self.c = client
        self.keys: dict[str, str] = {}
        self.server: asyncio.AbstractServer | None = None
        self.addr: tuple[str, int] | None = None

    async def start(self) -> tuple[str, int]:
        net = self.c.net
        self.server = await asyncio.start_server(net.keep_task(self._on_conn), "0.0.0.0", 0, limit=2 ** 20,
                                                 backlog=1024)
        self.addr = (net.advertise_ip(self.c.spec.get("client_advertise")), self.server.sockets[0].getsockname()[1])
        return self.addr

    def register(self, socket_path: str) -> str:
        key = secrets.token_hex(16)
        self.keys[key] = socket_path
        return key

    def unregister(self, key: str) -> None:
        self.keys.pop(key, None)

    async def _on_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        net, wire = self.c.net, self.c.wire
        net.set_keepalive(writer)
        up_w = None
        torn_down = False
        try:
            auth = await wire.server_handshake(reader, writer, self.c.token)
            path = self.keys.get(str(auth.get("key")))
            if path is None:
                return
            up_r, up_w = await asyncio.open_unix_connection(path, limit=2 ** 20)
            await net.splice(reader, writer, up_r, up_w)
        except (wire.WireError, ConnectionError, OSError, asyncio.TimeoutError):
            pass
        except GeneratorExit:
            torn_down = True
            net.close_now(writer, up_w)
            raise
        finally:
            if not torn_down:
                await net.close_writer(writer)
                await net.close_writer(up_w)


class FleetClient:
    """Everything this process shares for one fleet: token, host list, the relay and keepalive of each event loop."""

    _CLIENTS: dict[str, "FleetClient"] = {}

    @classmethod
    def for_spec(cls, spec_path: str | os.PathLike) -> "FleetClient":
        key = os.path.realpath(os.path.expanduser(str(spec_path)))
        if key not in cls._CLIENTS:
            cls._CLIENTS[key] = cls(key)
        return cls._CLIENTS[key]

    def __init__(self, spec_path: str) -> None:
        self.spec = _load_spec(spec_path)
        self.fleetmod, self.net, self.wire = _import_harnessforge(self.spec)
        root = Path(os.path.expanduser(os.path.expandvars(str(self.spec.get("state_root") or self.fleetmod.DEFAULT_ROOT))))
        self.fd = self.fleetmod.FleetDir(root / self.spec["fleet_id"])
        self.token = self.wire.read_token(self.fd.token_file)
        self.name = f"{socket.gethostname()}:{os.getpid()}"
        self.dead: dict[tuple[str, int], float] = {}
        self._hosts: tuple[float, list[Host]] = (0.0, [])
        self.relays: dict[int, UpstreamRelay] = {}
        self._relay_locks: dict[int, asyncio.Lock] = {}
        self.keepalives: dict[int, asyncio.Task] = {}
        self.live: dict[str, RemoteSandbox] = {}
        scratch = os.environ.get("PBS_LOCALDIR") if os.path.isdir(os.environ.get("PBS_LOCALDIR", "")) else None
        self.spool = Path(tempfile.mkdtemp(prefix="msl-sbh-", dir=scratch or os.environ.get("TMPDIR") or "/tmp"))

    @property
    def lost_types(self) -> tuple[type, ...]:
        return (type(self.wire.lost_error("x")), HostUnreachable)

    # ---------------------------------------------------------------- rpc (harnessforge provider.rpc)
    async def rpc(self, addr: tuple[str, int], header: dict[str, Any], payload: bytes | Path | None = None, *,
                  ack: bool = False, connect_timeout: float = CONNECT_TIMEOUT_S,
                  heartbeat_timeout: float = HEARTBEAT_TIMEOUT_S) -> tuple[dict[str, Any], bytes | Path | None]:
        wire, net = self.wire, self.net
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(addr[0], int(addr[1]), limit=2 ** 20),
                                                    connect_timeout)
        except (OSError, asyncio.TimeoutError) as exc:
            raise HostUnreachable(f"sandbox host {addr[0]}:{addr[1]} unreachable: {type(exc).__name__}: {exc}") from exc
        net.set_keepalive(writer)
        sent = False
        remote_error: dict[str, Any] | None = None
        try:
            await wire.client_handshake(reader, writer, self.token)
            sent = True
            await wire.write_frame(writer, header, payload)
            while True:
                reply, data = await wire.read_frame(reader, spool_dir=self.spool, timeout=heartbeat_timeout)
                if "hb" in reply:
                    continue
                if "error" in reply:
                    remote_error = reply["error"]
                    break
                if ack:
                    await wire.write_frame(writer, {"op": "ack"})
                return reply, data
        except (wire.WireError, ConnectionError, OSError, asyncio.TimeoutError) as exc:
            if isinstance(exc, wire.AuthError) or (isinstance(exc, wire.WireError) and "challenge" in str(exc)):
                raise
            if not sent:
                raise HostUnreachable(f"sandbox host {addr[0]}:{addr[1]}: {type(exc).__name__}: {exc}") from exc
            lost = wire.lost_error(f"sandbox host {addr[0]}:{addr[1]} lost during {header.get('op')}: "
                                   f"{type(exc).__name__}: {exc}")
            lost.msl_connection_lost = True  # type: ignore[attr-defined]
            raise lost from exc
        finally:
            await net.close_writer(writer)
        raise wire.rebuild_error(remote_error)

    # ---------------------------------------------------------------- hosts
    def hosts(self) -> list[Host]:
        now = time.monotonic()
        if now - self._hosts[0] > HOSTS_CACHE_S:
            live = self.fd.live_hosts()
            self._hosts = (now, [Host(i, (h["ip"], int(h["port"])), str(h.get("job_id", "?")))
                                 for i, h in live.items()])
        return [h for h in self._hosts[1] if self.dead.get(h.addr, 0) < time.monotonic()]

    def mark_dead(self, host: Host, why: str) -> None:
        if self.dead.get(host.addr, 0) < time.monotonic():
            logger.warning("sandbox %s: %s; avoiding it for %.0fs", host.label, why, DEAD_FOR_S)
        self.dead[host.addr] = time.monotonic() + DEAD_FOR_S

    async def candidates(self) -> list[tuple[Host, int]]:
        """Live hosts with free slots, in a random order weighted by their free slots."""
        async def free(h: Host) -> tuple[Host, int]:
            try:
                reply, _ = await self.rpc(h.addr, {"op": "status"}, connect_timeout=STATUS_TIMEOUT_S,
                                          heartbeat_timeout=STATUS_TIMEOUT_S)
                return h, int(reply.get("free", 0))
            except HostUnreachable as exc:
                self.mark_dead(h, str(exc))
            except Exception as exc:  # noqa: BLE001
                logger.warning("status of sandbox %s failed: %r", h.label, exc)
            return h, -1

        got = [g for g in await asyncio.gather(*(free(h) for h in self.hosts())) if g[1] > 0]
        return sorted(got, key=lambda g: random.random() ** (1.0 / g[1]), reverse=True)

    # ---------------------------------------------------------------- relay + keepalive of the running loop
    async def relay(self) -> UpstreamRelay:
        key = id(asyncio.get_running_loop())
        async with self._relay_locks.setdefault(key, asyncio.Lock()):
            relay = self.relays.get(key)
            if relay is None:
                relay = UpstreamRelay(self)
                await relay.start()
                self.relays[key] = relay
                logger.info("upstream relay of %s listening on %s:%d", self.name, *relay.addr)
        return relay

    def _ensure_keepalive(self) -> None:
        key = id(asyncio.get_running_loop())
        if key not in self.keepalives or self.keepalives[key].done():
            self.keepalives[key] = asyncio.ensure_future(self._keepalive(key))

    async def _keepalive(self, loop_id: int) -> None:
        while True:
            await asyncio.sleep(RENEW_S)
            by_host: dict[tuple[str, int], list[RemoteSandbox]] = {}
            for sb in list(self.live.values()):
                if sb._loop_id == loop_id and sb.lost is None:
                    by_host.setdefault(sb.host.addr, []).append(sb)
            for addr, boxes in by_host.items():
                try:
                    reply, _ = await self.rpc(addr, {"op": "renew", "ids": [b.id for b in boxes]},
                                              connect_timeout=STATUS_TIMEOUT_S, heartbeat_timeout=30)
                except Exception as exc:  # noqa: BLE001 - the sandboxes' own calls will tell
                    logger.warning("renewing %d sandbox(es) on %s:%d failed: %r", len(boxes), *addr, exc)
                    continue
                for sid in reply.get("unknown", []):
                    for b in boxes:
                        if b.id == sid:
                            b._mark_lost("its host no longer has it")

    # ---------------------------------------------------------------- start
    async def start(self, spec: dict[str, Any], options: dict[str, Any], *, place_timeout_s: float = 3600.0,
                    ) -> "RemoteSandbox":
        """Start `spec` (platoon SandboxSpec fields as a dict; unix:// upstreams are relayed back here) on the host
        with free slots; waits up to `place_timeout_s` while all are full."""
        for p in [spec.get("image") or "", *(m["source"] for m in spec.get("mounts") or [])]:
            if p.startswith("/") and not is_shared(p):
                raise ValueError(f"{p} is node-local: a sandbox host cannot see it (put it under /groups or $HOME)")
        forwarded = {k: v for k, v in options.items() if k in FORWARDED and v is not None}
        deadline = time.monotonic() + place_timeout_s
        self._ensure_keepalive()
        while True:
            for host, _free in await self.candidates():
                relay: UpstreamRelay | None = None
                keys: list[str] = []
                raw = json.loads(json.dumps(spec))
                relays: dict[str, dict[str, Any]] = {}
                for name, url in sorted((raw.get("upstreams") or {}).items()):
                    if str(url).startswith("unix://"):
                        relay = relay or await self.relay()
                        key = relay.register(str(url)[len("unix://"):])
                        keys.append(key)
                        relays[name] = {"addr": relay.addr[0], "port": relay.addr[1], "key": key}
                try:
                    reply, _ = await self.rpc(host.addr, {"op": "start", "spec": raw, "relays": relays,
                                                          "options": forwarded, "client": self.name}, ack=True)
                except BaseException as exc:
                    for key in keys:
                        relay.unregister(key)  # type: ignore[union-attr]
                    if isinstance(exc, self.wire.HostFull):
                        continue
                    if isinstance(exc, HostUnreachable) or getattr(exc, "msl_connection_lost", False):
                        self.mark_dead(host, str(exc))
                        continue
                    raise
                sb = RemoteSandbox(self, host, reply, relay, keys)
                self.live[sb.id] = sb
                return sb
            if time.monotonic() > deadline:
                raise self.wire.HostFull(f"no free slot on fleet {self.spec['fleet_id']} within {place_timeout_s:.0f}s")
            await asyncio.sleep(random.uniform(*PLACE_POLL_S))


class RemoteSandbox:
    """A pod on a sandbox host; the subset of hpc_sandbox's Sandbox API that HpcSandboxEnvironment uses."""

    def __init__(self, client: FleetClient, host: Host, reply: dict[str, Any], relay: UpstreamRelay | None,
                 keys: list[str]) -> None:
        self.c = client
        self.host = host
        self.id = str(reply["id"])
        self.routes: dict[str, str] = dict(reply.get("routes") or {})
        self._relay = relay
        self._keys = keys
        self.lost: str | None = None
        self._stopped = False
        self._loop_id = id(asyncio.get_running_loop())

    def __repr__(self) -> str:
        return f"<RemoteSandbox {self.id} on {self.host.label}>"

    def _mark_lost(self, why: str) -> None:
        if self.lost is None:
            self.lost = why
            logger.warning("sandbox %s on %s lost: %s", self.id, self.host.label, why)

    async def _call(self, header: dict[str, Any], payload: bytes | Path | None = None):
        if self.lost is not None:
            raise self.c.wire.lost_error(f"sandbox {self.id} on {self.host.label} is lost: {self.lost}")
        try:
            return await self.c.rpc(self.host.addr, {**header, "id": self.id}, payload)
        except HostUnreachable as exc:
            self.c.mark_dead(self.host, str(exc))
            self._mark_lost(str(exc))
            raise self.c.wire.lost_error(f"sandbox {self.id}: {exc}") from exc
        except Exception as exc:
            if getattr(exc, "msl_connection_lost", False):
                self.c.mark_dead(self.host, str(exc))
                self._mark_lost(str(exc))
            elif isinstance(exc, self.c.lost_types):  # the host says it no longer has the sandbox
                self._mark_lost(str(exc))
            raise

    async def exec(self, cmd: list[str] | str, *, timeout_s: float | None = None, env: dict[str, str] | None = None,
                   cwd: str | None = None, stdin: bytes | None = None) -> Result:
        reply, _ = await self._call({"op": "exec", "cmd": cmd, "timeout_s": timeout_s, "env": env, "cwd": cwd,
                                     "stdin": stdin is not None}, stdin)
        return Result(int(reply["exit_code"]), reply["stdout"], reply["stderr"], bool(reply["timed_out"]))

    async def upload(self, src: str | Path, dst: str) -> None:
        if not os.path.exists(src):
            raise FileNotFoundError(f"no such file or directory: {src}")
        tar, kind = await asyncio.to_thread(self.c.wire.pack, src, self.c.spool)
        try:
            await self._call({"op": "upload", "dst": dst, "kind": kind}, tar)
        finally:
            tar.unlink(missing_ok=True)

    async def download(self, src: str, dst: str | Path) -> None:
        wire = self.c.wire
        reply, data = await self._call({"op": "download", "src": src})
        tar = wire.payload_file(data, self.c.spool)
        work = Path(tempfile.mkdtemp(prefix="down-", dir=self.c.spool))
        try:
            extracted = await asyncio.to_thread(wire.unpack, tar, work, reply["kind"], trusted=False)
            await asyncio.to_thread(wire.place, extracted, dst, reply["kind"])
        finally:
            tar.unlink(missing_ok=True)
            await asyncio.to_thread(shutil.rmtree, work, True)

    async def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            if self.lost is None:
                try:
                    await self._call({"op": "stop"})
                except Exception as exc:  # noqa: BLE001 - a lost host took its sandboxes with it
                    logger.warning("stopping sandbox %s on %s failed: %r", self.id, self.host.label, exc)
        finally:
            for key in self._keys:
                if self._relay is not None:
                    self._relay.unregister(key)
            self.c.live.pop(self.id, None)
