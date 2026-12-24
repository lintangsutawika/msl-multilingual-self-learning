"""One request to a sandbox host (from harnessforge sandboxhost/provider.py: rpc, host_rpc_sync), for the fleet
controller's status pings. The full client MSL's harbor environment uses is src/sandbox/fleet_client.py."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from . import fleet as fleetmod
from . import net, wire
from .daemon import HEARTBEAT_S

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_S = 10.0
HEARTBEAT_TIMEOUT_S = 4 * HEARTBEAT_S
STATUS_TIMEOUT_S = 5.0
DEAD_FOR_S = 60.0
RENEW_S = 60.0
PLACE_POLL_S = (2.0, 5.0)
HOSTS_CACHE_S = 3.0


class HostUnreachable(ConnectionError):
    """The host could not be reached before the request was sent: nothing happened there."""


async def rpc(addr: tuple[str, int], token: bytes, header: dict[str, Any], payload: bytes | Path | None = None, *,
              ack: bool = False, spool_dir: Path | None = None,
              connect_timeout: float = CONNECT_TIMEOUT_S,
              heartbeat_timeout: float = HEARTBEAT_TIMEOUT_S) -> tuple[dict[str, Any], bytes | Path | None]:
    """One request on its own connection. HostUnreachable before the request went out; SandboxLostError when the
    connection broke or went silent after; the host's own error, rebuilt, when it raised one."""
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(addr[0], int(addr[1]), limit=2 ** 20),
                                                connect_timeout)
    except (OSError, asyncio.TimeoutError) as exc:
        raise HostUnreachable(f"sandbox host {addr[0]}:{addr[1]} unreachable: {type(exc).__name__}: {exc}") from exc
    net.set_keepalive(writer)
    sent = False
    remote_error: dict[str, Any] | None = None
    try:
        await wire.client_handshake(reader, writer, token)
        sent = True
        await wire.write_frame(writer, header, payload)
        while True:
            reply, data = await wire.read_frame(reader, spool_dir=spool_dir, timeout=heartbeat_timeout)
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
        lost.hf_connection_lost = True  # type: ignore[attr-defined]
        raise lost from exc
    finally:
        await net.close_writer(writer)
    raise wire.rebuild_error(remote_error)


def host_rpc_sync(fd: fleetmod.FleetDir, host: dict[str, Any], header: dict[str, Any], timeout: float = 10.0):
    token = wire.read_token(fd.token_file)
    reply, _ = asyncio.run(asyncio.wait_for(rpc((host["ip"], int(host["port"])), token, header), timeout))
    return reply
