"""End-to-end probe of a sandbox-host fleet from this node, without a model or harbor.

Starts one pod on the fleet (HPCSB_FLEET_SPEC or --spec) from a prepared image, then checks exec, upload/download, the
upstream dial-back and the URL mapping that HpcSandboxEnvironment applies: a tiny HTTP server on a unix
socket here plays the forwarder, and the pod calls it through LLM_BASE_URL=http://llm:39317/... as rewritten by the env Prints one JSON line; exit 0 if all ok.

    .venv/bin/python scripts/hpcsb/fleet_probe.py --spec configs/sandboxhost/msl-fleet-smoke.json \
        --image /groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared/<sig>.sif
"""
import argparse
import asyncio
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.sandbox import hpc_sandbox_env as hse  # noqa: E402
from src.sandbox.fleet_client import FleetClient  # noqa: E402


async def serve_unix(path: str) -> asyncio.AbstractServer:
    async def handle(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        line = head.split(b"\r\n", 1)[0].decode()
        body = json.dumps({"pong": line}).encode()
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
                     b"Connection: close\r\n\r\n" % len(body) + body)
        await writer.drain()
        writer.close()
    return await asyncio.start_unix_server(handle, path=path)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=os.environ.get("HPCSB_FLEET_SPEC"))
    ap.add_argument("--image", required=True)
    ap.add_argument("--port", type=int, default=39317)
    ap.add_argument("--diag", default="", help="extra shell command to run in the pod (output in the JSON)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out: dict = {"ok": False}
    sock_dir = tempfile.mkdtemp(prefix="msl-probe-", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    sock = f"{sock_dir}/llm.sock"
    server = await serve_unix(sock)
    client = FleetClient.for_spec(a.spec)
    t0 = time.monotonic()
    sb = await client.start({"image": a.image, "workdir": "/", "env": {}, "mounts": [], "network": "host", "cpus": None,
                             "memory_mb": 4096, "labels": {"msl.probe": "1"}, "upstreams": {"llm": f"unix://{sock}"},
                             "file_owners": None},
                            {"fakeroot": True, "pod_users": "subids", "default_timeout_s": 600.0}, place_timeout_s=300)
    out.update(host=sb.host.label, sandbox=sb.id, routes=sb.routes, start_s=round(time.monotonic() - t0, 1))
    try:
        r = await sb.exec(["/bin/sh", "-c", "id -u; cat /etc/hosts; command -v python3"], timeout_s=60)
        out["exec"] = {"exit": r.exit_code, "stdout": r.stdout[-500:]}
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "up.txt"
            src.write_text("hello fleet\n")
            await sb.upload(src, "/tmp/probe/up.txt")
            await sb.download("/tmp/probe/up.txt", Path(td) / "back.txt")
            await sb.download("/tmp/probe", Path(td) / "dir")
            out["roundtrip"] = ((Path(td) / "back.txt").read_text() == "hello fleet\n"
                                and (Path(td) / "dir" / "up.txt").is_file())
        # the env's own URL mapping (http://llm:39317 -> the pod's route), applied as its exec() does
        env = hse.HpcSandboxEnvironment.__new__(hse.HpcSandboxEnvironment)
        env._sandbox = sb
        env._upstreams = hse.parse_upstreams(f"llm={sock}@{a.port}")
        env._remote_upstream_urls()
        agent_env = {k: env._rewrite(v) for k, v in
                     {"LLM_BASE_URL": f"http://llm:{a.port}/sessions/probe-p1e1/v1"}.items()}
        out["rewritten"] = agent_env["LLM_BASE_URL"]
        with tempfile.TemporaryDirectory() as td:
            call = Path(td) / "call.py"
            call.write_text("import os, urllib.request\nprint(urllib.request.urlopen("
                            "os.environ['LLM_BASE_URL'] + '/models', timeout=30).read().decode())\n")
            call.chmod(0o644)
            await sb.upload(call, "/tmp/probe/call.py")
        r = await sb.exec(["/bin/sh", "-c", "chmod 755 /tmp/probe; python3 /tmp/probe/call.py"], timeout_s=120,
                          env=agent_env)
        out["model_path"] = {"exit": r.exit_code, "stdout": r.stdout[-300:], "stderr": r.stderr[-300:]}
        if a.diag:
            d = await sb.exec(["/bin/sh", "-c", a.diag], timeout_s=120)
            out["diag"] = {"exit": d.exit_code, "stdout": d.stdout[-1500:], "stderr": d.stderr[-800:]}
        out["ok"] = bool(out["roundtrip"] and r.exit_code == 0 and "/sessions/probe-p1e1/v1/models" in r.stdout)
    finally:
        await sb.stop()
        server.close()
    print(json.dumps(out))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
