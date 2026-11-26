"""In-sandbox TCP relay: 127.0.0.1:<listen> -> 127.0.0.1:<target>, for each `listen:target` argument.

Remote pods (sandbox-host fleet) get their upstreams on the pod's first route ports (http://127.0.0.1:18080, ...),
which the fleet daemon chooses; MSL agents call http://llm:39317. HpcSandboxEnvironment maps `llm` to 127.0.0.1 in
/etc/hosts and starts this relay as root (stdlib only, run with `python3 -I`), so the agent-facing URL is unchanged.
"""
import asyncio
import sys


async def pipe(reader, writer):
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except Exception:
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def handle(reader, writer, target):
    try:
        up_r, up_w = await asyncio.open_connection("127.0.0.1", target)
    except Exception:
        writer.close()
        return
    await asyncio.gather(pipe(reader, up_w), pipe(up_r, writer))


async def main(pairs):
    servers = []
    for listen, target in pairs:
        servers.append(await asyncio.start_server(lambda r, w, t=target: handle(r, w, t), "127.0.0.1", listen,
                                                  backlog=1024))
    print("relaying " + " ".join(f"{a}->{b}" for a, b in pairs), flush=True)
    await asyncio.gather(*(s.serve_forever() for s in servers))


if __name__ == "__main__":
    asyncio.run(main([tuple(int(x) for x in a.split(":", 1)) for a in sys.argv[1:]]))
