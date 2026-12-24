"""MSL's sandbox-host fleet (docs/port/sandbox-fleet.md): hpc-sandbox pods on rt_HC "sandbox host" jobs, from
harnessforge's sandboxhost (the GPU-pinning variant).

    python -m src.infra.fleet start  --spec fleet.json [--hosts N] [--no-wait]
    python -m src.infra.fleet status --spec fleet.json [--json]
    python -m src.infra.fleet stop   --spec fleet.json [--host I]
    python -m src.infra.fleet drain  --spec fleet.json --host I [--replace]
    python -m src.infra.fleet serve  --state DIR --index I        (inside a host job)

- `daemon`: the host (one per CPU job): starts pods on request, relays their gateway sockets back, leases;
- `fleet`: the fleet spec, its shared state dir (host files, token), job submission;
- `wire` / `net`: framing, the token's challenge-response auth, payloads, errors; socket helpers;
- `pods` / `gpu`: the hpc-sandbox pod provider the daemon runs, and GPU pinning for GPU hosts;
- `rpc`: one request to a host (the controller's pings). The client is src/sandbox/fleet_client.py.
"""
