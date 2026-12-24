"""Engine / router launcher for MSL pools (src.infra.pool engine_cmd / router_cmd; runs inside the SIF).

    python3 keyed_launch.py --key-dir <dir> engine <sglang.launch_server args...>
    python3 keyed_launch.py --key-dir <dir> router <sglang_router.launch_router args...>
    python3 keyed_launch.py --key-dir <dir> router-keyed <...>   # router with --api-key too

Reads the pool's keys from <dir>/{api_key,admin_api_key} and execs SGLang with --api-key /
--admin-api-key appended, so the keys never appear in pool.json or the node agent's log (which logs
the engine argv). /v1/* then needs the API key, /update_weights_from_disk the admin key; /health and
/metrics stay open (the node agent and the router probe them without a key).
"""
import os
import sys


def main() -> None:
    args = sys.argv[1:]
    if len(args) < 3 or args[0] != "--key-dir":
        sys.exit(__doc__)
    kd, kind, rest = args[1], args[2], args[3:]

    def key(name: str) -> str:
        with open(os.path.join(kd, name)) as f:
            return f.read().strip()

    if kind == "engine":
        argv = [sys.executable, "-m", "sglang.launch_server", *rest,
                "--api-key", key("api_key"), "--admin-api-key", key("admin_api_key")]
    elif kind == "router":
        argv = [sys.executable, "-m", "sglang_router.launch_router", *rest]
    elif kind == "router-keyed":
        argv = [sys.executable, "-m", "sglang_router.launch_router", *rest, "--api-key", key("api_key")]
    else:
        sys.exit(f"unknown kind {kind!r}")
    os.execv(sys.executable, argv)


if __name__ == "__main__":
    main()
