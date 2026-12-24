#!/usr/bin/env bash
# Control an MSL sandbox-host fleet (src.infra.fleet; docs/port/sandbox-fleet.md). Login-node safe: it only
# qsubs, touches state files and pings hosts.
#
#   scripts/sandbox_fleet.sh start  configs/sandboxhost/msl-fleet.json [--hosts N]   # submits missing hosts, no wait
#   scripts/sandbox_fleet.sh status configs/sandboxhost/msl-fleet.json [--json]
#   scripts/sandbox_fleet.sh wait   configs/sandboxhost/msl-fleet.json [N]           # until N (default: all) ready
#   scripts/sandbox_fleet.sh drain  configs/sandboxhost/msl-fleet.json --host I [--replace]
#   scripts/sandbox_fleet.sh stop   configs/sandboxhost/msl-fleet.json [--host I] [--grace 330]
set -euo pipefail
cmd="${1:?start|status|wait|drain|stop}"; spec="${2:?fleet spec json}"; shift 2
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY=$(python3 -c 'import json,os,sys; s=json.load(open(sys.argv[1])); print(os.path.expanduser(os.path.expandvars(s["python"])))' "$spec")
export PYTHONPATH="$REPO" PATH="/opt/pbs/bin:$PATH"
case "$cmd" in
  start) exec "$PY" -m src.infra.fleet start --spec "$spec" --no-wait "$@" ;;
  wait)
    want="${1:-$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["hosts"])' "$spec")}"
    for _ in $(seq 1 360); do
      n="$("$PY" -m src.infra.fleet status --spec "$spec" --json | python3 -c 'import json,sys; print(sum(1 for h in json.load(sys.stdin)["hosts"] if h.get("ping")=="ok"))')"
      echo "$(date +%H:%M:%S) ${n}/${want} hosts ready"; [ "$n" -ge "$want" ] && exit 0; sleep 10
    done; exit 1 ;;
  *) exec "$PY" -m src.infra.fleet "$cmd" --spec "$spec" "$@" ;;
esac
