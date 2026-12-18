#!/usr/bin/env bash
# MSL inference pool CLI (multi-node SGLang engines + sglang-router; see docs/port/inference-pool.md).
#
#   POOL_SPEC=configs/pool/msl-pool.json scripts/port/pool.sh start [--no-wait] [--from-latest <trainer run>/LATEST]
#   scripts/port/pool.sh status [--json]          # nodes, engines, per-engine weight_version, floor
#   scripts/port/pool.sh versions                 # {engine: weight_version}, pool version, floor (JSON)
#   scripts/port/pool.sh load <hf_dir> <version> [--no-drain] [--version-file <run>/weight_version]
#   scripts/port/pool.sh load-adapter <adapter_dir> <version>   # LoRA pools ("msl": {"lora": true})
#   scripts/port/pool.sh resync                   # swap engines lagging behind the pool's version
#   scripts/port/pool.sh endpoint | wait | stop
#   scripts/port/pool.sh lend --to <run id> --node N [--node M] --run-dir <dir> [--on-restart latest|down]
#   scripts/port/pool.sh unlend [--to <run id>] [--node N] [--run-dir <dir>]
#   scripts/port/pool.sh lent                     # nodes lent to a trainer (miles-tinker backend; docs/port/platoon-lend.md)
#
# POOL_SPEC defaults to configs/pool/msl-pool.json. The controller only submits jobs (qsub) and makes
# HTTP control calls, so it may run on the login node or in any job; it needs python >= 3.10 (stdlib only):
# POOL_PYTHON (default ~/.local/bin/python3.12, else python3).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
POOL_SPEC="${POOL_SPEC:-${REPO_ROOT}/configs/pool/msl-pool.json}"
PY="${POOL_PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$HOME/.local/bin/python3.12" ]; then PY="$HOME/.local/bin/python3.12"; else PY=python3; fi
fi
export PATH="/opt/pbs/bin:$PATH"   # batch jobs lack the PBS clients on PATH
cmd="${1:-}"; shift || true
case "$cmd" in
  start|wait|status|versions|load|load-adapter|resync|endpoint|stop|lend|unlend|lent) ;;
  *) sed -n '2,16p' "$0"; exit 2 ;;
esac
exec "$PY" "${REPO_ROOT}/src/pool/msl_pool.py" "$cmd" "$POOL_SPEC" "$@"
