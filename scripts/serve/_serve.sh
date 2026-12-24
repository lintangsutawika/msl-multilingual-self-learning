#!/usr/bin/env bash
# Shared by the scripts/serve/{up,down}_*.sh wrappers: exec `python -m src.serve "$@"` from the repo with the CLI's
# python (SERVE_PYTHON, else EXPERIENCE_PY, else the platoon venv's: it has httpx + yaml for the experience service
# calls and the run config; else python3). Login-node safe: the CLI only submits jobs and makes HTTP / file calls.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
PY="${SERVE_PYTHON:-${EXPERIENCE_PY:-/home/aci18914wh/hf-dev/train/platoon-msl-venv/bin/python}}"
[ -x "$PY" ] || PY=python3
export SERVE_PYTHON="$PY" PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m src.serve "$@"
