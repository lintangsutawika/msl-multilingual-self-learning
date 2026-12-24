#!/usr/bin/env bash
# Production sequence stage: up trainer (python -m src.serve up trainer; docs/port/README.md "Production sequence").
# Extra args pass through (e.g. --dry-run, --restart).
exec "$(dirname "$0")/_serve.sh" up trainer "$@"
