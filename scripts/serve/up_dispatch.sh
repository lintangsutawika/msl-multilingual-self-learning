#!/usr/bin/env bash
# Production sequence stage: up dispatch (python -m src.serve up dispatch; docs/port/README.md "Production sequence").
# Extra args pass through (e.g. --dry-run, --user U, --restart, --wait).
exec "$(dirname "$0")/_serve.sh" up dispatch "$@"
