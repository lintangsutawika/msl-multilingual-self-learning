#!/usr/bin/env bash
# Production sequence stage: up train (python -m src.serve up train; docs/port/README.md "Production sequence").
# Extra args pass through (e.g. --dry-run, --wait-ready).
exec "$(dirname "$0")/_serve.sh" up train "$@"
