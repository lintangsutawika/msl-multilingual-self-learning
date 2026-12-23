#!/usr/bin/env bash
# Production sequence stage: up inference (python -m src.serve up inference; docs/port/README.md "Production sequence").
# Extra args pass through (e.g. --dry-run).
exec "$(dirname "$0")/_serve.sh" up inference "$@"
