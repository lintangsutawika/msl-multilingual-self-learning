#!/usr/bin/env bash
# Production sequence stage: up experience (python -m src.serve up experience; docs/port/README.md "Production sequence").
# Extra args pass through (e.g. --dry-run).
exec "$(dirname "$0")/_serve.sh" up experience "$@"
