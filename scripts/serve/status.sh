#!/usr/bin/env bash
# Health of every component of a launch (python -m src.serve status [--json]).
exec "$(dirname "$0")/_serve.sh" status "$@"
