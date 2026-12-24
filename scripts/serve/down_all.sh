#!/usr/bin/env bash
# Teardown: down all (python -m src.serve down all). Extra args pass through (--services, --drain, --user U).
exec "$(dirname "$0")/_serve.sh" down all "$@"
