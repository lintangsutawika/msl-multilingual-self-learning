#!/usr/bin/env bash
# Teardown: down trainer (python -m src.serve down trainer). Extra args pass through (--services, --drain, --user U).
exec "$(dirname "$0")/_serve.sh" down trainer "$@"
