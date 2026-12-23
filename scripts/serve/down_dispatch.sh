#!/usr/bin/env bash
# Teardown: down dispatch (python -m src.serve down dispatch). Extra args pass through (--services, --drain, --user U).
exec "$(dirname "$0")/_serve.sh" down dispatch "$@"
