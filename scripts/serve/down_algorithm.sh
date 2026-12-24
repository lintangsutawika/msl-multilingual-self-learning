#!/usr/bin/env bash
# Teardown: down algorithm (python -m src.serve down algorithm). Extra args pass through (--services, --drain, --user U).
exec "$(dirname "$0")/_serve.sh" down algorithm "$@"
