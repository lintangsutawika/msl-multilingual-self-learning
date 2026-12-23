#!/usr/bin/env bash
# Teardown: down inference (python -m src.serve down inference). Extra args pass through (--services, --drain, --user U).
exec "$(dirname "$0")/_serve.sh" down inference "$@"
