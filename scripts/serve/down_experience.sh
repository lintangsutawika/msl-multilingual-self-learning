#!/usr/bin/env bash
# Teardown: down experience (python -m src.serve down experience). Extra args pass through (--services, --drain, --user U).
exec "$(dirname "$0")/_serve.sh" down experience "$@"
