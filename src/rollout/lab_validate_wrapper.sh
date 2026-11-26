#!/usr/bin/env bash
# MSL lab: every validate is also recorded in the lab's experiment store, so the work of an experiment that never
# calls `experiments validate` is still visible to later experiments. The grader is the task's own validate
# (moved to validate.orig); its output is passed through unchanged.
out=$(mktemp); /usr/local/bin/validate.orig "$@" > "$out"; rc=$?
cat "$out"
[ "$#" -eq 1 ] && [ -f "$1" ] && experiments _autorecord "$1" "$out" 2>/dev/null | tail -1
rm -f "$out"; exit $rc
