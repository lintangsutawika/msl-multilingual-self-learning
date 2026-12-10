#!/usr/bin/env bash
# MSL lab: every validate is also recorded in the lab's experiment store, so the work of an experiment that never
# calls `experiments validate` is still visible to later experiments. The grader is the task's own validate
# (moved to validate.orig); its output is passed through unchanged.
# With /var/lib/msl-lab/require_hypothesis = 1 (the default), plain validate gives no score: experiments validate with
# `experiments validate`, which records the idea and the lesson with the score.
if [ "$(cat /var/lib/msl-lab/require_hypothesis 2>/dev/null || echo 0)" != "0" ]; then
  echo "In this lab, validate with:"
  echo "  experiments validate <file.csv> --hypothesis \"<your idea>\" --conclusion \"<what you learned so far>\""
  echo "It scores the file on the validation set (prints score=...) and records your experiment for the lab."
  exit 2
fi
out=$(mktemp); /usr/local/bin/validate.orig "$@" > "$out"; rc=$?
cat "$out"
[ "$#" -eq 1 ] && [ -f "$1" ] && experiments _autorecord "$1" "$out" 2>/dev/null | tail -1
rm -f "$out"; exit $rc
