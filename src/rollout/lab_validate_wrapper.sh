#!/usr/bin/env bash
# MSL accumulating lab: `validate FILE` = feedback only (a signed validation score; nothing is recorded). It goes
# through `experiments validate`, which counts the experiment's validations (optional cap LAB_VALIDATE_CAP) and logs
# them for the runner's no-submission record. The grader is the task's own validate (moved to validate.orig).
if [ "$#" -ne 1 ]; then
  echo "usage: validate <file.csv>   (to record your experiment: experiments submit, see experiments --help)" >&2
  exit 2
fi
exec /usr/local/bin/experiments validate "$1"
