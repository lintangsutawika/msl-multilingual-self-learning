#!/bin/bash
# C4 arm A relaunch (the first arm A lost its relay to a /groups project-quota hit at 09:48 and trained nothing):
# waits for arm A's teardown, deletes leftovers by Job_Name 'c4-A', relaunches arm A as c4-A2 (same settings, fresh
# run dirs) from the frozen worktree ~/msl-c4, then runs the comparison against arm B (kept).
set -uo pipefail
OUT=~/wbq/lab/experience/c4; WT=~/msl-c4; S=/groups/gai51740/aci18914wh/msl/runs
st() { echo "$(date -Is) $*" > $OUT/status; echo "[c4 $(date +%H:%M:%S)] $*"; }
jobs_of() {
  qstat -f 2>/dev/null | awk -v pat="$1" -v me="$USER" '
    /^Job Id:/ {id=$3; name=""; owner=""} /Job_Name =/ {name=$3} /Job_Owner =/ {owner=$3}
    /job_state =/ {if (index(name, pat) && index(owner, me) == 1 && $3 != "F") print id}'
}
cleanup() {  # $1: Job_Name pattern
  for i in $(seq 60); do [ -z "$(jobs_of $1)" ] && break; sleep 30; done
  local left; left=$(jobs_of $1 | tr '\n' ' ')
  if [ -n "$left" ]; then
    echo "$(date -Is) leftovers '$1': $left" >> $OUT/cleanup.log
    for j in $left; do qdel "$j" 2>/dev/null; done
    sleep 60; left=$(jobs_of $1 | tr '\n' ' ')
  fi
  echo "$(date -Is) jobs left with '$1' in their name: ${left:-none}" >> $OUT/cleanup.log
  echo "${left:-none}"
}
st "arm A (first try) teardown: waiting for stop --services, then cleanup"
for i in $(seq 120); do ps -o cmd= -u $USER | grep -q "[l]aunch_lab.sh stop" || break; sleep 15; done
st "arm A (first try) cleaned up (left: $(cleanup c4-A))"
name=c4-A2
st "arm A: starting $name (pool + fleet + trainer + client)"
( cd $WT && NAME=$name POOL_WAIT=21600 scripts/experience/c4_arm.sh A start ) > $OUT/start_A2.log 2>&1 \
  || { st "arm A: FAILED at start (see $OUT/start_A2.log)"; exit 1; }
. $S/rollout-$name/port-launch.env
t0=$(date +%s)
while :; do
  out=$(qstat -x -f "$TRAINER_JOB" 2>&1); rc=$?
  if [ $rc = 0 ] && echo "$out" | grep -q "job_state = F"; then break; fi
  if [ $rc != 0 ] && echo "$out" | grep -qi "Unknown Job Id"; then break; fi
  steps=$(grep -c "stats_logger | Step " $S/trainer-$name/frontend.log 2>/dev/null || true)
  D=$(ls -d $WT/logs/rollout-$CLIENT_JOB* 2>/dev/null | head -1)
  st "arm A: running trainer $TRAINER_JOB, step ${steps:-0}/20, $(( ($(date +%s) - t0) / 60 )) min; $(grep 'status:' $D/dispatch.log 2>/dev/null | tail -1 | cut -c12-90)"
  if [ -n "$D" ] && tail -1 $D/dispatch.log 2>/dev/null | grep -q "paused" && [ $(( $(date +%s) - t0 )) -gt 3600 ]; then
    echo "$(date -Is) dispatcher paused: $(grep -E 'relay down|quota' $D/dispatch.log | tail -2)" >> $OUT/alerts.log
  fi
  sleep 300
done
st "arm A: trainer ended; waiting for the auto-stop teardown"
for i in $(seq 120); do grep -q "stopping client, pool and fleet" $S/rollout-$name/autostop.log 2>/dev/null && break; sleep 30; done
st "arm A: done (left: $(cleanup c4-A))"
cat > $OUT/compare.pbs <<EOS
#!/bin/bash
#PBS -j oe
cd ~/msl-experience
export PYTHONPATH=\$PWD:\$HOME/msl-experience-deps/py3.12
PY=~/hf-dev/train/platoon-msl-venv/bin/python
\$PY scripts/experience/pipeline_report.py --trainer-dir $S/trainer-c4-A2 --rollout-dir $S/rollout-c4-A2 --out $OUT/pipeline_A.json > /dev/null 2> $OUT/compare.txt
\$PY scripts/experience/pipeline_report.py --trainer-dir $S/trainer-c4-B --rollout-dir $S/rollout-c4-B --out $OUT/pipeline_B.json > /dev/null 2>> $OUT/compare.txt
\$PY scripts/experience/c4_compare.py --a c4-A2 --b c4-B --out $OUT/c4.json >> $OUT/compare.txt 2>&1
echo DONE >> $OUT/compare.txt
EOS
J=$(qsub -v RTYPE=rt_HC -q R9920261300 -P gai51740 -l select=1 -l walltime=02:00:00 -o $OUT/ $OUT/compare.pbs)
st "comparison job $J"
until grep -q DONE $OUT/compare.txt 2>/dev/null; do sleep 60; done
st "DONE (comparison: $OUT/compare.txt, $OUT/c4.json)"
