#!/bin/bash
# E3 / C4 (user-approved option b): arm B (experience path, configs/runs/c4-B.yaml) then arm A (today's spool path),
# sequentially on 2 rt_HF (+ rt_HC), from a frozen detached worktree (~/msl-c4 at $REV), then the comparison.
#   setsid -f bash ~/exp-jobs/c4_chain.sh > ~/wbq/lab/experience/c4/chain.log 2>&1 < /dev/null
# Status: ~/wbq/lab/experience/c4/status (one line). Login node: qsub / qstat / qdel / file I/O only; the
# comparison runs in a CPU job. Never touches jobs whose name lacks this arm's run name.
set -uo pipefail
OUT=~/wbq/lab/experience/c4; mkdir -p $OUT
WT=~/msl-c4
S=/groups/gai51740/aci18914wh/msl/runs
st() { echo "$(date -Is) $*" > $OUT/status; echo "[c4 $(date +%H:%M:%S)] $*"; }

jobs_of() {  # job ids (still known to PBS, not finished) whose Job_Name contains $1
  qstat -f 2>/dev/null | awk -v pat="$1" -v me="$USER" '
    /^Job Id:/ {id=$3; name=""; owner=""} /Job_Name =/ {name=$3} /Job_Owner =/ {owner=$3}
    /job_state =/ {if (index(name, pat) && index(owner, me) == 1 && $3 != "F") print id}'
}

run_arm() {
  local arm=$1 name=c4-$1
  st "arm $arm: starting $name (pool + fleet$([ "$arm" = B ] && echo ' + service') + trainer + client)"
  ( cd $WT && POOL_WAIT=21600 scripts/experience/c4_arm.sh "$arm" start ) > $OUT/start_$arm.log 2>&1 \
    || { st "arm $arm: FAILED at start (see $OUT/start_$arm.log)"; return 1; }
  . $S/rollout-$name/port-launch.env
  local t0=$(date +%s)
  while :; do
    out=$(qstat -x -f "$TRAINER_JOB" 2>&1); rc=$?
    if [ $rc = 0 ] && echo "$out" | grep -q "job_state = F"; then break; fi
    if [ $rc != 0 ] && echo "$out" | grep -qi "Unknown Job Id"; then break; fi
    steps=$(grep -c "stats_logger | Step " $S/trainer-$name/frontend.log 2>/dev/null || true)
    st "arm $arm: running trainer $TRAINER_JOB, step ${steps:-0}/20, $(( ($(date +%s) - t0) / 60 )) min; trials done $(ls -d $S/rollout-$name/trials/*/*/result.json 2>/dev/null | wc -l)"
    sleep 300
  done
  st "arm $arm: trainer ended; waiting for the auto-stop teardown"
  for i in $(seq 120); do grep -q "stopping client, pool and fleet" $S/rollout-$name/autostop.log 2>/dev/null && break; sleep 30; done
  for i in $(seq 60); do [ -z "$(jobs_of $name)" ] && break; sleep 30; done
  local left; left=$(jobs_of $name | tr '\n' ' ')
  if [ -n "$left" ]; then
    echo "$(date -Is) arm $arm leftovers after teardown: $left" >> $OUT/cleanup.log
    for j in $left; do qdel "$j" 2>/dev/null; done
    sleep 60
    left=$(jobs_of $name | tr '\n' ' ')
  fi
  echo "$(date -Is) arm $arm: jobs left with '$name' in their name: ${left:-none}" >> $OUT/cleanup.log
  st "arm $arm: done (jobs left: ${left:-none})"
}

st "chain start (rev $(git -C $WT rev-parse --short HEAD))"
run_arm B || exit 1
run_arm A || exit 1
st "both arms done; comparison job"
cat > $OUT/compare.pbs <<EOS
#!/bin/bash
#PBS -j oe
cd ~/msl-experience
export PYTHONPATH=\$PWD:\$HOME/msl-experience-deps/py3.12
PY=~/hf-dev/train/platoon-msl-venv/bin/python
for a in A B; do
  \$PY scripts/experience/pipeline_report.py --trainer-dir $S/trainer-c4-\$a --rollout-dir $S/rollout-c4-\$a --out $OUT/pipeline_\$a.json > /dev/null 2>> $OUT/compare.txt
done
\$PY scripts/experience/c4_compare.py --a c4-A --b c4-B --out $OUT/c4.json > $OUT/compare.txt 2>&1
echo DONE >> $OUT/compare.txt
EOS
J=$(qsub -v RTYPE=rt_HC -q R9920261300 -P gai51740 -l select=1 -l walltime=02:00:00 -o $OUT/ $OUT/compare.pbs)
st "comparison job $J"
until grep -q DONE $OUT/compare.txt 2>/dev/null; do sleep 60; done
st "DONE (comparison: $OUT/compare.txt, $OUT/c4.json)"
