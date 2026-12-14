#!/usr/bin/env bash
# Smoke + load test of the rollout client (scripts/port/rollout_client.sh) on one CPU node, with NO model server:
# a stub OpenAI-compatible upstream (src/port/stub_llm.py) scripts `ls` -> `validate` -> finish, and sandboxes are
# local hpc-sandbox pods (no fleet).
#
#   qsub -N pclient-smoke -j oe -o logs/ -P gai51740 -q R9920261300 -V -v RTYPE=rt_HC -l select=1 \
#        -l walltime=03:00:00 scripts/port/smoke_client.sh
#
# PHASES (default "trial lab load"):
#   trial  two real harbor trials (CondensingOpenHandsSDK) through stub -> forwarder -> spool; grading; job-style end
#   lab    one lab round (DISPATCH_LAB=1, K=M=1)
#   load   forwarder load: synthetic sessions at several concurrencies (and once with a 100-connection pool)
#   disp   dispatcher load: fake harbor (real harbor import), DISP_CONCURRENT trials, then SIGTERM with all in flight
#   pool   slow upstream (20 s per call), 512 sessions: forwarder connection pool 2048 vs httpx's old default 100
#   cpu    CPU share of forwarder / stub / load generator at saturation (which one is the limit)
#   real8  8 real trials at once (local pods): harbor process RSS/CPU on the client
# Results: logs/port-smoke-<job>/ (summary.txt) and runs/port-smoke-<job>-*/.
set -uo pipefail
export PATH="/opt/pbs/bin:${PATH}"
REPO_ROOT="${REPO_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "$0")/../.." && pwd)}}"
cd "$REPO_ROOT"
JOBTAG="${PBS_JOBID:-local-$$}"; JOBTAG="${JOBTAG%%.*}"
OUT="${REPO_ROOT}/logs/port-smoke-${JOBTAG}"; mkdir -p "$OUT"
S="${MSL_STORE:-/groups/gai51740/aci18914wh/msl/runs}"
T="${TASKS:-/groups/gai51740/aci18914wh/msl/data/mle-dojo-harbor-tasks-nokaggle/tasks}"
PHASES="${PHASES:-trial lab load disp}"
SUM="$OUT/summary.txt"
say() { echo "[smoke $(date +%H:%M:%S)] $*" | tee -a "$SUM"; }
MAIN_CHECKOUT="$(cd "$(git rev-parse --git-common-dir)/.." && pwd)"
export MSL_VENV="${MSL_VENV:-$( [ -x .venv/bin/python ] && echo "$REPO_ROOT/.venv" || echo "$MAIN_CHECKOUT/.venv")}"
PY="$MSL_VENV/bin/python"
say "node $(hostname) $(nproc) cores $(free -g | awk '/Mem:/{print $2}') GB; PBS_LOCALDIR=${PBS_LOCALDIR:-} ($(df -h --output=avail "${PBS_LOCALDIR:-/tmp}" | tail -1 | xargs) free); /dev/shm $(df -h --output=avail /dev/shm | tail -1 | xargs) free; ulimit -n $(ulimit -n)/$(ulimit -Hn)"

STUB_PORT=30999
start_stub() {  # delay jitter
  "$PY" src/port/stub_llm.py --port "$STUB_PORT" --delay "$1" --delay-jitter "$2" --resp-tokens "${3:-0}" > "$OUT/stub-$1.log" 2>&1 &
  STUB_PID=$!
  for _ in $(seq 1 30); do curl -sf "http://127.0.0.1:${STUB_PORT}/health" >/dev/null && return 0; sleep 1; done
  say "stub did not start"; return 1
}
stop_stub() { kill "$STUB_PID" 2>/dev/null; wait "$STUB_PID" 2>/dev/null; }
procs() { ps -u "$USER" -o pid,rss,etimes,args --no-headers | grep -E "node_forwarder|dispatch.py|harbor|fake_harbor|weight_watcher" | grep -v grep; }

client() {  # run_name log, rest = env assignments; runs rollout_client.sh in the background
  local run=$1 log=$2; shift 2
  env RUN_NAME="$run" LOG_DIR="$OUT/$run" UPSTREAM_URL="http://127.0.0.1:${STUB_PORT}" "$@" \
    setsid bash scripts/port/rollout_client.sh > "$log" 2>&1 &
  CLIENT_PID=$!
}

check_run() {  # run dir: spool records, results, trajectories
  "$PY" - "$1" <<'PY' | tee -a "$SUM"
import json, sys, glob, os
rd = sys.argv[1]
sp = sorted(glob.glob(f"{rd}/spool/*.jsonl"))
for f in sp:
    recs = [json.loads(l) for l in open(f)]
    val = [r["observed_validate_scores"] for r in recs if r.get("observed_validate_scores")]
    print(f"  spool {os.path.basename(f)}: {len(recs)} records, aligned={all(r.get('ids_logprobs_aligned') for r in recs)}, "
          f"prompt_ids={[len(r.get('prompt_token_ids') or []) for r in recs]}, calls_validate={[r['calls_validate'] for r in recs]}, "
          f"validate_scores={val}, signed={[r['scores_signed'] for r in recs][:1]}, versions={sorted({r['weight_version'] for r in recs})}")
for f in sorted(glob.glob(f"{rd}/trials/*/*/result.json")):
    r = json.load(open(f))
    vr = (r.get("verifier_result") or {})
    exc = (r.get("exception_info") or {})
    print(f"  result {f.split('/trials/')[1]}: reward={vr.get('rewards') or vr.get('reward')} exception={exc.get('exception_type') if exc else None}")
    d = os.path.dirname(f)
    for g in glob.glob(f"{d}/verifier/grade.json") + glob.glob(f"{d}/verifier/final_score.json"):
        print(f"    {os.path.basename(g)}: {open(g).read()[:300]}")
    tj = glob.glob(f"{d}/agent/trajectory*") + glob.glob(f"{d}/agent/*.json")
    print(f"    agent files: {sorted(os.path.basename(x) for x in glob.glob(d + '/agent/*'))[:12]}")
    for t in tj[:1]:
        print(f"    trajectory {os.path.basename(t)}: {os.path.getsize(t)} bytes")
PY
}

wait_client() {  # pid timeout_s
  local t=0
  while kill -0 "$1" 2>/dev/null; do sleep 10; t=$((t + 10)); [ "$t" -ge "$2" ] && { say "client still running after ${2}s; SIGTERM"; kill -TERM -- "-$1" 2>/dev/null || kill -TERM "$1"; sleep 90; break; }; done
  wait "$1"; return $?
}

if [[ " $PHASES " == *" trial "* ]]; then
  say "== phase trial: 2 real trials, stub upstream, local pods"
  start_stub 0.2 0.3
  RUN="port-smoke-${JOBTAG}-trial"
  client "$RUN" "$OUT/client-trial.log" SANDBOX=hpcsb DISPATCH_TASKS=playground-series-s3e5,playground-series-s3e22 \
    DISPATCH_TASKS_DIR="$T" SCORE_KEYS_DIR="$T" DISPATCH_ROUNDS=1 DISPATCH_MAX_CONCURRENT=2 MAX_ITERATIONS=20 \
    DISPATCH_TRIAL_TIMEOUT=3600 TRIAL_MAX_STEPS=20 CONDENSER_MAX_EVENTS=120 MAX_GEN_TOKENS=16384 DISPATCH_STATUS_SECS=60 DISPATCH_TICK=5
  T0=$(date +%s); wait_client "$CLIENT_PID" 3600; rc=$?
  say "client exited rc=$rc after $(( $(date +%s) - T0 ))s; leftover procs: $(procs | wc -l); endpoint.env left: $(ls "$S/$RUN/endpoint.env" 2>/dev/null | wc -l); /dev/shm dirs left: $(ls -d /dev/shm/msl-*-"$RUN" 2>/dev/null | wc -l)"
  grep -h "probe\|dispatcher\|ending job\|shutting" "$OUT/client-trial.log" | tee -a "$SUM"
  cat "$OUT/$RUN/probe.json" >> "$SUM" 2>/dev/null
  check_run "$S/$RUN"
  stop_stub
fi

if [[ " $PHASES " == *" lab "* ]]; then
  say "== phase lab: one lab round (K=M=1)"
  start_stub 0.2 0.3
  RUN="port-smoke-${JOBTAG}-lab"
  client "$RUN" "$OUT/client-lab.log" SANDBOX=hpcsb DISPATCH_LAB=1 LAB_K=1 LAB_M=1 LAB_EXP_MAX_ITER=10 LAB_EXP_MAX_SECONDS=900 \
    LAB_MEMORY_MB=16384 LAB_DIRECTIONS=/groups/gai51740/aci18914wh/msl/base/metric_directions_run14.json \
    DISPATCH_TASKS=playground-series-s3e5 DISPATCH_TASKS_DIR="$T" SCORE_KEYS_DIR="$T" DISPATCH_ROUNDS=1 DISPATCH_MAX_CONCURRENT=1 \
    MAX_ITERATIONS=20 DISPATCH_TRIAL_TIMEOUT=3600 PORT=30020 DISPATCH_STATUS_SECS=60 DISPATCH_TICK=5
  T0=$(date +%s); wait_client "$CLIENT_PID" 3600; rc=$?
  say "lab client exited rc=$rc after $(( $(date +%s) - T0 ))s; leftover procs: $(procs | wc -l)"
  check_run "$S/$RUN"
  for f in "$S/$RUN"/trials/*/*/agent/trajectory.json; do [ -f "$f" ] && head -c 600 "$f" | tee -a "$SUM"; echo | tee -a "$SUM"; done
  stop_stub
fi

if [[ " $PHASES " == *" load "* ]]; then
  say "== phase load: forwarder"
  # 2 s +-1 s per call ~ a short SGLang generation; 64 resp tokens of ids+logprobs.
  start_stub "${LOAD_DELAY:-1.5}" 1.0 64
  RUN="port-smoke-${JOBTAG}-load"
  client "$RUN" "$OUT/client-load.log" SANDBOX=hpcsb PORT=30030 DISPATCH_STATUS_SECS=30
  for _ in $(seq 1 60); do [ -f "$S/$RUN/endpoint.env" ] && grep -q "probe ok\|PROBE FAILED" "$OUT/client-load.log" && break; sleep 5; done
  grep -h "probe" "$OUT/client-load.log" | tee -a "$SUM"
  for n in ${LOAD_SESSIONS:-64 256 512 1024}; do
    "$PY" src/port/load_forwarder.py --url http://127.0.0.1:30230 --endpoint-env "$S/$RUN/endpoint.env" --sessions "$n" \
      --turns "${LOAD_TURNS:-10}" --history-kb "${LOAD_HISTORY_KB:-200}" --spool "$S/$RUN/spool" --tag "lt$n" 2>&1 | tee -a "$SUM"
    say "forwarder RSS $(ps -o rss= -p "$(pgrep -f 'node_forwarder.py' | head -1)" | awk '{printf "%.0f MB", $1/1024}'), fds $(ls /proc/"$(pgrep -f 'node_forwarder.py' | head -1)"/fd | wc -l)"
  done
  curl -s "http://127.0.0.1:${STUB_PORT}/stats" | tee -a "$SUM"; echo | tee -a "$SUM"
  # Same with httpx's old default pool (100 connections) for comparison.
  kill -TERM "$CLIENT_PID"; wait "$CLIENT_PID"
  say "client SIGTERM -> exited; leftover procs: $(procs | wc -l)"
  client "$RUN-pool100" "$OUT/client-load100.log" SANDBOX=hpcsb PORT=30030 FWD_MAX_CONNECTIONS=100
  for _ in $(seq 1 60); do [ -f "$S/$RUN-pool100/endpoint.env" ] && grep -q "probe ok\|PROBE FAILED" "$OUT/client-load100.log" && break; sleep 5; done
  "$PY" src/port/load_forwarder.py --url http://127.0.0.1:30230 --endpoint-env "$S/$RUN-pool100/endpoint.env" --sessions 512 \
    --turns "${LOAD_TURNS:-10}" --history-kb "${LOAD_HISTORY_KB:-200}" --spool "$S/$RUN-pool100/spool" --tag lt512old 2>&1 | sed 's/^/[pool=100] /' | tee -a "$SUM"
  kill -TERM "$CLIENT_PID"; wait "$CLIENT_PID"
  stop_stub
fi

if [[ " $PHASES " == *" disp "* ]]; then
  say "== phase disp: dispatcher with fake harbor (FAKE_HARBOR_IMPORT=1: real import cost)"
  start_stub 1.0 1.0 64
  printf '#!/bin/bash\nexec %q %q "$@"\n' "$PY" "$REPO_ROOT/src/port/fake_harbor.py" > "$OUT/fake_harbor"; chmod +x "$OUT/fake_harbor"
  RUN="port-smoke-${JOBTAG}-disp"
  N="${DISP_CONCURRENT:-256}"
  client "$RUN" "$OUT/client-disp.log" SANDBOX=hpcsb PORT=30040 DISPATCH_HARBOR="$OUT/fake_harbor" FAKE_HARBOR_IMPORT=1 \
    FAKE_HARBOR_BASE=http://127.0.0.1:30240 FAKE_HARBOR_CALLS=6 FAKE_HARBOR_SECS="${FAKE_SECS:-40}" \
    DISPATCH_TASKS=all DISPATCH_TASKS_DIR="$T" SCORE_KEYS_DIR="$T" DISPATCH_ROUNDS=0 DISPATCH_MAX_CONCURRENT="$N" \
    DISPATCH_LAUNCH_BATCH="${DISP_BATCH:-64}" DISPATCH_TICK=5 DISPATCH_STATUS_SECS=20 DISPATCH_STOP_GRACE=30
  for i in $(seq 1 "${DISP_SAMPLES:-30}"); do
    sleep 10
    say "t=$((i * 10))s harbor procs $(pgrep -fc fake_harbor.py) rss $(ps -u "$USER" -o rss=,args= | grep fake_harbor.py | grep -v grep | awk '{s+=$1} END {printf "%.1f GB", s/1048576}') load $(cut -d' ' -f1 /proc/loadavg) mem_used $(free -g | awk '/Mem:/{print $3}') GB"
  done
  grep -h "status:" "$OUT/$RUN/dispatch.log" 2>/dev/null | tail -5 | tee -a "$SUM"
  T0=$(date +%s); kill -TERM "$CLIENT_PID"; wait "$CLIENT_PID"
  say "client with ${N} trials in flight: SIGTERM -> exited in $(( $(date +%s) - T0 ))s; leftover procs: $(procs | wc -l); endpoint.env left: $(ls "$S/$RUN/endpoint.env" 2>/dev/null | wc -l)"
  grep -h "SIGTERM\|stopped;" "$OUT/$RUN/dispatch.log" | tail -3 | tee -a "$SUM"
  "$PY" - "$S/$RUN" <<'PY' | tee -a "$SUM"
import glob, json, sys
rd = sys.argv[1]
res = [json.load(open(f)) for f in glob.glob(f"{rd}/trials/*/*/result.json")]
sp = glob.glob(f"{rd}/spool/*.jsonl")
print(f"  fake trials finished: {len(res)}, calls ok {sum(r['calls_ok'] for r in res)}/{6 * len(res)}; spool files {len(sp)}, "
      f"records {sum(sum(1 for _ in open(f)) for f in sp)}")
PY
  curl -s "http://127.0.0.1:${STUB_PORT}/stats" | tee -a "$SUM"; echo | tee -a "$SUM"
  stop_stub
fi
if [[ " $PHASES " == *" pool "* ]]; then
  say "== phase pool: slow upstream (20 s/call), 512 sessions x 3 calls"
  start_stub 20 0 16
  for conns in 2048 100; do
    RUN="port-smoke-${JOBTAG}-pool${conns}"
    client "$RUN" "$OUT/client-pool$conns.log" SANDBOX=hpcsb PORT=30050 FWD_MAX_CONNECTIONS=$conns RELAY_REQUEST_TIMEOUT=120
    for _ in $(seq 1 60); do [ -f "$S/$RUN/endpoint.env" ] && grep -q "probe ok\|PROBE FAILED" "$OUT/client-pool$conns.log" && break; sleep 5; done
    "$PY" src/port/load_forwarder.py --url http://127.0.0.1:30250 --endpoint-env "$S/$RUN/endpoint.env" --sessions 512 \
      --turns 3 --history-kb 10 --spool "$S/$RUN/spool" --tag pool$conns 2>&1 | sed "s/^/[FWD_MAX_CONNECTIONS=$conns RELAY_REQUEST_TIMEOUT=120] /" | tee -a "$SUM"
    kill -TERM "$CLIENT_PID"; wait "$CLIENT_PID"
  done
  stop_stub
fi

if [[ " $PHASES " == *" cpu "* ]]; then
  say "== phase cpu: 512 sessions, 200 KB histories, CPU per process"
  start_stub 1.5 1.0 64
  RUN="port-smoke-${JOBTAG}-cpu"
  client "$RUN" "$OUT/client-cpu.log" SANDBOX=hpcsb PORT=30060
  for _ in $(seq 1 60); do [ -f "$S/$RUN/endpoint.env" ] && grep -q "probe ok\|PROBE FAILED" "$OUT/client-cpu.log" && break; sleep 5; done
  "$PY" src/port/load_forwarder.py --url http://127.0.0.1:30260 --endpoint-env "$S/$RUN/endpoint.env" --sessions 512 \
    --turns 10 --history-kb 200 --spool "$S/$RUN/spool" --tag cpu 2>&1 | tee -a "$SUM" &
  LG=$!
  for i in 1 2 3 4 5 6; do
    sleep 15
    say "cpu% (top 3 s): $(top -b -n 2 -d 3 -u "$USER" | awk '/^top -/{n++} n==2 && /python|node_forw/' | sort -k9 -rn | head -4 | awk '{printf "%s %s%% | ", $1, $9}')"
    ps -u "$USER" -o pid=,pcpu=,args= | grep -E "node_forwarder|stub_llm|load_forwarder" | grep -v grep | awk '{printf "  pid %s avg %s%% %s %s\n", $1, $2, $4, $5}' | tee -a "$SUM"
  done
  wait $LG
  kill -TERM "$CLIENT_PID"; wait "$CLIENT_PID"
  stop_stub
fi

if [[ " $PHASES " == *" real8 "* ]]; then
  say "== phase real8: 8 real trials at once, local pods"
  start_stub 3 3
  RUN="port-smoke-${JOBTAG}-real8"
  client "$RUN" "$OUT/client-real8.log" SANDBOX=hpcsb PORT=30070 DISPATCH_TASKS=playground-series-s3e5,playground-series-s3e22,playground-series-s3e3,playground-series-s3e9,home-data-for-ml-course,tabular-playground-series-jul-2021,poker-rule-induction,playground-series-s3e1 \
    DISPATCH_TASKS_DIR="$T" SCORE_KEYS_DIR="$T" DISPATCH_ROUNDS=1 DISPATCH_MAX_CONCURRENT=8 MAX_ITERATIONS=20 DISPATCH_TRIAL_TIMEOUT=3600 DISPATCH_TICK=5
  T0=$(date +%s)
  while kill -0 "$CLIENT_PID" 2>/dev/null; do
    sleep 15
    n=$(ps -u "$USER" -o args= | grep -c "[b]in/harbor run")
    [ "$n" -gt 0 ] && say "t=$(( $(date +%s) - T0 ))s harbor run procs $n, rss $(ps -u "$USER" -o rss=,args= | grep '[b]in/harbor run' | awk '{s+=$1} END {printf "%.2f GB", s/1048576}'), cpu $(ps -u "$USER" -o pcpu=,args= | grep '[b]in/harbor run' | awk '{s+=$1} END {printf "%.0f%%", s}') (avg since start), load $(cut -d' ' -f1 /proc/loadavg)"
  done
  wait "$CLIENT_PID"
  say "real8 client exited after $(( $(date +%s) - T0 ))s; leftover procs: $(procs | wc -l)"
  check_run "$S/$RUN" | grep -E "result|spool" 
  stop_stub
fi
say "done"
