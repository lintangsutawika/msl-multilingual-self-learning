#!/bin/bash
# MLE-bench Lite eval with the CLAUDE CODE harness (MLExpert, arXiv 2610.22344, Table 1 "Claude Code" column): the
# Claude Code CLI (`claude -p`, permissions bypassed) is the single agent in each task sandbox, on our SGLang pool:
# its Anthropic Messages calls go to the trial's forwarder session, which translates them to chat completions
# (src/relay/anthropic_shim.py) under the pool's model-card sampling. Same protocol as scripts/port/eval_lite.sh: one
# H200 + 20 CPUs + 220 GB per run, 12 h, at most 3,000 steps (model calls; Claude Code --max-turns), 3 runs per task,
# /workspace/predictions.csv graded by the task verifier; auto-continue (claude --resume with the time/steps left).
#
#   scripts/port/eval_lite_cc.sh <eval name> <hf checkpoint dir | base> <weight version int> [runs per task, default 3]
#   e.g. POOL_TEMPLATE=configs/pool/msl-pool-mlexpert-cc.json scripts/port/eval_lite_cc.sh litecc-mlexpert base 0
#        scripts/port/eval_lite_cc.sh litecc-q36-base base 0          (default pool: msl-pool-q36-cc)
#
# Tasks: the Lite variant of scripts/port/make_lite_tasks.py with --rules own-work (variant suffix -ownwork; the
# hidden-answers rule becomes "no other people's solutions / labels, no hand-labelling"); same prepared image.
# Knobs (defaults): as eval_lite.sh -- LITE_VALIDATE=0, AGENT_HOURS=12, MAX_ITERATIONS=3000, LITE_AUTO_CONTINUE=1,
#   LITE_MAX_CONTINUES=0 (no cap: the 12 h / 3,000-step budgets end a run, as in MLExpert's protocol; 50 ended 27 of
#   60 litecc-q36-base runs with a median 7 h left), LITE_MIN_REMAINING_S=600, CMD_MINUTES=30 (Claude Code BASH_MAX_TIMEOUT_MS), GPU_STACK=torch,
#   IN_FLIGHT, HOSTS, EVAL_TASKS, POOL_TEMPLATE (default configs/pool/msl-pool-q36-cc.json), FLEET_TEMPLATE,
#   EVAL_WALLTIME, DISPATCH_ENV_BUILD_MULT=12 (trials wait up to 12 x 600 s for a fleet slot) -- plus
#   MAX_GEN_TOKENS=16384  output tokens per model call (Claude Code's max_tokens; the forwarder caps at the same value)
#   CC_VERSION=2.1.332    Claude Code (npm @anthropic-ai/claude-code); NODE_VERSION=22.24.0
#   CC_EGRESS_GUARD=1     log every outbound host of the claude process tree, refuse Anthropic's (agent/egress.jsonl)
#   CC_DEBUG=1            Claude Code --debug-file logs (agent/cc-debug-<segment>.txt)
#   CC_API_TIMEOUT_S=1800 Claude Code's per-call timeout (API_TIMEOUT_MS)
#   CC_RUNNER_RESTARTS=20 restarts of a runner killed by the agent's own command (claude_code_agent.py)
#   CC_OOM_MARK_S=2       sweep that marks the agent's processes oom_score_adj 1000 (memory watchdog victims first)
#   CC_IDLE_WAIT_S=300    after a segment with <= CC_IDLE_STEPS (2) model calls and no tool call, wait this x 2^(streak-1)
#                         (<= CC_IDLE_WAIT_MAX_S=1800, or until one of the agent's background jobs ends) before continuing
#   POOL_NODES            SGLang pool nodes (default: the template's; the Lite evals use 2: 8 sandbox + 2 pool nodes)
# Agent: src.rollout.claude_code_agent:LiteClaudeCode (runner src/rollout/cc_runner.py). Per trial, agent/:
#   claude-code.jsonl (stream-json transcript), cc_runner.jsonl (segments, steps, continues), steps.json, sessions/.
# Output: /groups/gai51740/aci18914wh/msl/runs/<eval name>/trials; score: python3 ~/wbq/lab/litescore.py <eval name> --of 22
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 3 ] || { sed -n '2,36p' "$0"; exit 2; }
NAME=$1; CKPT=$2; VER=$3; RUNS=${4:-3}
export PATH=/opt/pbs/bin:$PATH
umask 022
[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad eval name $NAME"; exit 2; }
if [ "$CKPT" != base ]; then [ -f "$CKPT/config.json" ] || { echo "no HF checkpoint at $CKPT"; exit 2; }; fi
if qstat -u "$USER" -f 2>/dev/null | grep -q "Job_Name = evlc-$NAME\$"; then echo "an eval job evlc-$NAME is already queued/running"; exit 1; fi
RUN_DIR=/groups/gai51740/aci18914wh/msl/runs/$NAME
[ -d "$RUN_DIR/trials" ] && { echo "$RUN_DIR/trials exists: pick a new eval name"; exit 1; }

VAL=${LITE_VALIDATE:-0}; HOURS=${AGENT_HOURS:-12}; STEPS=${MAX_ITERATIONS:-3000}; CMDMIN=${CMD_MINUTES:-30}
TV=$(python3 scripts/port/make_lite_tasks.py --validate "$([ "$VAL" = 1 ] && echo on || echo off)" --agent-hours "$HOURS" \
     --max-steps "$STEPS" --cmd-minutes "$CMDMIN" --gpu-stack "${GPU_STACK:-torch}" --rules own-work)
TASKS=$(python3 - "$TV/variant.json" "${EVAL_TASKS:-}" <<'PY'
import json, sys
ts = json.load(open(sys.argv[1]))["tasks"]; only = [t for t in sys.argv[2].split(",") if t]
bad = [t for t in only if t not in ts]
if bad: sys.exit(f"not Lite tasks: {bad}")
print(",".join(t for t in ts if not only or t in only))
PY
)
# The prepared image must exist: a trial would otherwise replay the PyTorch install (minutes, GBs) on every start.
MAIN_CHECKOUT="$(cd "$(git rev-parse --git-common-dir)/.." && pwd)"
VPY=${MSL_VENV:-$([ -x .venv/bin/python ] && echo "$PWD/.venv" || echo "$MAIN_CHECKOUT/.venv")}/bin/python
"$VPY" - "$TV" <<'PY' || { echo "build the prepared image first: qsub -P gai51740 -q R9920261300 -v RTYPE=rt_HC,TV=$TV -l select=1 -l walltime=02:00:00 scripts/port/build_lite_image.sh"; exit 1; }
import sys
from pathlib import Path
sys.path.insert(0, ".")
from src.sandbox.hpc_sandbox_env import DockerfileInfo, prepared_signature
tv = Path(sys.argv[1]); prep = Path("/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared")
sigs = {prepared_signature(DockerfileInfo(d / "environment/Dockerfile").steps, DockerfileInfo(d / "environment/Dockerfile").image)[0]
        for d in tv.iterdir() if (d / "environment/Dockerfile").is_file()}
missing = [s for s in sigs if not (prep / f"{s}.sif").is_file()]
print(f"prepared image(s) {sorted(sigs)}: {'MISSING ' + str(missing) if missing else 'ok'}")
sys.exit(1 if missing else 0)
PY
NT=$(( $(tr -cd , <<< "$TASKS" | wc -c) + 1 ))
TOTAL=$(( NT * RUNS ))
INFLIGHT=${IN_FLIGHT:-$TOTAL}; [ "$INFLIGHT" -gt "$TOTAL" ] && INFLIGHT=$TOTAL
SLOTS=8; HOSTS=${HOSTS:-$(( (INFLIGHT + SLOTS - 1) / SLOTS ))}
AGENT_S=$(python3 -c "print(int(float('$HOURS') * 3600))")
WAVES=$(( (TOTAL + INFLIGHT - 1) / INFLIGHT ))
# a trial = sandbox start + agent (AGENT_S) + verifier (<= 1 h, usually minutes): kill it 1.5 h after the agent budget
TRIAL_TO=$(( AGENT_S + 5400 ))
if [ -z "${EVAL_WALLTIME:-}" ]; then
  W=$(( WAVES * TRIAL_TO + 5400 )); EVAL_WALLTIME=$(printf '%02d:%02d:00' $(( W / 3600 )) $(( W % 3600 / 60 )))
fi
WALL=$EVAL_WALLTIME

mkdir -p "$RUN_DIR/spec" logs
SPEC=$RUN_DIR/spec
python3 - "${POOL_TEMPLATE:-configs/pool/msl-pool-q36-cc.json}" "${FLEET_TEMPLATE:-configs/sandboxhost/msl-fleet-lite-gpu.json}" \
    "$SPEC" "$NAME" "$WALL" "$HOSTS" "$SLOTS" "${POOL_NODES:-}" <<'PY'
import json, sys
pt, ft, out, name, wall, hosts, slots, pool_nodes = sys.argv[1:]
p = json.load(open(pt))
p["pool_id"] = f"msl-pool-litecc-{name}"
p["spec"]["launcher"].update(walltime=wall, name_prefix="mslpcc")
if pool_nodes:
    p["spec"]["nodes"] = int(pool_nodes)
p["_comment"] = f"generated by scripts/port/eval_lite_cc.sh for eval {name} from {pt}"
f = json.load(open(ft))
f.update(fleet_id=f"sbh-litecc-{name}", hosts=int(hosts), slots_per_host=int(slots))
f["launcher"].update(walltime=wall, name_prefix="mslsbhcc")
f["_comment"] = f"generated by scripts/port/eval_lite_cc.sh for eval {name} from {ft} (umask 022)"
json.dump(p, open(f"{out}/pool.json", "w"), indent=1)
json.dump(f, open(f"{out}/fleet.json", "w"), indent=1)
PY
chmod 644 "$SPEC/pool.json" "$SPEC/fleet.json"
tr , "\\n" <<< "$TASKS" > "$SPEC/tasks.txt"   # the scorer counts a task without a trial for a run as 0
echo "$RUNS" > "$SPEC/runs"
LLM_TO=${LLM_TIMEOUT:-$(python3 -c 'import json,sys; print((json.load(open(sys.argv[1])).get("msl") or {}).get("llm_timeout", 0))' "$SPEC/pool.json")}
SERVED=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["spec"]["served_name"])' "$SPEC/pool.json")
GEN=${MAX_GEN_TOKENS:-16384}
[ "$CKPT" = base ] && CKPT_LOG="base ($(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["policy"]["path"])' "$SPEC/pool.json"))" || CKPT_LOG=$CKPT
cat > "$SPEC/protocol.txt" <<EOF
eval $NAME: $CKPT_LOG as v$VER; tasks $TV ($NT tasks) x $RUNS runs; validate oracle $([ "$VAL" = 1 ] && echo ON || echo OFF)
agent: src.rollout.claude_code_agent:LiteClaudeCode (Claude Code ${CC_VERSION:-2.1.332}, model $SERVED via the forwarder's Anthropic shim), max steps (model calls) $STEPS, agent timeout ${AGENT_S}s, trial kill ${TRIAL_TO}s,
  auto-continue ${LITE_AUTO_CONTINUE:-1} (max ${LITE_MAX_CONTINUES:-0}, 0 = none; min remaining ${LITE_MIN_REMAINING_S:-600}s), Claude Code auto-compact, bash cap $(( CMDMIN * 60 ))s, api timeout ${CC_API_TIMEOUT_S:-1800}s, max gen tokens $GEN, egress guard ${CC_EGRESS_GUARD:-1},
  runner restarts ${CC_RUNNER_RESTARTS:-20}, oom-mark sweep ${CC_OOM_MARK_S:-2}s, idle pacing ${CC_IDLE_WAIT_S:-300}s x2^k <= ${CC_IDLE_WAIT_MAX_S:-1800}s (idle = <= ${CC_IDLE_STEPS:-2} calls, no tool)
sampling: pool request_defaults $(python3 -c 'import json,sys; print(json.dumps((json.load(open(sys.argv[1])).get("msl") or {}).get("request_defaults")))' "$SPEC/pool.json"); engine args $(python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["spec"].get("engine_args")))' "$SPEC/pool.json")
pool: $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["spec"]["nodes"])' "$SPEC/pool.json") rt_HF node(s)
sandboxes: fleet $SPEC/fleet.json ($HOSTS rt_HF hosts x $SLOTS, 1 GPU + 20 CPUs + 220 GB each), $INFLIGHT in flight; walltime $WALL
EOF
cat "$SPEC/protocol.txt"

CC_ENV=LITE_AUTO_CONTINUE,LITE_AGENT_SECONDS,LITE_MAX_CONTINUES,LITE_MIN_REMAINING_S,MAX_GEN_TOKENS,CC_MODEL,CC_EGRESS_GUARD,CC_DEBUG,CC_API_TIMEOUT_S
for k in CC_DISALLOWED_TOOLS CC_EXTRA_ARGS CC_MAX_ERRORS CC_BASH_DEFAULT_TIMEOUT_MS CC_OOM_MARK_S CC_KILL_GRACE_S CC_IDLE_WAIT_S CC_IDLE_WAIT_MAX_S CC_IDLE_STEPS; do [ -n "${!k:-}" ] && CC_ENV+=",$k"; done
env SANDBOX=hpcsb DISPATCH_AGENT=src.rollout.claude_code_agent:LiteClaudeCode LITE_VALIDATE="$VAL" \
  LITE_AUTO_CONTINUE="${LITE_AUTO_CONTINUE:-1}" LITE_AGENT_SECONDS="$AGENT_S" LITE_MAX_CONTINUES="${LITE_MAX_CONTINUES:-0}" \
  LITE_MIN_REMAINING_S="${LITE_MIN_REMAINING_S:-600}" CC_MODEL="$SERVED" CC_VERSION="${CC_VERSION:-2.1.332}" \
  CC_RUNNER_RESTARTS="${CC_RUNNER_RESTARTS:-20}" CC_EGRESS_GUARD="${CC_EGRESS_GUARD:-1}" CC_DEBUG="${CC_DEBUG:-1}" CC_API_TIMEOUT_S="${CC_API_TIMEOUT_S:-1800}" \
  DISPATCH_AGENT_ENV="$CC_ENV" DISPATCH_ENV_BUILD_MULT="${DISPATCH_ENV_BUILD_MULT:-12}" \
  LAB_DIRECTIONS="$TV/metric_directions.json" RUN_NAME="$NAME" DISPATCH_STOP_AFTER_VALIDATES=0 \
  DISPATCH_TASKS="$TASKS" DISPATCH_TASKS_DIR="$TV" SCORE_KEYS_DIR="$TV" \
  AGENT_TIMEOUT_MULTIPLIER=1 TRIAL_MAX_SECONDS="$AGENT_S" EPISODE_BUDGET=0 MAX_ITERATIONS="$STEPS" TRIAL_MAX_STEPS="$STEPS" \
  DISPATCH_TRIAL_TIMEOUT="$TRIAL_TO" DISPATCH_ROUNDS="$RUNS" DISPATCH_MAX_CONCURRENT="$INFLIGHT" DISPATCH_LAUNCH_BATCH=16 \
  LLM_TIMEOUT="$LLM_TO" CONDENSER_MAX_EVENTS=0 MAX_GEN_TOKENS="$GEN" TERMINAL_MAX_TIMEOUT=$(( CMDMIN * 60 )) \
  HPCSB_PLACE_TIMEOUT_S=7200 \
  POOL_SPEC="$SPEC/pool.json" HPCSB_FLEET_SPEC="$SPEC/fleet.json" EVAL_CKPT="$CKPT" EVAL_VER="$VER" EVAL_WALLTIME="$WALL" \
  qsub -N "evlc-$NAME" -j oe -o logs/ -P gai51740 -q R9920261300 -V -v RTYPE=rt_HC -l select=1 -l walltime="$WALL" \
  scripts/port/eval_full_job.sh
