#!/usr/bin/env bash
# Lab run on the service architecture (docs/port/README.md): sandbox fleet (rt_HC) + SGLang pool (rt_HF, router) +
# trainer (rt_HF, unchanged scripts/trainer.sh) + rollout client (rt_HC, scripts/port/rollout_client.sh).
# Ported from ~/wbq/launch_lab.sh (the lab-s1 config); every value below is an overridable default.
#
# A compatibility wrapper of the production launch CLI (python -m src.serve; scripts/serve/*.sh; docs/port/README.md
# "Production sequence"), which starts the components as independent, health-gated services in this order:
#   inference (pool + fleet + harness) -> experience (service + run) -> trainer (lend, trainer engine, trainer
#   algorithm) -> train (register + wait for ready experiences) -> dispatch (the simulated users)
#
#   scripts/port/launch_lab.sh start    # = up all (every stage, in order; idempotent)
#   scripts/port/launch_lab.sh dry-run  # (= start --dry-run) resolved settings, checks and the staged plan; no jobs
#   scripts/port/launch_lab.sh up <inference|experience|trainer|train|dispatch|all> [...]
#   scripts/port/launch_lab.sh down <dispatch|algorithm|trainer|experience|inference|all> [--services] [--drain]
#   scripts/port/launch_lab.sh status   # each component's health
#   scripts/port/launch_lab.sh stop [--drain] [--services]   # = down all
#        default: qdel client (SIGTERM: running trials are stopped, sandboxes released) and trainer
#        --drain: no new trials; the client ends once the running rounds finish, then the trainer is stopped
#        --services: also stop the fleet and the pool (they may be shared with evals: off by default)
#
# Only qsub, file writes and HTTP status calls: fine from the login node.
#
# Defaults (docs/port/README.md "Defaults and opt-outs"): the new stack. With no switch set a run is
#   TRAINER_KIND=platoon      the Trainer (platoon algorithm + miles-tinker engine) on lent pool nodes
#   DISPATCH_AGENT_KIND=external the external Harbor LabAgent (src/agents/lab_openhands_agent.py, MSL_EXT_VENV)
#   EXPERIENCE=1 + RUN_CONFIG    the experience service; credit, loss norm (experiment), version shift (-1), batch,
#                                steps, lr, KL come from the run config (configs/runs/<name>.yaml; required)
#   CAPTURE=0                    no forwarder spool (CAPTURE=1: the shadow spool, deprecated)
# Opt-out (the old path, unchanged): TRAINER_KIND=miles; DISPATCH_AGENT_KIND then defaults to installed, EXPERIENCE to
# 0 and CAPTURE to 1 (each can still be set explicitly, e.g. the C4 arm A mix: platoon + installed + EXPERIENCE=0).
# LoRA (LORA_RANK, a *_lora MEGATRON_MODEL_TYPE, or a pool spec with "msl": {"lora": true} / engine_args enable-lora):
# miles-tinker cannot push LoRA adapters to lent engines, so TRAINER_KIND=platoon is refused; set
# TRAINER_KIND=miles (never switched silently).
#
# Trainer: TRAINER_KIND (alias TRAINER_BACKEND)=miles (opt-out: scripts/trainer.sh, MILES; the client's weight watcher swaps each
# LATEST into the pool) or platoon (default; docs/port/platoon-lend.md: the pool's LEND_NODES (default: all) are lent to the run
# id BACKEND_RUN_ID (default msl-backend-$NAME) with `pool.sh lend`; a trainer engine (miles-tinker) in external mode trains and
# pushes disk-delta weights into those engines; the client runs NO weight watcher and its forwarder routes to the lent
# engines only (FWD_INCLUDE_LENT_TO). The pool spec needs "msl": {"single_key": true}. The trainer job is
# BACKEND_SCRIPT (default scripts/port/backend.pbs: the Trainer: miles-tinker engine + platoon algorithm + HF exporter, docs/port/platoon-c3.md;
# "none": lend and client only). `stop` returns the lent nodes (unlend: base policy reloaded and verified). A trainer run dir is
# tied to one trainer (<trainer run>/BACKEND): switching trainers on one run is refused.
#
# Required:  POOL_SPEC=<pool.json> (port/pool)   Optional: HPCSB_FLEET_SPEC=<fleet.json> (port/sandbox; unset = the
# client node's own pods, i.e. at most ~ its 32 cores of sandboxes)
# Optional:  HPCSB_FLEET_SPEC_GPU=<fleet.json>: a second, shared-GPU fleet (mixed pools, docs/labsel/DESIGN.md §8); it is
# started, waited for (FLEET_MIN_HOSTS_GPU, default 1), shown and stopped with the CPU fleet. The dispatcher routes the
# LAB_GPU_TASKS there.
#
# Sizing (lab mode; R = DISPATCH_MAX_CONCURRENT rounds in flight, K/M = LAB_K/LAB_M):
#   - Sandboxes: one lab round = ONE sandbox running K (then M) experiments in parallel, each training its own models.
#     Fleet capacity counts sandboxes (slots), so a lab round is far heavier than one slot: budget ~K cores and
#     LAB_MEMORY_MB (64 GB cap) per round. On rt_HC (32 cores, 320 GB) that is ~4-5 lab rounds per host, so
#     hosts >= R / 4 (and keep the fleet's slots_per_host small, ~5, or rounds pile onto one host).
#   - Engines: concurrent model sessions ~ R x K (phase 1) and R x M (phase 2). Agent sessions spend most of their
#     time in tools, so ~8-16 sessions per 9B TP1 engine keep it busy without long queues: engines >= R x K / 8.
#     lab-s1 (rollout.sh): R=8, K=M=4 -> 32 sessions on 8 engines (DP8, one node).
#   - Trainer: an update needs ROLLOUT_BATCH_SIZE (64) phase-2 segments; a round yields ~M x 2.5 segments over
#     ~2 x LAB_EXP_MAX_SECONDS. Steps/hour ~ R x M x 2.5 / (2 x round hours) / 64: R=8 -> ~0.6 steps/h at 1 h phases;
#     R=64 (16 hosts, 32 engines = 4 pool nodes) -> ~5 steps/h, above what one trainer node does at 64 x 160k tokens,
#     so raise R only until the trainer is the bottleneck (watch spool backlog vs trainer progress in `status`).
#     SPOOL_MAX_STALENESS (4) bounds how old a segment may be: with many rounds in flight keep it >= 2 x
#     (round hours x steps/hour).
#   - Client node: one `harbor run` per round in flight (+ the lab's K threads inside the sandbox, not on the client);
#     see README "Measured client limits".
set -euo pipefail
SERVE="$(cd "$(dirname "$0")/../.." && pwd)/scripts/serve/_serve.sh"
case "${1:-}" in
  start)   shift; case "${1:-}" in --dry-run) exec "$SERVE" up all --dry-run ;; "") exec "$SERVE" up all ;;
             *) echo "unknown option $1" >&2; exit 2 ;; esac ;;
  dry-run) exec "$SERVE" up all --dry-run ;;
  up|down) exec "$SERVE" "$@" ;;
  status)  exec "$SERVE" status ;;
  stop)    shift; exec "$SERVE" down all "$@" ;;
  restart-trainer) exec "$SERVE" up trainer --restart ;;   # resubmit the trainer job (it resumes); the rest keeps running
  _autostop) exec "$SERVE" _autostop ;;
  *) echo "usage: $0 start [--dry-run]|dry-run|up <stage>|down <component>|status|stop [--drain] [--services]|restart-trainer   (env: NAME, POOL_SPEC, HPCSB_FLEET_SPEC, RUN_CONFIG, ROUNDS_IN_FLIGHT, TRAINER_KIND (alias TRAINER_BACKEND), DISPATCH_AGENT_KIND, EXPERIENCE, CAPTURE, ...)"; exit 2 ;;
esac
