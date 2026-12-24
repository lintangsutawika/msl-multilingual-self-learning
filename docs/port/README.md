# MSL on services: fleet + pool + trainer + rollout client

Today one rt_HF **rollout job** (`scripts/rollout.sh`) runs everything except the trainer: SGLang (DP8), the capturing
forwarder, the weight watcher, the dispatcher and every hpc-sandbox pod. That caps a run at what one node holds
(8 lab rounds in flight for lab-s1). The port splits the job into services that scale on their own:

```
                       shared FS (/groups/.../msl/runs)
   TRAINER (rt_HF, unchanged)        rollout-<name>/spool/*.jsonl  <-- written by the client's forwarder
   scripts/trainer.sh  -------------> reads spool + weight_version
                       <------------- writes trainer-<name>/hf/step_N + LATEST
                                                    |
   ROLLOUT CLIENT (rt_HC, CPU)                      v
   scripts/port/rollout_client.sh                   weight_watcher (pool mode): LATEST -> pool hot swap,
     dispatcher: one `harbor run` per round           then rollout-<name>/weight_version
     node_forwarder (local mode, unix socket)  --HTTP-->  SGLANG POOL (N x rt_HF, 8 engines each, router)
       ^ every agent model call                           scripts/port/pool.sh, POOL_SPEC=pool.json  [port/pool]
       | pod upstream "llm" -> client socket
   SANDBOXES: local pods (HPCSB_LOCAL_SLOTS) and/or a FLEET of rt_HC hosts (HPCSB_FLEET_SPEC=fleet.json) [port/sandbox]
```

- **Client** = `scripts/rollout.sh` with `SERVE_LOCAL=0` (wrapped by `scripts/port/rollout_client.sh`, which sets the
  client defaults). Nothing in it needs a GPU. The forwarder is unchanged except for its upstream (pool router or
  `UPSTREAM_URL` instead of `127.0.0.1:$PORT`), a bigger upstream connection pool, and an optional upstream health
  check; the spool format, budget notes, token cap and score signing are the same.
- **Trainer** is unchanged: it reads `SPOOL_DIR` and `SPOOL_DIR/../weight_version` (both in the client's run dir) and
  publishes `LATEST`.
- **Pool** and **fleet** are separate workstreams (`port/pool`, `port/sandbox`); this branch codes against their
  contracts (see "Integration" below).

`SERVE_LOCAL=1` (default) keeps `scripts/rollout.sh` exactly as before (SGLang on the node), so evals
(`scripts/serve/eval_multi.sh`, `~/wbq/eval_pool.sh`) and old launch templates work unchanged.

## Terms: episode, group, group size, batch

(docs/agents/EXPERIENCE_AND_CREDIT.md §0, §3.11.) An **episode** is one agent trajectory (an experiment or a selector
run). A **group** is the episodes of ONE task produced together: an active task runs ⌈G / K⌉ concurrent lab visits of
K = `LAB_PARALLEL` experiments (training defaults to lab v2 deep, `LAB_PRESET=deep`: K = 2), each visit's slots
starting experiments back to back for the visit's lab budget (`LAB_TOTAL_SECONDS` / `LAB_TOTAL_STEPS`), and group n is
the n-th experiment of every slot (a wave). **Group size** G = `dispatch.group_size` (4). A **batch** is
B = `trainer.batch_groups` (32) groups per step (platoon's `train.batch_size` counts groups), ≈ 128 episodes. A group
closes at m = `ready.group_min_finished` (3) of G finished; the rest get `ready.straggler_grace_s` (1800 s), then are
cancelled (sandbox freed, record retracted, never trained, never a peer); hard cap `ready.group_max_s` (10800 s: close
with what finished if ≥ 2, else drop). A kept group is claimed once, whole, at close + grace (or once every member has
ended). The baseline is leave-one-out. `trainer.batch_experiences: N` (deprecated) = G 1, B N, today's behaviour.
Smoke: `scripts/port/run_groups_smoke.sh`.

## Defaults and opt-outs

Naming: the **Trainer** is one component of two parts, the **trainer algorithm** (platoon: ExperienceWorkflow,
credit estimators such as LabCredit and ContextDistill, TrainStep / stale filter, run config) and the **trainer
engine** (miles-tinker: Tinker API, Megatron, exporter). Older code, file names and logs call them **frontend** and
**backend** (`src/experience/frontend.py`, `scripts/port/backend.pbs`, `BACKEND_RUN_ID`, `<trainer run>/backend/`,
`frontend.log`); `TRAINER_KIND` is the launcher switch, `TRAINER_BACKEND` its accepted alias.


The new stack is the **default** (validated as C4 arm B, `scripts/experience/c4_arm.sh B`, `configs/runs/c4-B.yaml`).
With no switch set, the training launchers (`scripts/port/launch_lab.sh`, `run_labsel.sh`, `run_labsel_smoke.sh`,
`run_labsel_mixed_smoke.sh`) run the Trainer (platoon algorithm + miles-tinker engine) on lent pool nodes, the external Harbor
LabAgent, the experience service with `credit: lab` (`LabCreditEstimator`) and the per-experiment loss norm, all from a
run config. The lab evals (`eval_lite_lab.sh`, `eval_full.sh`) run the external LabAgent with token capture off and no
forwarder spool. Check what a launch resolves to without submitting anything:

```bash
scripts/port/run_labsel.sh dry-run              # or: scripts/port/launch_lab.sh start --dry-run
DRY_RUN=1 scripts/port/eval_lite_lab.sh <eval name> base 0
```

| Switch | Old default | New default | Opt-out |
|---|---|---|---|
| `TRAINER_KIND` | `miles` (MILES `scripts/trainer.sh` + weight watcher) | `platoon` (`scripts/port/backend.pbs`: the Trainer: miles-tinker engine + platoon algorithm on lent nodes; pool spec needs `"msl": {"single_key": true}`) | `TRAINER_KIND=miles` |
| `DISPATCH_AGENT_KIND` (training) | `installed` (in-sandbox lab runner) | `external` (`src/agents/lab_openhands_agent.py:LabAgent`, `MSL_EXT_VENV`) | `installed`; defaults to it under `TRAINER_KIND=miles` |
| `EXPERIENCE` | `0` (forwarder spool -> `SpoolWorkflow` / MILES spool reader) | `1` (experience service -> `ExperienceWorkflow`) | `0`; defaults to it under `TRAINER_KIND=miles` |
| `RUN_CONFIG` | - (settings in `SPOOL_*` / trainer env) | **required** on the default path; `run_labsel.sh`: `configs/runs/labsel1.yaml`, smokes: `configs/runs/labsel-smoke.yaml` | - (the old path reads the env) |
| credit | `SPOOL_REWARD=lab_accum` + `SPOOL_LAB_*` (engine in the trainer) | run config `credit: lab` (`LabCreditEstimator`); `engine` / `fixed` selectable in the config | `credit.estimator: engine` in the config, or the old path |
| loss norm | `SPOOL_LOSS_NORM` (platoon spool path: `experiment`) | run config `trainer.loss_norm: experiment` (the trainer algorithm sets `PLATOON_EXPERIMENT_NORM=1`) | `loss_norm: platoon` in the config |
| version shift | `SPOOL_VERSION_SHIFT` (must be -1 under miles-tinker) | run config `trainer.version_shift: -1` | - |
| `CAPTURE` (forwarder spool) | `1` | `0` on the experience path (it never reads the spool) | `CAPTURE=1` (shadow spool); stays `1` on the old path |
| lab evals `DISPATCH_AGENT_KIND` | `installed` | `external`, `DISPATCH_EXT_TOKENS=off`, `CAPTURE=0` | `DISPATCH_AGENT_KIND=installed` (then `CAPTURE` defaults to 1, as before); `DISPATCH_EXT_TOKENS=on` / `CAPTURE=1` when asked for |

`TRAINER_KIND=miles` alone gives the whole old path (installed agent, spool, MILES trainer, the `SPOOL_*`
environment). Any switch can still be set on its own: e.g. C4 arm A is `TRAINER_KIND=platoon
DISPATCH_AGENT_KIND=installed EXPERIENCE=0` (spool -> `SpoolWorkflow`). Unchanged: single-agent (non-lab) OpenHands
evals (`eval_lite.sh`, ...) and the Claude Code evals (`eval_lite_cc.sh`); the dispatcher's own fallback for a bare
invocation stays `installed` (the launchers always pass the kind).

**LoRA (the 35B) on the default path** (docs/port/lora-lending.md, merged from PR #37): a LoRA pool is lent like a
full-FT one; the trainer engine runs the miles-tinker `msl-lora` tree (`--tinker-train-mode lora`, TP2 x EP8, r16 / a32)
and pushes each adapter version with disk-lora: every lent engine `/load_lora_adapter`s it, then
`<trainer run>/adapters/current.json` names it (the forwarder sends it per call and records its version). Use the
LoRA lend pool `configs/pool/msl-pool-q36-lend.json` (per-expert layout; a multi-node copy for a full run) with
`configs/runs/labsel-35b.yaml` (lr 1e-5, KL 0: the engine refuses KL under LoRA); the smoke is
`scripts/port/run_labsel35_smoke.sh` (`labsel-35b-smoke.yaml`). The lent LoRA engines serve the base until the trainer algorithm's
first sampler save pushes adapter v1 (after the min_ready gate), so stage 3 gates on the engines answering and
`up train --wait-ready` on the launch adapter push (adapter v1 loaded on every lent engine). Refused only when the engines cannot take the adapters: a LoRA run on a pool
without `--enable-lora` engines (the old `run_q36*.sh` pools, merged-weight sync) or a shared-outer expert-LoRA pool
(`msl-pool-q36-lora.json`). The old MILES LoRA path stays: `TRAINER_KIND=miles scripts/port/run_q36lab3.sh start`.
The trainer algorithm loads the tokenizer offline from the HF hub cache: on ABCI
`~/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B` holds the snapshot's tokenizer / config files; a fresh machine
needs that entry too.

Other launchers on `launch_lab.sh` (`run_lab1-3.sh`, `run_accum*.sh`) have no single-key pool or run config: on the
default path they are refused with that message; run them with `TRAINER_KIND=miles`.

**Open decision:** `configs/runs/labsel1.yaml` `trainer.batch_experiences` is 49 (= labsel's 128 segments / ~2.6
segments per experiment, C4 arm B's equivalence); 35 is the alternative. Marked in the file.

**Deprecated (kept working, to be removed in a later PR once the default path has a full labsel run behind it):**
- `SpoolWorkflow` / `TrialWorkflow` (`src/platoon_spool/workflow.py`) and the env-driven trainer algorithm
  (`src/platoon_spool/frontend.py`): the `EXPERIENCE=0` platoon path;
- the forwarder spool (`CAPTURE=1` / `CAPTURE_DIR`), including the shadow spool next to the experience service;
- the `SPOOL_LAB_*` environment (and `SPOOL_SOURCE`, `SPOOL_VERSION_SHIFT`, `SPOOL_LOSS_NORM` outside a run config):
  replaced by the run config; `runconfig.from_env` stays as the converter for replays of old runs.
Removal order: (1) the shadow spool and `SPOOL_SOURCE=spool` once nothing compares against it; (2) `SpoolWorkflow` and
the env trainer algorithm; (3) `SPOOL_LAB_*` with the MILES path itself, once the 35B has a full run on the new stack.

## Production sequence

A launch starts its components as **independent services, in production order, each health-gated before the next**
(`python -m src.serve`, `src/serve/`; thin wrappers in `scripts/serve/`; `launch_lab.sh start` and `run_labsel*.sh`
delegate to it). Each stage is one command, idempotent (a healthy component is left alone), and exits non-zero when its
gate fails; the stages share a small typed state file, `runs/rollout-<NAME>/serve-state.json` (endpoints, job ids,
key-file paths; never a secret; the legacy `port-launch.env` is written beside it).

| # | Stage (`up <stage>`, `scripts/serve/up_<stage>.sh`) | Starts | Ready when |
|---|---|---|---|
| 1 | `inference` | SGLang pool (single key), sandbox fleet(s); checks the harness prerequisites | every engine routed and serving (`pool.sh wait`); >= `FLEET_MIN_HOSTS` fleet hosts ready; the external agent's venv imports harbor + openhands-sdk + litellm, lab tools present. Nothing is lent. |
| 2 | `experience` | experience service (its own durable rt_HC job, reused if healthy); the run (ready policy from the run config); the resolved run config | `/v1/health` answers; the run exists; `<trainer run>/run-config.yaml` written |
| 3 | `trainer` | lends the pool nodes to the run, then the trainer engine (miles-tinker, `backend.pbs` on its rt_HF node, attached to the lent engines), then the trainer algorithm (platoon) | nodes lent (drained, checked, `forward`); engine `gateway.json` ready; launch push: every lent engine reports a weight version; `algorithm.json` = connected (engine + service reachable) |
| 4 | `train` | writes `GO`: the algorithm registers (handshake: the service run's ready policy / config — `version_shift`, `max_staleness`, `critic_only_steps`, ready options `min_peers` / `window` / `peer_timeout`, kinds — must equal its run config; it sends the current policy version) and then **waits** until `trainer.min_ready` experiences are ready (default one batch), logging `n/threshold`; no step before | `algorithm.json` = registered / waiting (`--wait-ready`: blocks until `training`) |
| 5 | `dispatch` | the dispatcher (`rollout_client.sh`: forwarder + harbor runs of the external LabAgent = simulated user requests), streaming steps and rewards into the service until the threshold is met and training proceeds | client job known to PBS (`--wait`: running + `endpoint.env`). Stop / restart it alone: `down dispatch`, `up dispatch [--restart]`. Another user: `up dispatch --user U` (own rollout dir, own experience run and token file in the same service; the trainer consumes the main run only) |

Teardown (`down all`, `launch_lab.sh stop`) runs the reverse order: dispatch -> trainer algorithm (`STOP_ALGORITHM`)
-> trainer engine (qdel) + unlend -> experience (metrics; the service only with `--services`: it is durable and may serve
other runs) -> pool and fleet (only with `--services`). It also deletes leftover jobs of the run found by name
(`rollout-<NAME>[-*]`, `trainer-<NAME>`, `exp-<NAME>`). `status` shows each component's health. `up all --dry-run`
prints the resolved settings and this staged plan without touching anything.

Diagram-ready order: `[1 inference: pool + fleet + harness]` -> `[2 experience service + run]` -> `[3a lend nodes]` ->
`[3b trainer engine (miles-tinker) on the lent engines]` -> `[3c trainer algorithm (platoon) connected]` ->
`[4 register: ready policy + version; wait for min_ready]` -> `[5 dispatcher(s): users -> LabAgent trials -> steps +
rewards -> service]` -> (threshold met) -> training steps -> weight pushes to the lent engines. Teardown: 5 -> 3c -> 3b +
3a -> 2 -> 1.

Notes:
- Lending precedes the engine's start (3a before 3b): miles-tinker attaches to the lent engines' addresses when it starts
  (`rollout.json`), so "start the engine, then lend" is "lend, then start the engine attached to them".
- `TRAINER_KIND=miles` (the old path): stage 2 is a no-op (spool), stage 3 is the MILES trainer job, stage 4 a no-op.
- The PBS job bodies stay shell (`backend.pbs`, `service.pbs`, `rollout_client.sh`, `trainer.sh`); with
  `ALGORITHM_GATE=1` (set by stage 3) `backend.pbs` starts the trainer algorithm only on `START_ALGORITHM`.
- Possible later steps (not now): a full orchestrator (restart policies, one supervisor for every component), and
  registering endpoints in the experience service (service discovery instead of the state file).

## Order of operations

`scripts/port/launch_lab.sh start` (login node is fine: it only qsubs, writes files and polls status):

1. Fleet (if `HPCSB_FLEET_SPEC`): `sandboxhost start --spec fleet.json --no-wait` (idempotent).
2. Pool: `scripts/port/pool.sh start`, then wait until `pool.sh status` succeeds (router serving), up to `POOL_WAIT`.
3. Fleet: wait until `FLEET_MIN_HOSTS` hosts report `ready`, up to `FLEET_WAIT`.
4. qsub the trainer and the client (rt_HC, `rollout_client.sh`). Default: the experience service job (if not up), the
   run in it, `pool.sh lend`, then `scripts/port/backend.pbs` (rt_HF; miles-tinker + `src.experience.frontend` on the
   resolved run config). `TRAINER_BACKEND=miles`: `scripts/trainer.sh` (rt_HF, lab-s1 settings).
   Job ids and the resolved switches go to `runs/rollout-<NAME>/port-launch.env` for `status`/`stop`/`restart-trainer`.

The client then: refuses a run dir another live job owns -> waits for the upstream (`/health`, UPSTREAM mode) ->
starts the forwarder (unix socket `/dev/shm/msl-<job>-<run>/llm.sock` for pods + `127.0.0.1:PORT+200` for host-side
checks) -> writes `endpoint.env` (0600) -> probe through the forwarder (model list, tool call, spool record) ->
weight watcher (if `LATEST_FILE`) -> dispatcher.

Pool and trainer can start in either order: the pool starts on the base model (or whatever policy it serves), and the
watcher swaps it to the trainer's `LATEST` when that appears. **Stamping**: the forwarder stamps each spool record with
`RUN_DIR/weight_version`, which the watcher writes after a swap completes; with several engines a swap is not atomic,
so a few calls around a swap carry the previous version (as before with DP8, but now across nodes).

## Stopping

| what | how | effect |
|---|---|---|
| everything except services | `launch_lab.sh stop` | qdel client: SIGTERM -> dispatcher SIGTERMs every running trial (harbor stops its sandbox, local or on a fleet host), waits `DISPATCH_STOP_GRACE` (60 s), kills stragglers; then forwarder/watcher stop, `endpoint.env` and `/dev/shm` dir removed. Then qdel trainer. |
| drain | `launch_lab.sh stop --drain` (or `touch runs/rollout-<NAME>/STOP`) | no new rounds; running rounds finish and are trained on; the client job exits by itself; then the trainer is stopped. |
| services too | add `--services` | `pool.sh stop` and `sandboxhost stop`. Off by default: pool and fleet may be shared with evals. |

A fleet host stops sandboxes whose lease lapses (900 s without an op), so a client killed with SIGKILL leaks
sandboxes for at most ~15 min.

## Env knobs

Client (`rollout_client.sh` / `rollout.sh`; all other rollout.sh knobs pass through):

| knob | default | meaning |
|---|---|---|
| `SERVE_LOCAL` | 1 in rollout.sh, 0 in the client | 0 = no local SGLang |
| `POOL_SPEC` | - | pool.json; forwarder and watcher resolve router / engines from it [port/pool] |
| `UPSTREAM_URL` | - | any OpenAI-compatible server (no `/v1`) when there is no pool: one remote SGLang, the stub |
| `UPSTREAM_API_KEY_FILE`, `UPSTREAM_ADMIN_KEY_FILE` | - | its keys; the admin key enables the watcher against it |
| `UPSTREAM_HEALTH_PATH` | `/health` when SERVE_LOCAL=0 | the forwarder's `/health` reports `bridge_connected=false` while the upstream is down, so the dispatcher holds new trials |
| `FWD_MAX_CONNECTIONS` | 2048 | forwarder's concurrent upstream calls (httpx default was 100: queued calls timed out as 502s past 100 in flight) |
| `HPCSB_FLEET_SPEC`, `HPCSB_LOCAL_SLOTS` | -, 0 with a fleet | sandboxes on a fleet / on the client node [port/sandbox] |
| `HPCSB_MAX_STARTING` | 8; with a fleet hosts x 16 + local | client-wide cap on trials between "start sandbox" and "agent set up" (start_gate). Left at 8 with a fleet it would serialize all fleet starts through 8 slots |
| `DISPATCH_MAX_CONCURRENT` | 2 (launcher: `ROUNDS_IN_FLIGHT`=8) | trials (lab rounds) in flight |
| `DISPATCH_LAUNCH_BATCH` | 0 = no limit (launcher: 16) | launches per dispatcher tick; spreads a burst of harbor starts |
| `DISPATCH_TICK`, `DISPATCH_STATUS_SECS` | 15, 300 | loop period; a `status:` line in dispatch.log |
| `DISPATCH_STOP_GRACE` | 60 | seconds trials get after SIGTERM |
| `MSL_VENV`, `MSL_DOTENV` | the checkout's `.venv`/`.env`, else the main checkout's (worktrees) | python env for forwarder/probe/watcher/dispatcher/harbor, and the verifier keys file |
| `PORT` | 30010 | forwarder TCP port is PORT+200 (127.0.0.1); give concurrent clients on one node different PORTs |

Launcher (`launch_lab.sh`; the stack switches are in "Defaults and opt-outs": `TRAINER_BACKEND`, `DISPATCH_AGENT_KIND`,
`EXPERIENCE`, `RUN_CONFIG`, `CAPTURE`): `NAME` (runs `rollout-<NAME>`, `trainer-<NAME>`), `POOL_SPEC`, `HPCSB_FLEET_SPEC`,
`ROUNDS_IN_FLIGHT`, `LAB_K`, `LAB_M`, `LAB_EXP_MAX_ITER`, `LAB_EXP_MAX_SECONDS`, `LAB_MEMORY_MB`, `NUM_ROLLOUT`,
`ROLLOUT_BATCH_SIZE`, `GLOBAL_BATCH_SIZE`, `LR`, `SPOOL_MAX_STALENESS`, `SEED`, `POOL_WAIT`, `FLEET_WAIT`,
`FLEET_MIN_HOSTS`, `WALLTIME`, `EXCLUDE`, `TASKS`, `DIRECTIONS`.

## Monitoring

- `scripts/port/launch_lab.sh status`: job states, the dispatcher's last `status:` line (running/started/done,
  paused/held/draining), forwarder log tail, spool file count, weight_version, finished rounds, trainer progress,
  `LATEST`, pool and fleet status.
- Client logs: `logs/rollout-<client job>/` - `dispatch.log` (`start`/`done` per trial, `status:` every 5 min,
  `LAUNCH FAILURES`, `relay down` = upstream down), `forwarder.log` (`upstream ... DOWN/back up`, capture failures),
  `weight_watcher.log` (swaps), `probe.json`.
- Per trial: `runs/rollout-<NAME>/dispatch_logs/<trial>.log` (harbor), `trials/<trial>/<trial>__*/` (result.json,
  agent/, verifier/), `spool/<trial>[-p<phase>e<k>].jsonl`.
- Trainer: `logs/trainer-<job>.progress`, W&B (`batch/own_reward` is the real reward in critic-free runs).

## Sizing

R = rounds in flight (`ROUNDS_IN_FLIGHT` = `DISPATCH_MAX_CONCURRENT`), K/M = experiments per phase.

- **Sandboxes.** A lab round is ONE sandbox running K (then M) experiments in parallel, each training models. Fleet
  slots count sandboxes, so budget per round ~K cores and up to `LAB_MEMORY_MB` (64 GB cap): ~4-5 rounds per rt_HC
  host (32 cores, 320 GB) -> hosts >= R/4, with a small `slots_per_host` (~5) for a lab fleet. (Non-lab trials are
  one agent each: the harnessforge rule of ~96 mostly-idle sandboxes per host applies.)
- **Engines.** Concurrent sessions ~ R x K. ~8-16 agent sessions per 9B TP1 engine; engines >= R x K / 8.
  lab-s1: 8 rounds x 4 = 32 sessions on 8 engines.
- **Trainer.** One update = `ROLLOUT_BATCH_SIZE` (64) phase-2 segments; a round gives ~M x 2.5 segments per
  ~2 x `LAB_EXP_MAX_SECONDS`. Raise R until the spool backlog grows faster than the trainer consumes it.
- **Client node.** See "Measured client limits": the client is not the bottleneck for hundreds of rounds.

MEASURED

## Integration with port/pool and port/sandbox (open items)

Joint end-to-end smoke (2026-11-27, `NAME=lab-port-smoke`, all four services together, launched with
`scripts/port/launch_lab.sh start` from the login node):

- Specs: pool `configs/pool/msl-pool-1node-smoke.json` (1 x rt_HF, PBS launcher; `msl-pool-smoke.json` uses the
  local launcher and is refused outside a job), fleet `configs/sandboxhost/msl-fleet-joint-smoke.json` (2 rt_HC hosts
  x 3 slots), `ROUNDS_IN_FLIGHT=6 LAB_K=2 LAB_M=2 LAB_EXP_MAX_ITER=30 LAB_EXP_MAX_SECONDS=900`, trainer
  `ROLLOUT_BATCH_SIZE=GLOBAL_BATCH_SIZE=8 NUM_ROLLOUT=3 SAVE_INTERVAL=1 KEEP_CKPT=1`, `WANDB_MODE=disabled`.
- Times: fleet hosts ready ~1 min; pool job queued 5.5 min (rt_HF full), then serving 3.7 min after it started;
  client probe ok 37 s after start; first sandbox on a fleet host in 41-55 s; lab rounds 408-1565 s; trainer step
  (train) 18-37 s + HF export ~40 s; watcher swap 24-42 s (8/8 engines, staggered); publish -> pool at new version
  ~70-100 s.
- Data: 1047 captured calls by v3, all with prompt/response ids + aligned logprobs, `weight_version_source: engine`
  over all 8 engines; versions 0/1/2/3 = 763/209/239/276. Calls started after a swap completed: all at the new
  version; a few started during a swap already carry it (first stagger phase). Floor never above a record's version;
  no session's version went down. Trainer rollouts used weights of steps [0], [0, 1], [0, 1, 2].
- Stop: `launch_lab.sh stop --services` -> client SIGTERM stopped 6 running trials in 5 s (0 killed), pool stopped,
  fleet stopped (14 pods started, 14 stopped, 0 lease expiries); no jobs left.

Open: lab store records are attributed by location (cwd or the submission's directory), not by the experiment that
ran the command, so a phase-2 experiment validating a phase-1 directory's file creates a record tagged `p1e<k>`
(seen in the smoke); and a phase-2 session's forwarder-observed score of a copied phase-1 file counts toward its R
(only store records drop phase-2 scores equal to phase-1 ones).

## KL to the reference on the platoon port (C2)

MSL's miles trainer adds `--use-kl-loss --kl-loss-coef 0.01 --kl-loss-type low_var_kl` (9B, `KL_COEF` in
`scripts/trainer.sh`). On the platoon port the **trainer engine** (miles-tinker: Tinker API server + Megatron trainer +
weight push) provides it in full fine-tuning mode, and the **trainer algorithm** (platoon) supplies the per-token weights:

- Trainer engine: `~/hf-dev/train/miles-tinker-msl`, branch `msl-kl` (the deployed `miles-tinker-dppo` tree + KL).
  Flags `--tinker-kl-coef 0.01 --tinker-kl-type low_var_kl` (through MHO's harnessforge, `gateway.extra_args`;
  "gateway" is MHO's name for the Trainer job). The starting weights stay in pinned CPU memory and are swapped in for
  one forward-only pass per `forward_backward`; each loss but `cross_entropy` adds
  `coef * sum_t w_t * low_var_kl_t`, with `w_t` = the datum's `loss_fn_inputs["weights"]`. Metrics: `kl:sum`,
  `kl_token_sum:sum`, `kl_tokens:sum` per request, `kl_ref/{passes,time_s,swap_time_s}` per optim step.
- Trainer algorithm: platoon does not send `weights` with policy-gradient losses, and the trainer engine refuses a KL request
  without them. `platoon-kl-weights.patch` (superseded by `platoon-loss-weights.patch`, see below) sends
  `weights = action mask * advantage scale` when `PLATOON_SEND_LOSS_WEIGHTS=1`, so the penalty is normalized like the
  policy-gradient term, as miles reduces both with the same `sum_of_sample_mean`. Depth-weighting transforms are not
  reflected in the weights.
- Checked 2026-12-18: on the Qwen3.5-4B smoke, KL was 0 at step 0 and > 0 after updates. The ref pass added about 30-45 %
  to the trainer engine's fwd/bwd time on the 9B. Qwen3.5-9B with KL on fits 128k tokens at TP4, CP1 (4 GPUs, DP1, peak
  about 131 GB per GPU). TP2 fits 64k but not 128k.

## Loss normalization parity (trainer algorithm, `SPOOL_LOSS_NORM`)

MSL's miles trainer reduces the loss per experiment: each segment's token sum is divided by its experiment's
trained tokens in the batch (`rollout_id` = experiment, miles' `rollout_mask_sums`) and the batch by the global
batch size G, for the policy-gradient and KL terms alike. platoon by default divides each microbatch by its own
action tokens instead.

- `SPOOL_LOSS_NORM=experiment` (`src/platoon_spool/workflow.py`): each datum carries `weights = mask / (G * N_e)`
  and `advantages = A * weights`. G = `SPOOL_NORM_BATCH` (default 128, MSL's `GLOBAL_BATCH_SIZE`); a step's
  batch is the first G claims of its ready list, i.e. MSL's batch when platoon trains `batch_size: G` datums per
  step.
- The trainer algorithm must send the datums as they are: apply `platoon-loss-weights.patch` and set
  `PLATOON_PRENORMALIZED_DATUMS=1` (the workflow refuses to start otherwise). The trainer engine's KL term
  (`--tinker-kl-coef`) reads the same weights. The patch also keeps `PLATOON_SEND_LOSS_WEIGHTS=1` (platoon's own
  normalization, sent as weights for the KL term) and supersedes `platoon-kl-weights.patch`.
- Parity: `tests/accum/test_platoon_norm.py` (weights against the MILES adapter's batch and rollout ids) and, in
  miles-tinker-msl, `test_per_experiment_normalization_matches_miles_rollout_means` (loss and gradient equal to
  miles' reducer, PPO + KL, several segments per experiment).
