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

## Order of operations

`scripts/port/launch_lab.sh start` (login node is fine: it only qsubs, writes files and polls status):

1. Fleet (if `HPCSB_FLEET_SPEC`): `sandboxhost start --spec fleet.json --no-wait` (idempotent).
2. Pool: `scripts/port/pool.sh start`, then wait until `pool.sh status` succeeds (router serving), up to `POOL_WAIT`.
3. Fleet: wait until `FLEET_MIN_HOSTS` hosts report `ready`, up to `FLEET_WAIT`.
4. qsub the trainer (rt_HF, `scripts/trainer.sh`, lab-s1 settings) and the client (rt_HC, `rollout_client.sh`).
   Job ids go to `runs/rollout-<NAME>/port-launch.env` for `status`/`stop`.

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

Launcher (`launch_lab.sh`): `NAME` (runs `rollout-<NAME>`, `trainer-<NAME>`), `POOL_SPEC`, `HPCSB_FLEET_SPEC`,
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
`scripts/trainer.sh`). On the platoon port the **backend** (miles-tinker: Tinker API server + Megatron trainer +
weight push) provides it in full fine-tuning mode, and the **frontend** (platoon) supplies the per-token weights:

- Backend: `~/hf-dev/train/miles-tinker-msl`, branch `msl-kl` (the deployed `miles-tinker-dppo` tree + KL).
  Flags `--tinker-kl-coef 0.01 --tinker-kl-type low_var_kl` (through MHO's harnessforge, `gateway.extra_args`;
  "gateway" is MHO's name for the backend job). The starting weights stay in pinned CPU memory and are swapped in for
  one forward-only pass per `forward_backward`; each loss but `cross_entropy` adds
  `coef * sum_t w_t * low_var_kl_t`, with `w_t` = the datum's `loss_fn_inputs["weights"]`. Metrics: `kl:sum`,
  `kl_token_sum:sum`, `kl_tokens:sum` per request, `kl_ref/{passes,time_s,swap_time_s}` per optim step.
- Frontend: platoon does not send `weights` with policy-gradient losses, and the backend refuses a KL request
  without them. `platoon-kl-weights.patch` (superseded by `platoon-loss-weights.patch`, see below) sends
  `weights = action mask * advantage scale` when `PLATOON_SEND_LOSS_WEIGHTS=1`, so the penalty is normalized like the
  policy-gradient term, as miles reduces both with the same `sum_of_sample_mean`. Depth-weighting transforms are not
  reflected in the weights.
- Checked 2026-12-18: on the Qwen3.5-4B smoke, KL was 0 at step 0 and > 0 after updates. The ref pass added about 30-45 %
  to the backend's fwd/bwd time on the 9B. Qwen3.5-9B with KL on fits 128k tokens at TP4, CP1 (4 GPUs, DP1, peak
  about 131 GB per GPU). TP2 fits 64k but not 128k.

## Loss normalization parity (frontend, `SPOOL_LOSS_NORM`)

MSL's miles trainer reduces the loss per experiment: each segment's token sum is divided by its experiment's
trained tokens in the batch (`rollout_id` = experiment, miles' `rollout_mask_sums`) and the batch by the global
batch size G, for the policy-gradient and KL terms alike. platoon by default divides each microbatch by its own
action tokens instead.

- `SPOOL_LOSS_NORM=experiment` (`src/platoon_spool/workflow.py`): each datum carries `weights = mask / (G * N_e)`
  and `advantages = A * weights`. G = `SPOOL_NORM_BATCH` (default 128, MSL's `GLOBAL_BATCH_SIZE`); a step's
  batch is the first G claims of its ready list, i.e. MSL's batch when platoon trains `batch_size: G` datums per
  step.
- The frontend must send the datums as they are: apply `platoon-loss-weights.patch` and set
  `PLATOON_PRENORMALIZED_DATUMS=1` (the workflow refuses to start otherwise). The backend's KL term
  (`--tinker-kl-coef`) reads the same weights. The patch also keeps `PLATOON_SEND_LOSS_WEIGHTS=1` (platoon's own
  normalization, sent as weights for the KL term) and supersedes `platoon-kl-weights.patch`.
- Parity: `tests/accum/test_platoon_norm.py` (weights against the MILES adapter's batch and rollout ids) and, in
  miles-tinker-msl, `test_per_experiment_normalization_matches_miles_rollout_means` (loss and gradient equal to
  miles' reducer, PPO + KL, several segments per experiment).
