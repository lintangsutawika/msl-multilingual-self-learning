# Inference pool + weight sync (port/pool)

Moves MSL inference off the rollout node's GPUs into a pool of SGLang engines on any number of rt_HF nodes,
behind one sglang-router, with the trainer's checkpoints hot-swapped into every engine. The pool code is
harnessforge's (`harnessforge.pool`), vendored unmodified in `third_party/harnessforge/` (provenance and
hashes in `third_party/harnessforge/SOURCE`). MSL adds API keys, integer weight versions and per-call
version recording.

```
 trainer (MILES) --hf/step_N + LATEST--> weight_watcher (POOL_SPEC) --update_weights_from_disk--> all engines
                                                                                                     ^
 agents --> node_forwarder (POOL_SPEC) --/v1/chat/completions, sticky per trial--> engine i ----------+
                 |  records token ids, logprobs, the serving engine's weight_version
                 +--> <run>/spool/<trial>.jsonl  --> trainer (spool_rollout, SPOOL_MAX_STALENESS)
 other clients (evals) --> sglang-router (node 0, cache_aware) --> engines
```

## Interface (contract)

| what | value |
|---|---|
| env | `POOL_SPEC=<path to pool spec json>` (forwarder, weight watcher, `pool.sh`) |
| CLI | `scripts/port/pool.sh {start [--no-wait] [--from-latest <LATEST>] \| status [--json] \| stop \| load <hf_dir> <version> [--no-drain] [--no-stagger] [--version-file F] \| versions \| resync \| wait \| endpoint}` |
| forwarder env | `POOL_SPEC`; optional `POOL_ROUTING=engine\|router` (default engine), `UPSTREAM_URL`, `ENGINE_WEIGHT_VERSION` |
| watcher env | `POOL_SPEC`, `LATEST_FILE`, `WEIGHT_VERSION_FILE` (optional copy of the floor), `POLL_SECS`, `POOL_NO_DRAIN`, `POOL_NO_STAGGER` |
| spec | `configs/pool/msl-pool.json` (production, PBS, 2 x rt_HF), `configs/pool/msl-pool-smoke.json` (1 node, local launcher, for a single interactive job) |
| state | `<state_root>/<pool_id>/` = `/groups/gai51740/aci18914wh/msl/pools/msl-pool/`: `pool.json`, `router.json` (endpoint), `nodes/<i>.json`, `logs/` (agent, engines, router), `weight_version` (floor, see below) |
| keys | `<state_root>/.keys/<pool_id>/{api_key,admin_api_key}`, fresh per `start`, mode 600 in a 700 dir, deleted by `stop`. Never printed. |
| endpoint | `pool.sh endpoint` -> `http://<node0 10.0.x.y>:30000/v1` (needs the API key) |

`pool.sh` runs the controller with `~/.local/bin/python3.12` (stdlib only). The controller only submits jobs
and makes HTTP calls, so it can run on the login node or in any job. `start` blocks until the router serves
every engine (use `--no-wait` + `wait` otherwise).

## Spec (`configs/pool/msl-pool.json`)

Same engine as `scripts/rollout.sh` today (miles.sif, SGLang 0.5.20.dev56, sglang-router 0.3.2):

- model: base Qwen3.5-9B snapshot `c202236235762e1c871ad0ccb60c8ee5ba337b9a` (policy id `"0"`; `base_model` =
  the same snapshot, so engines always load the base tokenizer/chat template, also after a restart on a
  later checkpoint).
- `tp: 1`, `gpus_per_node: 8` -> 8 engines per node (rollout.sh today: one server, DP 8 or DP 4 with
  `train_node.sh`). `nodes: 2` by default; scale with `spec.nodes`.
- engine args: `--tool-call-parser qwen3_coder`, `--context-length 262144`, **no** reasoning parser, the model's
  own chat template, auto `mem-fraction-static` (0.835 on H200, as now), plus `--enable-metrics` (the pool reads
  running/queued from `/metrics`). `--served-model-name qwen3.5-9B` (= dispatch.py's default `--model`; SGLang
  does not check the name anyway).
- sampling: nothing server side (SGLang `sampling_defaults=model`, as now); agents send their own.
- auth: engines get `--api-key` (all `/v1`, `/generate`, `/model_info`) and `--admin-api-key`
  (`/update_weights_from_disk` and other admin routes) through `src/pool/keyed_launch.py`, so keys are neither in
  `pool.json` nor in the agent log. `/health` and `/metrics` are open (SGLang exempts them), which the node
  agent and the router need. The router itself runs without a key and forwards the client's `Authorization`
  header (`"msl": {"router_api_key": true}` passes `--api-key` to the router too).
- launcher: PBS, queue R9920261300, account gai51740, `-v RTYPE=rt_HF`, walltime 72 h, job names
  `mslp-<pool_id>-<i>`.
- binds `/groups` (checkpoints) and an empty dir over the SIF's `/root` (harnessforge: SGLang's Megatron import
  otherwise dies with PermissionError). The miles SIFs rebuild `PYTHONPATH` in their `%environment`, so the
  controller passes `APPTAINERENV_PYTHONPATH` / `SINGULARITYENV_PYTHONPATH` for the vendored harnessforge.

## Forwarder (`src/relay/node_forwarder.py`)

Unchanged without `POOL_SPEC`/`UPSTREAM_URL` (single node: `VLLM_LOCAL_URL`, version from
`WEIGHT_VERSION_FILE`, records byte-identical to before).

With `POOL_SPEC`:
- routing (`POOL_ROUTING`, default `engine`): the forwarder sends each call **directly to a pool engine**, read
  from `nodes/<i>.json` (ready engines of fresh, ready, not-lent nodes, same rule as harnessforge; nodes lent to
  this run's miles-tinker backend with `FWD_INCLUDE_LENT_TO`, see `docs/port/platoon-lend.md`), re-read
  every 10 s. A trial sticks to one engine (its prefix cache); a new trial goes to the engine with the fewest
  calls in flight, then the fewest active trials. On a connection error the engine is skipped for 30 s, the
  trial moves and the call is retried once. **Why not the router:** sglang-router 0.3.2 drops
  `response_token_ids` from chat-completion responses (prompt ids, logprobs and metadata survive), so captured
  calls through the router have no response ids (`ids_logprobs_aligned: false`, unusable for training; seen in
  the first smoke run). `POOL_ROUTING=router` sends everything through `router.json`'s URL (fine for evals /
  `CAPTURE_DIR` unset). The router stays up for other clients (`pool.sh endpoint`).
- `BACKEND_API_KEY` defaults to the pool's key file (re-read, so a pool restart with new keys is picked up);
  `WEIGHT_VERSION_FILE` defaults to the pool's floor file. Records get `upstream` (the engine URL) as well.
- per-call version: SGLang returns the version of the engine that served the call in every chat completion
  (`response.metadata.weight_version`; it is the engine's `--weight-version` / the `weight_version` of its last
  `update_weights_from_disk`). The forwarder records it as `weight_version` and `weight_version_end`, plus
  `weight_version_source: "engine"` and `weight_version_floor: [floor at start, floor at end]`. SGLang also returns
  per-token spans (`metadata.weight_versions: [{version, start, end}]`); if a call ever spans two versions the
  oldest is recorded. If a response has no integer version it falls back to the floor file
  (`weight_version_source: "floor"`).
- `UPSTREAM_URL=<base>` instead points at any server (also records engine versions; `ENGINE_WEIGHT_VERSION=0`
  turns that off).

Why the engine's version is exact: SGLang holds a reader lock on the model for the whole request
(tokenize -> last token) and `update_weights_from_disk` takes the writer lock, so a request runs entirely on one
set of weights; `meta_info.weight_version` is filled from the engine's current version when the response is
built, which (with drain) is the version that generated it. (The version string is updated right after the
writer lock is released; a request would have to start *and finish* in that gap to be labelled with the old
version, which would only over-estimate its staleness.)

## Weight sync (`src/rollout/weight_watcher.py`)

Single-node mode unchanged. With `POOL_SPEC` (plus `LATEST_FILE`, optional `WEIGHT_VERSION_FILE`, `POLL_SECS`):

1. LATEST `{"version": N, "path": hf/step_*}` newer than the pool's version (`pool.json` policy id) ->
   `msl_pool.load()` (harnessforge `SGLangPool.load` bookkeeping + `_swap`, drain=True): `pool.json` records the
   target first (an engine that restarts mid-swap comes up on it), then the engines get
   `POST /update_weights_from_disk {model_path, weight_version: "N", flush_cache, abort_all_requests: false}`,
   each verified through `/model_info`. **Staggered** (default): one engine per node first, then all others in
   parallel. The first read pulls the export from /groups into the node's page cache; the rest load from
   memory. Smoke: 8 engines at once 107 s (8 x 17 GB (34 shards) from /groups at ~1.2 GB/s aggregate), staggered 21.8 s
   (10.5 s + 11.4 s). `POOL_NO_STAGGER=1` / `pool.sh load --no-stagger` = all at once.
2. Then the floor = min(weight_version over all engines) is written to `<pool>/weight_version` and to
   `WEIGHT_VERSION_FILE` (e.g. `<run>/weight_version`, which the trainer logs as "rollout serving step").
3. Every other poll: `resync` swaps engines whose version differs from the pool's (an engine that restarted
   or became ready during a swap on the old weights) and rewrites the floor. A failed swap is retried this
   way (the pool version already names the target).
4. Self-check: prompt logprobs of a fixed text on one engine before/after; logs max |Δ logprob|.

**Drain, not abort.** `drain=True` (default) lets in-flight agent calls finish on the old weights and makes
new calls to that engine wait for the swap; nothing is aborted (an aborted call would return a truncated
response to the agent, i.e. a wasted or corrupted step). Cost: a swap takes as long as the longest in-flight
call on any engine (up to `MAX_GEN_TOKENS`), during which that engine serves nothing - the same behaviour as
the single-node watcher today (`abort_all_requests: false`). `POOL_NO_DRAIN=1` / `pool.sh load --no-drain` aborts
instead.

**Staleness accounting with non-atomic swaps.** Engines swap independently, so during a swap different
engines serve different versions. The spool stays correct because:
- each record carries the version of the engine that produced it (exact), so `step - weight_version` in
  `spool_rollout.py` is exact per call;
- the floor file only moves to N after every engine has been verified at N, so a record that falls back to it
  is never labelled newer than its weights (staleness is over-, never under-estimated);
- versions only go up per engine (LATEST is monotone; `resync` only moves lagging engines to the pool's
  version). Within one trial, consecutive calls can hit two engines on different versions during the few
  seconds of a swap only if the trial was moved (engine down); the forwarder keeps a trial on one engine
  otherwise. `spool_rollout` takes `min()` over a segment's versions, so such a segment is judged by its
  oldest call.
- a pool (re)started mid-run should start on the trainer's current checkpoint (`pool.sh start --from-latest
  <trainer run>/LATEST`), otherwise it serves the base model as version 0 until the watcher's first swap (those
  calls are labelled 0, correctly, and dropped as stale).

## Running it (integrator)

```bash
cd ~/msl-port-pool
POOL_SPEC=configs/pool/msl-pool.json scripts/port/pool.sh start [--from-latest <trainer run>/LATEST]  # 2 x rt_HF, blocks
POOL_SPEC=configs/pool/msl-pool.json scripts/port/pool.sh status
# rollout side (no local SGLang): forwarder + watcher with the pool
POOL_SPEC=... LOCAL_SOCKET=... LOCAL_PORT=... RELAY_SECRET=... CAPTURE_DIR=<run>/spool \
  WEIGHT_VERSION_FILE=<run>/weight_version MAX_GEN_TOKENS=16384 \
  uv run --with websockets --with httpx --with aiohttp python src/relay/node_forwarder.py
POOL_SPEC=... LATEST_FILE=<trainer run>/LATEST WEIGHT_VERSION_FILE=<run>/weight_version \
  uv run --with httpx python src/rollout/weight_watcher.py
POOL_SPEC=... scripts/port/pool.sh load <hf_dir> <version>    # manual swap (same code path)
POOL_SPEC=... scripts/port/pool.sh stop
```

Smoke test: `scripts/port/smoke_pool.sh` inside one interactive rt_HF job (uses `msl-pool-smoke.json`, local
launcher); results below.

## Smoke test results

One interactive rt_HF job (3078477, hnode115, 2026-11-27 03:28-04:13), `scripts/port/smoke_pool.sh`, pool
`msl-pool-smoke` = 1 node x 8 TP1 engines, base Qwen3.5-9B (v0), swap target
`/groups/gai51740/aci18914wh/msl/runs/trainer-lab-s1-with-forecasting/hf/step_17` as **v18** (its LATEST version).
Logs: `/groups/gai51740/aci18914wh/msl/runs/pool-smoke/{logs/,forwarder.log,weight_watcher.log,spool/}`, pool
state (engine/agent/router logs) under `/groups/gai51740/aci18914wh/msl/pools/.stopped/msl-pool-smoke-*`.

| check | result |
|---|---|
| `pool.sh start` (local launcher) | 8/8 engines routed after 126-155 s (first start 201 s, cold /home cache); `start --from-latest` (v18 export) 111 s, all engines report 18 |
| forwarder (local mode, `POOL_SPEC`) + 8 agent-like calls, task prompt replayed (decoded) from `rollout-lab-s1-with-forecasting/spool/20-newsgroups-ciphertext-challenge__1126184341r0-p1e1.jsonl`, OpenHands-style tools, half multi-turn with tool output + `score=` | 8/8 `finish_reason: tool_calls` (parsed `terminal` calls); 8 spool records, all with prompt ids (mean 1663), response ids (mean 125) aligned with logprobs, `weight_version: 0` (`source: engine`); 4 validate scores seen; client responses carry no token ids |
| first run through the **router** (before engine routing) | 787 calls, every record `response_token_ids: null` (`ids_logprobs_aligned: false`) -> router drops them; engine direct returns them (`smoke1-router-mode.log`) |
| hot swap under traffic: 16 client loops for 150 s, weight watcher (`POOL_SPEC`, `POLL_SECS=5`) on a LATEST `{"version": 18, ...}` | run A: load 21.8 s (stagger phases 10.5 + 11.4 s), 4530 calls, 0 errors, 0 aborted (`finish`: tool_calls/stop); run B: 25.4 s (7.6 + 17.8 s), 4427 calls, 0 errors (2 `length`) |
| per-call versions across the swap | every record has an integer engine version (0 or 18), 0 bad records; calls started after the watcher's "swapped" line: 3105/3105 and 2979/2979 at v18; started before: 1260 v0 + 165 v18 (A), 1193 v0 + 255 v18 (B) (engines of the first stagger phase); `weight_version_floor[0] > weight_version` never (floor never ahead of an engine) |
| after the swap | `pool.sh versions`: 8/8 engines 18, pool version 18, floor 18; run `weight_version` file 18; 8 new calls all recorded v18; self-check max abs delta logprob 0.15 on 34 tokens (weights did change) |
| single-node mode, no `POOL_SPEC` (forwarder -> one engine, `WEIGHT_VERSION_FILE`=7) | 4 records, version 7 from the file, no new fields (unchanged behaviour) |
| swap all 8 at once (no stagger) | 107.4 s cold (first run, through router); 34.7 s with the export already in page cache |
| `pool.sh stop` | GPUs freed, no sglang processes left (after the local-launcher orphan fix, below) |

## Open issues / notes for the integrator

- **The router is not on the data path for captured calls** (it drops `response_token_ids`). Load balancing is
  the forwarder's (sticky per trial, least in flight). With several forwarders (several rollout jobs) on one
  pool each balances only its own calls; fine for one rollout service, revisit if there are many.
- **Swap latency under real agent traffic.** Drain makes each engine wait for its longest in-flight call
  before loading (MAX_GEN_TOKENS 16384 at ~50-100 tok/s = up to minutes), and new calls to that engine wait
  too. The smoke's calls were short (max_tokens 768), so drain cost ~0 there. This is the same semantics as
  the single-node watcher today; an in-place alternative (SGLang `pause_generation`/`continue_generation` +
  per-token `weight_versions` spans, already recorded as min) is possible but not implemented.
- **Open control surfaces on the compute network.** Engines bind 0.0.0.0 with API/admin keys; `/health`,
  `/metrics` are open (SGLang). The sglang-router binds 0.0.0.0 without auth, including its worker-management
  API (`POST /workers`): anyone on the ABCI compute network could register a worker with it. That only
  affects `POOL_ROUTING=router` clients; the forwarder's default engine routing does not use the router.
  (Router `--control-plane-api-keys` would fix it but the harnessforge node agent calls `/workers` without a
  key; would need a vendored patch.)
- **Keys in logs.** SGLang prints `server_args` (both keys) into `logs/node*-engine*.log`; `pool.sh start`
  makes `state_root` mode 700. Do not loosen it or copy engine logs elsewhere.
- **`qsub -V`.** harnessforge's PBS launcher exports the submitting shell's environment to the pool jobs; start
  pools from a shell without secrets in its env (e.g. no `WANDB_API_KEY`).
- **PBS path not exercised in the smoke** (one-node budget, rt_HC queue full): the smoke used the local
  launcher inside one rt_HF job. `msl-pool.json` uses harnessforge's PBS launcher (used by the other project's
  pools) with our job names `mslp-<pool_id>-<i>`; watch the first real `start`. Startup measured 155-200 s per
  node (8 engines loading the 9B base from /home at once).
- **Local launcher orphans** (smoke only): the node agent stops its 8 engines one by one (30 s each max)
  while LocalLauncher SIGKILLs it after 30 s, so the last engines survived and held GPUs (the 2nd smoke start
  failed on GPUs 6-7 with "Not enough GPU memory"). `msl_pool.stop` now kills leftover engine/router process
  groups for local pools (it did, twice). PBS `qdel` kills the whole job, so production is unaffected.
- **Engine restarts**: an engine that crashes restarts (max 3) on `pool.json`'s policy (latest version, base
  tokenizer), so it reports the right version; the watcher's `resync` covers the race with a swap in progress.
- **Version numbering**: policy id = trainer LATEST version as a string (`"0"` = base). The trainer's LATEST of
  `trainer-lab-s1-with-forecasting` still names the pre-rename path `.../trainer-lab-s1/hf/step_17` (version 18);
  the smoke used the real path.
- **New spool fields in pool mode** (`weight_version_source`, `weight_version_floor`, `upstream`); spool_rollout
  ignores unknown fields. Single-node records are unchanged.
- **probe.py** calls SGLang directly (`--local`); in pool mode point it at an engine URL from `nodes/0.json`
  with the pool's key file (`<state_root>/.keys/<pool_id>/api_key`).
- **Vendored harnessforge** is a snapshot (2026-11-22 files of `~/hf-dev/train/harnessforge-dppo`); re-vendor
  deliberately (sha256 list in `third_party/harnessforge/SOURCE`). `HARNESSFORGE_SRC` overrides the path.
- Pools are 72 h jobs in R9920261300; a long run needs a pool handover: `pool.sh stop` then `start --from-latest`
  with the same `pool_id` (the forwarder and watcher follow: they re-read router/engines/keys every 10 s).
  Agent calls in the gap fail (502 after one retry); pause dispatching or accept those trials failing.
