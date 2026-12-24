# MSL owns its infrastructure: pool, fleet, trainer-engine job, weight push

Status: **design, phase 1** (inventory + design + CPU feasibility checks; nothing implemented). Branch
`design/infra-own` from `defaults/new-stack` (a9af04e, PR #36). Evidence files: `/groups/gai51740/aci18914wh/msl/infra-design/`.

Two connected changes, both user decisions:

1. **MSL separates from harnessforge.** MSL owns the SGLang pool (node agents, lend/unlend), the hpc-sandbox fleet
   controller and the trainer-engine job launcher behind its own interfaces (`src/infra/`), and `third_party/harnessforge`
   (plus the out-of-tree harnessforge checkouts MSL runs today) goes away.
2. **Weight updates into lent engines stop going through miles-tinker**, full weights (9B) and LoRA (35B). The trainer
   engine trains and saves; MSL's `WeightPusher` puts each saved version into every lent engine, labels it and records
   it for the forwarder.

TL;DR of the feasibility study (section 2): yes for full weights with **no miles-tinker change** (msl-kl as it is),
using a small MSL "sink" engine as miles' only attached engine and MSL applying the disk-delta stream itself (measured on
the 9B smoke's real stream: 2.8-3.2 s per step per host on 32 CPUs, checksummed). For LoRA, msl-kl alone cannot save an
SGLang-loadable adapter without pushing it, so the 35B needs either the disk-lora *writer* (now pointed at the sink) or
mainline miles-tinker's native LoRA; this is decision D2.

---------------------------------------------------------------------------------------------------------------------

## 1. Inventory: every MSL use of harnessforge (deliverable A)

### 1.1 Three harnessforge trees, not one

| piece | where the code comes from | how MSL reaches it |
|---|---|---|
| SGLang pool | `third_party/harnessforge/src` (vendored 2026-11-27 from `harnessforge-dppo`, unmodified, 2,152 lines) | `sys.path` insert in `src/pool/msl_pool.py` (`HARNESSFORGE_SRC` overrides); node agents run `python -m harnessforge.pool.node` inside the SIF with that path on `PYTHONPATH` |
| sandbox fleet (host daemon + controller) | **not vendored**: the fleet spec's `harnessforge_src` = `~/hf-dev/train/harnessforge-dppo/src` (19 specs), `-labselgpu` (2), `-litegpu` (1) | `python -m harnessforge.sandboxhost {start,status,stop,drain,serve}` with the spec's `python` (remote-sandboxes venv); `src/sandbox/fleet_client.py` imports `fleet`, `net`, `wire` from that checkout at run time |
| trainer-engine job ("gateway") + HF exporter | **not vendored**: `~/hf-dev/train/harnessforge-main/src` (`HF_SRC`, `DEFAULTS["harnessforge_src"]`) and `harnessforge-main/configs/train/abci-base.json` | `scripts/port/backend.pbs`: `python -m harnessforge.train gateway-job --run-dir <trainer>/backend`; `src/platoon_spool/backend.py exporter-argv` imports `harnessforge.train.{config,gateway}`; `src/platoon_spool/export.py` subclasses `harnessforge.train.export.DeltaExporter` |

`labselgpu` ⊃ `litegpu` ⊃ `dppo` for `sandboxhost/` + `evals/pods.py` (git logs of the two GPU checkouts: baseline copy
of dppo, then the GPU-pinning commit, then `sandboxes_per_gpu`). `main`'s `sandboxhost/` equals `dppo`'s.

### 1.2 Call sites

| MSL file | harnessforge use |
|---|---|
| `src/pool/msl_pool.py` (567) | `contracts.PolicyRef`; `pool.{SGLangPool, from_config, http}`; `pool.sglang.{PoolError, policy_to_dict}`; `pool.state.PoolDir`; `pool.__main__._summary`; methods used: `start, wait_ready, stop, policy, engines, endpoint, lent, lent_engines, lend, unlend, load, _swap, _config, engine_info, router_workers, attach`; `PoolDir.{pool, update_pool, write_pool, node, lent, engine_urls, root}` |
| `src/pool/msl_lend.py` (324) | `pool.http`, `pool.sglang.PoolError`, `SGLangPool.lend/unlend` (via msl_pool); mirrors `harnessforge.train.external.{lend_for_run, unlend_for_run, check_engine}` with keys |
| `src/pool/keyed_launch.py` (39) | is harnessforge's `engine_cmd` / `router_cmd` hook (runs in the SIF) |
| `src/relay/node_forwarder.py` | reads the pool state dir (`pool.json` lent entries, `nodes/<i>.json`) directly; no import |
| `src/platoon_spool/backend.py` (199) | writes a harnessforge `TrainRun` (`run.json`) + harnessforge's `rollout.json` view; `exporter-argv` imports `harnessforge.train.config.TrainRun`, `gateway.{container_argv, node_local_dir}` |
| `scripts/port/backend.pbs` (89) | `python -m harnessforge.train gateway-job`; reads `gateway.json`; writes `STOP` |
| `src/platoon_spool/export.py` (208) | `harnessforge.train.export.{DeltaExporter, versions}`, `train.config.TrainRun` |
| `scripts/sandbox_fleet.sh`, `src/serve/ops.py`, `scripts/port/eval_full_job.sh`, `scripts/hpcsb/fleet_smoke.sh` | `python -m harnessforge.sandboxhost ...` with the spec's python + `harnessforge_src` |
| `src/sandbox/fleet_client.py` (416), `src/sandbox/hpc_sandbox_env.py` | `harnessforge.sandboxhost.{fleet, net, wire}` (protocol code, imported from the spec's checkout); fleet_client itself is a vendored+adapted copy of `sandboxhost/provider.py` |
| `scripts/port/gpu_sandbox_probe.{py,sh}`, `make_lite_tasks.py` | `harnessforge.evals.pods.PodSingularityProvider`, `sandboxhost.gpu` (probe only) |
| `scripts/port/{lend_test,lora_lend_test,lora_parity_test}.py`, `tests/pool/{conftest,fake_engines}.py`, `tests/labsel/test_mixed_pools.py` | `sys.path` + `harnessforge.pool.from_config` |
| configs: `configs/pool/*.json` (30, all `miles.sif`), `configs/sandboxhost/*.json` (22, `harnessforge_src` key) | file formats below |
| docs: `docs/port/{platoon-lend,lora-lending,inference-pool,sandbox-fleet,README}.md`, `harnessforge-litegpu.patch`, `docs/labsel/DESIGN.md`, `docs/agents/EXPERIENCE_AND_CREDIT.md` | prose |

### 1.3 Lines actually needed

| piece | today (lines) | MSL needs | drop (MHO-specific / unused) |
|---|---|---|---|
| pool (vendored) | 2,152 | `pool/{node 448, sglang 551, state 154, http 70, __init__ 43}` + `launch/{base 130, pbs 138, __init__ 38}` + ~60 of `contracts` ≈ **1,630**; `launch/local` (107) only if a test keeps a local launcher | `records.py` (106, eval trial records), `contracts` eval types (Candidate, EvalBackend, EvalRequest, EvalRun, TrialRecord), `launch/slurm.py` (79), `pool/__main__.py` CLI (133; MSL has `pool.sh` → `msl_pool`, keeps only `_summary`) |
| fleet (out of tree) | sandboxhost 2,328 (labselgpu) + `evals/{pods 299, start_gate 109}` | `daemon ~670, fleet 289, gpu ~220, wire 268, net 159, __main__ 79, __init__ 41, pods ~300` ≈ **2,030** (MSL already has `src/sandbox/start_gate.py`, same gate) | `provider.py` (633, platoon `RemotePodProvider`: MSL uses its own `fleet_client.py`), the rest of `evals/` (harbor export, ctxcap, backend, ...) |
| trainer job (out of tree) | `train/` 4,355 (`gateway 637, config 351, external 224, export 321`, ...) | external 1-node gateway-job path ≈ **300** of gateway (job runtime, `container_argv`, `serve_args`, `inner_head`, ray head), ~80 of `config` (run paths), ~20 of `external` (engine addrs, local dir), `DeltaExporter` core ≈ 200 → **~600** | managed rollout mode + multi-node `pbsdsh` workers, the platoon driver / `driver-job` / `KEEP_GATEWAY` / `START_DRIVER`, `algo`/`builds`/`apply_algo`, `custom_losses` (DPPO), `credit/guard/reward_guard/tito_replay/probe/platoon.py/driver.py`, `lend_for_run/unlend_for_run`, `train launch/status/stop/scan-secrets/mapping` CLI, the LoRA "broadcast only" guard |

Total MSL-owned replacement ≈ **4.3k lines**, most copied and trimmed, against ~9k lines across the three trees today.
With the new push (section 3) the miles-tinker-facing code (`--rollout-external` args, key file, offset, disk-lora
switches) in `backend.py` shrinks too.

### 1.4 File formats (kept byte-compatible in the migration)

- **Pool spec** (`configs/pool/*.json`): `pool_id, state_root, sif, binds, python, nodes, gpus_per_node, tp,
  engine_args, router_args, launcher{kind pbs, queue, account, resource_type, walltime, ...}, policy{id, path,
  base_model}` + MSL's `"msl": {single_key, lora, lora_lend{rank, keep}}`.
- **Pool state dir** `<state_root>/<pool_id>/`: `pool.json` (`policy`, `jobs`, `lent{<node>: {to, policy_file,
  on_restart, forward, adapter_record, at}}`, `lend_history`), `router.json`, `nodes/<i>.json` (`host, ip, features
  ["lend"], engines[{k, url, port, gpus, alive, ready, held, policy_id, pid}], status, t`), `logs/`, `STOP`,
  `adapter.json` (MSL LoRA watcher path), `keys/` (MSL, 0600).
- **Node-agent protocol**: file-based only (no RPC): the controller writes `pool.json`, agents poll every 5 s
  (`HF_POOL_POLL`), publish `nodes/<i>.json`; node 0 reconciles the router's worker list. Lent engines are dropped
  from the router; a dead lent engine restarts on `policy_file` (`on_restart=latest`) or is held.
- **`rollout.json`** (`<trainer run>/rollout.json`, `msl_lend.lend`): harnessforge's fields (`status lent|returned|
  refused|lend_failed, pool_id, state_root, nodes, engines host:port, engine_local_dir, policy`) + MSL's (`pool_spec,
  run_id, engine_urls, hf_checkpoint, restart_policy_file, on_restart, api_key_file, admin_api_key_file, single_key,
  lent_at`, LoRA: `lora, adapter_dir, adapter_record, lora_rank, lora_keep`).
- **Trainer-engine run dir** `<trainer run>/backend/`: `run.json` (harnessforge TrainRun, resolved), `rollout.json`
  (`status: attached-by-msl`, so harnessforge's teardown leaves the nodes to MSL), `gateway.json` (`status
  starting|ready|stopped, url, ip, port, job_id, hosts`), `STOP`, `START_ALGORITHM`, `STOP_ALGORITHM`, `GO`,
  `algorithm.json`, `logs/gateway*.log`, `.secrets/ray_token`, `tinker/` (tinker:// checkpoints), `weights/delta/
  weight_vNNNNNN/` (disk-delta stream) + `weights/delta.version.json`, `export/` (exporter work + `FINAL`).
- **Fleet spec** (`configs/sandboxhost/*.json`): `fleet_id, state_root, hosts, slots_per_host, lease_s, python,
  harnessforge_src, provider_options{image_cache, max_starting, fakeroot, allow_network_none, gpu, shm_mb,
  sandboxes_per_gpu, ...}, launcher{pbs ...}`. State dir: `fleet.json`, `token` (0600), `hosts/<i>.json`, `logs/`,
  `STOP`. Wire protocol (`wire.py`): framed JSON header + payload over TCP, HMAC token, ops `ping status start exec
  upload download kill_processes ensure_routes stop renew reap mirror_*`.
- **Records the forwarder reads**: engine `metadata.weight_version` per response (full FT); `<trainer run>/adapters/
  current.json` `{name, version, path, engines}` via the lent entries' `adapter_record` (LoRA).

---------------------------------------------------------------------------------------------------------------------

## 2. Feasibility of a miles-tinker-independent push (deliverable C)

### C1. Can miles-tinker save each step's weights to disk, SGLang-loadable, via the Tinker API or a flag?

**Full weights: YES on msl-kl (and mainline), as the disk-delta stream; NO as a per-step full HF checkpoint.**

- msl-kl `save_weights_for_sampler` (full mode) = `push_slot` → `update_weights` → the transfer protocol
  (`miles/tinker/core/service.py:_publish_sampler`, `megatron_utils/actor.py:push_slot`). With
  `--update-weight-transfer-mode disk-delta` the protocol first writes the version to the shared dir and only then
  touches engines (`protocols/delta.py: finalize = _write_delta_files → _reload_engines`):
  `<delta_dir>/weight_vNNNNNN/model-0000k-of-0000n.safetensors` (per changed tensor: zstd(XOR(new, old)), HF names,
  per-tensor checksum of the new bytes in the safetensors metadata) + `model.safetensors.index.json` (written last by
  rank 0 after an all-gather: its presence means the version is complete). v1 is written at the launch save; the
  first sync only snapshots the base (`hf_checkpoint`).
- Size/time, measured on the 9B (`trainer-defaults-smoke1`, 2026-12-24, lr 2e-6, gateway head log): per-step density
  1.8-2.2 % of bytes, **0.73-0.89 GB on the wire** (v1 and the unchanged final save: 0 GB); `update_weights` 10.5-15.7 s
  end to end today (gather 2.1-3.7 s, then diff/zstd, write, pull, pause, reload, continue). 5 versions = 2.3 GB.
- A full HF checkpoint per step is not offered through the Tinker API in full mode on msl-kl (`save_state` writes
  torch_dist + Adam state; `save_hf_model` exists but is not reachable from tinker). 18 GB per step would also be
  ~20x the delta's write and read volume. Not needed: MSL can rebuild any version from the stream (it already does
  for `hf/step_N`).
- Mainline (`f8cf16be`): same disk-delta protocol; full-mode `save_weights_for_sampler` → `export_slot` →
  `_push_base_weights` + a metadata-only sampler dir. Nothing better for full weights.

**LoRA: NO on msl-kl; YES on mainline (native LoRA); YES on msl-lora (disk-lora writes a PEFT dir).**

- msl-kl LoRA `save_weights_for_sampler` = `save_slot` (Megatron-named torch shards per (tp, pp, ep) coordinate +
  optimizer shards, `lora/checkpoint.py:save_slot`, not loadable by SGLang) **and** `push_slot` →
  `push_adapter` over the transfer protocol. With `--rollout-external` only `broadcast` and `disk-delta` are allowed
  (`rollout_external_args.py`) and disk-delta refuses LoRA (`updater.py` asserts `supports_lora`), so the only path is
  an NCCL broadcast into engines. There is no publish-only LoRA path.
- msl-lora `disk-lora` (`protocols/disk_lora.py`, 271 lines): writes a PEFT dir per version (per-expert 2D layout),
  then loads it into every attached engine and writes `current.json`. The writer half is what MSL needs.
- Mainline `save_weights_for_sampler` (LoRA) → `trainer.export_slot` → `save_sampler_export` → `write_sampler_adapter`:
  "bf16 adapter sglang loads from disk; experts stay stacked 3D", committed under `tinker/<model>/sampler_weights/<v>`,
  **no engine call**; sampling loads it lazily per request (`lora_name` + `lora_path`). SGLang 0.5.20 (miles.sif)
  handles 3D expert LoRA tensors (`lora_manager.py` 3D gate_up check, `lora.py` `w1/w3/w2` renames), so mainline's
  format is plausibly loadable by our pool; unverified on GPU. MSL can also reshape 3D stacked → numbered 2D on CPU.
  But mainline expects SGLang `v0.5.23` + `sglang-miles` (`docker/Dockerfile`), so a new trainer image, and its
  35B LoRA (rewritten "native LoRA") would need the same GPU validation stages a-c as msl-lora.

### C2. Can miles-tinker's own engine sync be turned off, and does platoon still work?

**No flag turns it off; YES with an MSL "sink" engine, with no miles change; platoon still works.**

- msl-kl: `--rollout-external` requires at least one `--rollout-external-engine-addrs` entry (`assert addrs`);
  `--debug-train-only` makes `update_weights` return before the protocol runs, so no delta is written either.
- The sink: MSL attaches **one** address, its own small HTTP server (`src/infra/weights/sink.py`), that answers what
  miles calls on an external engine: `/health`, `/server_info` (`model_path` = the `hf_checkpoint`, `tp_size 1`,
  `pp_size`, `dp_size`, `enable_lora` for LoRA), `/model_info` + `/get_weight_version`, `/pull_weights`,
  `/pause_generation`, `/flush_cache`, `/update_weights_from_disk`, `/continue_generation`, `/update_weight_version`,
  and for disk-lora `/load_lora_adapter`, `/unload_lora_adapter`, `/v1/models`. miles then writes each version to
  disk and tells the sink; the sink hands it to the WeightPusher. miles never sees a real engine, key, or engine-side
  version. Router registration probe: see C2-evidence below.
- platoon 0.6.0: each step calls `save_weights_and_get_sampling_client_async` (`train/policy/checkpoints.py`) and
  publishes `(sampling_client, version)`; MSL's workflows (`src/experience/workflow.py`, `src/platoon_spool/
  workflow.py`) use **only the version number** (`publish_model_binding` → `self.version`, the service's policy
  version). Sampling happens in MSL's pool through the forwarder. platoon calls the sampling client only for
  `Policy.score` (teacher scoring: OPCD / distillation) and platoon-side evals; neither is in MSL's default config.
  With the sink they would get no real samples, so the sink must refuse `/generate` loudly (5xx with a message).
- C2 evidence: CPU probe (job 3289636): miles' router (sglang-router 0.3.2 from miles.sif) accepts a 60-line stdlib
  stub as a healthy worker after `GET /health`, `/server_info`, `/model_info` (section 7). Not yet run: miles-tinker
  itself against the sink (needs a GPU node; S6), so the warmup's full call sequence is checked in S4 by unit tests
  and confirmed in S6.

### C3. SGLang endpoints: is stock SGLang enough?

**YES for both, provided MSL applies deltas on the host (then `/pull_weights` is not needed).**

From the miles.sif source (`sglang 0.5.20.dev56+g3283911`, image built on `lmsysorg/sglang:v0.5.19` + the
`sglang-miles` branch; extracted in a CPU job):

- `/update_weights_from_disk` (`ADMIN_OPTIONAL`): `{model_path, weight_version, abort_all_requests, flush_cache,
  load_format, keep_pause, is_async, manifest}`. It takes the model writer lock unless the engine is paused, and sets
  `weight_version` only on success. So per engine the swap is atomic: a request runs under one weight set (except
  with `retract`, see the push sequence). Upstream SGLang.
- `/update_weight_version`, `/pause_generation`, `/continue_generation`, `/flush_cache`, `/load_lora_adapter`,
  `/unload_lora_adapter`, `/get_weight_version`: upstream.
- `/pull_weights` → `srt/weight_sync/local_checkpoint.py` (350 lines, numpy + zstandard, stdlib otherwise) is
  **sglang-miles only**. It seeds a host-local copy from the engine's `model_path` (or a full version in the stream),
  applies deltas in place under a per-host `flock`, verifies every tensor's checksum, and keeps an applied-version
  marker. MSL can run the same logic itself (the harnessforge `DeltaExporter` MSL already uses for `hf/step_N` is the
  same algorithm), then call stock `/update_weights_from_disk` on the host-local dir.
- Full reload time: inside today's 10.5-15.7 s `update_weights`, the pull + pause + reload of 8 engines from `/dev/shm`
  takes about 5-8 s. Reloading 8 engines from the shared FS (unlend, base path under `/home`) took 45.5 s in the lend
  test and about 2.5 min wall in today's smoke unlend. Host-local copies are what make the reload cheap.
- Evidence of the MSL-side apply (CPU job 3289604, `replay.log`): `local_checkpoint.pull` on the 9B smoke's real
  stream into node-local scratch: **seed (full copy of base, 19 GB) 12.5 s; v2/v3/v4 (0.89/0.75/0.73 GB) applied and
  checksummed in 3.2/2.9/2.8 s; v1, v5 (empty) 0.0 s**, all checksums OK, on 32 rt_HC CPUs (rt_HF pool nodes have
  192).

### C4. Versioning

**YES: the pusher owns the label, and the current numbering is kept, so nothing downstream changes.**

- Label of stream version `s` = `s + offset`, with `offset` = the pusher's last published label before this stream
  started (`<trainer run>/weights/pusher.json`). That is exactly what msl-kl's `--weight-version-offset auto`
  computes today, so the launch save is labelled 1 and the weights after k steps k+1, and `SPOOL_VERSION_SHIFT=-1`,
  `version_shift: -1` in run configs, `eff_version`, the experience service's staleness and the stale filter are
  unchanged. miles runs with `--weight-version-offset 0` against the sink and its own label is ignored.
- Full FT: the label goes in `update_weights_from_disk(weight_version=str(label))`, so the engines report it in every
  response's `metadata.weight_version` and the forwarder records it (`weight_version_source: engine`), as today.
- LoRA: name `<model_id>@<label>`, `current.json {name, version: label, path, engines}`, written only after every lent
  engine loaded it, as disk-lora does today. The forwarder is unchanged (`weight_version_source: adapter`).
- Records: `<trainer run>/weights/versions.jsonl`, one line per push (`label, kind delta|full|adapter, stream_id,
  stream_version, path, per-engine result, push_s, t`), the audit trail the parity gate compares.
- Option (D3): label = platoon's policy version (steps trained, `SPOOL_VERSION_SHIFT=0`, as the old MILES watcher).
  Cleaner, but it changes run configs and old-run comparability, and the pusher needs platoon's version at push time.
  Not proposed for the migration.

### C5. KL to the reference without msl-kl?

**NO.** Mainline miles-tinker has no KL-to-reference term (`git grep kl_coef|tinker_kl|reference_policy` on
`f8cf16be`: nothing in `miles/tinker`, `tinker_args.py`, `tinker_losses.py`). msl-kl `9c9bd0d39` adds
`--tinker-kl-coef/--tinker-kl-type` (starting weights in pinned CPU memory, one reference forward per unit, low_var_kl
weighted like the PG term). platoon 0.6.0 has only `credit/reverse_kl.py`: `-kl_coef * (student_logprob -
teacher_logprob)` folded into the advantages from a teacher sampling client. That is a k1 reward penalty, not MILES'
low_var_kl loss term, and needs a base-model sampler (which our unlent pool engines could be). It is a recipe change,
not a drop-in. So msl-kl stays for the 9B (KL 0.01); the 35B LoRA runs KL 0 and does not need it.

### C6. Cost: full weights without deltas vs today's ~12 s

| path (9B, 8 engines on 1 host) | shared-FS write per step | per-host work | engine reload | est. per step |
|---|---|---|---|---|
| today: miles disk-delta + `/pull_weights` | 0.7-0.9 GB | apply ~3 s | `/dev/shm`, 8 parallel | **10.5-15.7 s measured** |
| **proposed: miles writes the same stream; MSL applies (host) + stock reload** | 0.7-0.9 GB (same) | apply 2.8-3.2 s (measured, 32 CPUs) | same | **about the same** (+ sink round trip, about 0.1 s) |
| full HF checkpoint per step (no deltas) | 18 GB (if miles could write it) | copy 18 GB to `/dev/shm` (seed copy: 12.5 s) | same | 30-60 s, plus 18 GB of storage per step |
| full reload from the shared FS (no host copy) | 18 GB | none | 8 x 18 GB from `/groups`/`/home` | ~45 s (lend-test unlend) |

So a full reload is **not** the fallback; MSL applying the deltas (what `/pull_weights` does, in MSL code) is the plan.
If deltas got dense (a large-lr run, or a resumed stream whose first delta is against the base), the stream is still
correct, just bigger. A dense first delta after a resume is about 18 GB zstd'd, a one-off cost.

---------------------------------------------------------------------------------------------------------------------

## 3. Interfaces and layout (deliverable B)

### 3.1 Layout

```
src/infra/
  __init__.py
  jobs.py            JobSpec / JobState / PBS launcher (qsub, qstat, qdel; from launch/{base,pbs} + contracts subset)
  http.py            keyed JSON HTTP helpers (from pool/http.py + msl_pool._install_auth: every engine call keyed)
  pool/
    spec.py          PoolSpec + MSL options (single_key, lora, lora_lend); loads today's configs/pool/*.json
    state.py         PoolDir (pool.json / router.json / nodes/<i>.json; same layout)
    agent.py         node agent (from pool/node.py) + router reconcile + keyed launch (keyed_launch.py) + host weights apply
    pool.py          Pool (from SGLangPool + msl_pool): start / wait_ready / status / load / lend / unlend / stop
    lend.py          msl_lend (checks, rollout.json, forward flag, LoRA checks)
    cli.py           `python -m src.infra.pool ...` (pool.sh keeps working)
  fleet/
    spec.py, state.py   FleetSpec (configs/sandboxhost/*.json; `harnessforge_src` ignored), FleetDir
    fleet.py         Fleet: start / wait_ready / status / drain / stop (from sandboxhost/fleet.py)
    host/            daemon.py, wire.py, net.py, pods.py, gpu.py   (from labselgpu: the GPU superset)
    client.py        today's src/sandbox/fleet_client.py, importing host/{wire,net} and fleet.state locally
    cli.py           `python -m src.infra.fleet {start,status,stop,drain,serve}` (sandbox_fleet.sh keeps working)
  trainer_job/
    run.py           TrainerRun: run dir paths + the resolved run.json (from config.RunPaths + backend.backend_run)
    job.py           TrainerEngineJob runtime (from gateway.run_gateway_job, external 1-node only)
    container.py     container_argv, serve_args, inner_head (ray head + `ray job submit serve_tinker.py`)
    cli.py           `python -m src.infra.trainer_job {config,run,exporter-argv}`
  weights/
    stream.py        delta stream: versions, read, apply in place with checksums, stream_id (DeltaExporter core +
                     local_checkpoint semantics, one implementation for the pusher and the exporter)
    sink.py          the sink engine miles-tinker attaches to (C2)
    pusher.py        WeightPusher (full + LoRA)
    records.py       versions.jsonl, pusher.json, current.json (LoRA) writers/readers
    export.py        hf/step_N (today's src/platoon_spool/export.py, on stream.py)
```

`src/pool/msl_pool.py`, `msl_lend.py`, `keyed_launch.py`, `src/sandbox/fleet_client.py` and
`src/platoon_spool/{backend,export}.py` become thin re-exports during the migration, then go away.

### 3.2 Interfaces

```python
class Pool:                                    # src/infra/pool/pool.py
    @classmethod
    def from_spec(cls, spec_path: str) -> "Pool": ...
    def start(self, *, wait: bool = True, timeout: float | None = None) -> None: ...  # qsub node jobs (agents)
    def wait_ready(self, *, timeout: float | None = None) -> None: ...  # every engine healthy + routed
    def status(self) -> PoolStatus: ...        # nodes, engines (url, alive, ready, held, weight_version), router, lent
    def load(self, policy: PolicyRef, *, drain: bool = True) -> None: ...  # swap the pool policy (unlent engines)
    def lend(self, nodes: list[int], *, to: str, run_dir: Path, hf_checkpoint: str | None = None) -> LendRecord: ...
    def unlend(self, *, to: str, run_dir: Path) -> UnlendRecord: ...       # restores the base (via WeightPusher)
    def stop(self, *, wait: float = 120.0) -> None: ...

class Fleet:                                   # src/infra/fleet/fleet.py
    @classmethod
    def from_spec(cls, spec_path: str) -> "Fleet": ...
    def start(self, *, hosts: int | None = None, wait: bool = False) -> None: ...
    def wait_ready(self, *, min_hosts: int, timeout: float) -> None: ...   # hosts ping ok
    def status(self) -> FleetStatus: ...
    def drain(self, host: int, *, replace: bool = False) -> bool: ...
    def stop(self, *, host: int | None = None, grace_s: float = 330.0) -> None: ...

class TrainerEngineJob:                        # src/infra/trainer_job/job.py
    def __init__(self, trainer_dir: Path, lend: LendRecord, settings: TrainerSettings): ...
    def prepare(self) -> Path: ...             # writes backend/run.json (+ sink address as the only engine)
    def submit(self, *, walltime: str, env: dict) -> str: ...   # qsub backend.pbs; returns the job id
    def wait_ready(self, *, timeout: float) -> str: ...        # gateway.json ready + warmup ok -> Tinker URL
    def status(self) -> dict: ...
    def stop(self, *, grace_s: float = 900) -> None: ...       # STOP, then qdel after grace

@dataclass(frozen=True)
class SavedWeights:                            # what the trainer engine wrote for one version
    kind: Literal["delta", "full", "adapter"]
    stream_id: str                             # changes when miles restarts its stream
    stream_version: int                        # miles' version in that stream (delta: weight_v<N>)
    path: Path                                 # version dir / PEFT dir
    name: str | None = None                    # LoRA: miles' adapter name (<model_id>@<v>)

class WeightPusher:                            # src/infra/weights/pusher.py
    def __init__(self, lend: LendRecord, records: Path, *, mode: Literal["full", "lora"], key_file: Path): ...
    def attach(self) -> None: ...              # read rollout.json + pusher.json; check engines; re-seed hosts
    def push(self, saved: SavedWeights) -> PushResult: ...
        # make every lent engine serve `saved`, atomically per engine, labelled label(saved); returns per-engine
        # results; records versions.jsonl; LoRA: current.json only when every engine holds it
    def label(self, saved: SavedWeights) -> int: ...           # stream_version + offset (C4)
    def current(self) -> VersionRecord | None: ...
    def replay(self, engine_url: str) -> None: ...             # a restarted engine: bring it to current()
    def retire(self, keep: int) -> None: ...                   # LoRA: unload versions older than the newest `keep`
    def restore_base(self) -> None: ...                        # unlend: full -> reload pool policy; LoRA -> unload all
```

### 3.3 The push, full weights

Placement: the pusher and the sink run in `backend.pbs` on the trainer node (host python, stdlib + numpy/zstandard
from the platoon venv or the SIF), next to the engine they serve. The pusher reads the pool key file (never prints it).

1. The launcher lends the nodes (unchanged), then `TrainerEngineJob.prepare` writes `run.json` with
   `--rollout-external-engine-addrs <sink host:port>`, disk-delta to `<trainer run>/backend/weights/delta`,
   `--weight-version-offset 0`, and the sink's local checkpoint dir (a dummy). The real `engine_local_dir` stays in
   `rollout.json`.
2. Warmup: miles snapshots the base and calls `sink /pull_weights(0)`. The sink returns OK, and the pusher seeds each
   lent host's local copy (`stream.seed`: copy `hf_checkpoint` → `<engine_local_dir>/<stream_id>/`, 12.5 s for the
   9B; done in parallel by each host's agent, see step 4).
3. Each `save_weights_for_sampler`: miles writes `weight_v<s>` and calls `sink /pull_weights(s)` (no-op), then
   pause/flush/`update_weights_from_disk(weight_version=s)`/continue. On `update_weights_from_disk` the sink calls
   `pusher.push(SavedWeights("delta", stream_id, s, ...))` **synchronously** (decision D4): miles' save returns only
   when the engines serve the version, as today, so platoon's publish never runs ahead of the engines.
4. `push` (full): per lent host, apply `weight_v<s>` to the host-local copy. Phase 1: by calling sglang-miles
   `/pull_weights` on one engine per host (its per-host flock dedups), the exact call miles makes today. Phase 2: by the
   host's MSL node agent (`agent.py` applies `stream.apply` under the same flock), so no miles-specific endpoint
   remains. Then, per engine and in parallel, the same frame miles uses today: `pause_generation(retract)`,
   `flush_cache`, `update_weights_from_disk(model_path=<local>/<stream_id>, weight_version=str(label))`,
   `continue_generation`. Check every result, write `versions.jsonl`, update `pusher.json`.
5. Restarted engine (node agent `on_restart=latest`): the restart policy file points at the host-local copy, which
   is already at `current()`, so the engine comes up on the current weights. The pusher, or the agent, then sets its
   label (`update_weight_version`). Today it comes up on the base labelled 0 until miles replays the stream.
6. Trainer restart (new miles stream: `stream_id` changes, versions restart at 1): the pusher seeds a fresh host dir
   for the new stream and keeps labels rising (offset = last label). That fixes finding F1 (section 6).
7. Unlend: `restore_base` = today's `SGLangPool.unlend` reload of the pool policy (or, faster, from a kept pristine
   host copy), then delete `<engine_local_dir>` (today it stays in `/dev/shm` until the pool job ends: 18 GB of host
   RAM per stream).

### 3.4 The push, LoRA

- msl-lora's disk-lora with the sink as its only engine (decision D2, option b/c): miles writes
  `<trainer run>/adapters/<name>/` (PEFT, `.partial` then rename), calls `sink /load_lora_adapter {lora_name,
  lora_path}`. The sink calls `pusher.push(SavedWeights("adapter", ..., path, name))`, which loads it into every lent
  engine in parallel (`/load_lora_adapter`, admin route, atomic per engine), then writes `current.json`. Retirement
  (`/unload_lora_adapter` from miles' keep-3 rule) goes to the sink, which calls `pusher.retire`. Exactly today's
  behaviour, now owned by MSL. The 8-engine load took 6.7-8.1 s in stage c; that does not change.
- With mainline native LoRA (D2 option a): the pusher watches `tinker/<model>/sampler_weights/<v>/` commits (or the
  sink is told nothing, since mainline does not push LoRA at all) and loads each new version, converting 3D stacked
  experts to numbered 2D if SGLang 0.5.20 refuses them.
- Unlend: `restore_base` = unload every adapter, verify `/v1/models` empty, no base reload (as today).

### 3.5 Compatibility

- Spec and state formats unchanged (1.4); a pool or fleet started by the old code stays controllable by the new
  controller (same files). The new agent advertises `features: ["lend", "weights"]`, and the pusher uses host-side
  apply only on agents that advertise it, falling back to `/pull_weights` otherwise.
- CLIs unchanged: `scripts/port/pool.sh`, `scripts/sandbox_fleet.sh`, `python -m src.serve ...`. The fleet spec's
  `harnessforge_src` and `python` keys become optional: ignored with a warning, then removed from configs.
- `backend.pbs` keeps its gates (`gateway.json`, `START_ALGORITHM`, `GO`, `STOP_ALGORITHM`, `STOP`) and adds the
  sink + pusher process (started before the engine, stopped after it).
- `src/serve/stages.py` gates are unchanged: "lent engines answer with their weight version" now reflects the
  pusher's seed + launch push.

---------------------------------------------------------------------------------------------------------------------

## 4. Staged implementation plan (deliverable D)

| stage | what | gate | effort |
|---|---|---|---|
| S0 | baseline: today's `tests/pool tests/serve` (CPU job 3289600: **50 passed**) + an import-inventory test that lists every `harnessforge` reference (shrinks to zero by S7) | 50 pass, inventory recorded | 0.5 d |
| S1 | `src/infra/{jobs,http,pool}`: copy and trim pool + launch + contracts subset; msl_pool / msl_lend / keyed_launch become re-exports; agents run `python -m src.infra.pool.agent` | CPU: all pool tests on fake engines (`tests/pool/fake_engines.py`) + new tests for the trimmed controller; `lend_test.py` dry run on fake engines; a pool dir written by the old code is read by the new controller | 2 d |
| S2 | `src/infra/fleet`: labselgpu host code + controller + `fleet_client` re-pointed; spec `harnessforge_src` optional | CPU: fake-provider daemon tests (start/exec/upload/download/stop/lease expiry, wire framing, token), `fleet_smoke.sh` on 1 rt_HC host (CPU job, allowed) | 2 d |
| S3 | `src/infra/trainer_job`: external 1-node gateway-job runtime, `container_argv`, `serve_args`; `backend.pbs` calls it; exporter on `weights/stream.py` | CPU: argv golden tests against today's rendered `run.json` / `EXEC:` line of `trainer-defaults-smoke1` and `trainer-lora35-smoke2` (identical serve_tinker args, except the engine address + offset in S4) | 1.5 d |
| S4 | `src/infra/weights/{stream,sink,pusher,records}`, full mode via `/pull_weights` (phase 1) | CPU: (a) sink unit tests: every endpoint miles calls; (b) **parity replay**: drive the sink with the call sequence recorded from `trainer-defaults-smoke1` (warmup, v1..v5) against 8 fake keyed engines; the pusher must issue the same per-engine calls and labels as today's gateway log (0 → 1..5) and write `versions.jsonl`; (c) `stream.apply` on the real smoke stream reproduces the bytes of `local_checkpoint.pull` (sha256 of every shard) and of the exporter's `hf/step_N`; (d) router probe with the real sglang-router + sink (section 7) | 3 d |
| S5 | LoRA through the pusher (disk-lora → sink) | CPU: replay `trainer-lora35-smoke2`'s adapters v1..v5 through the sink: same `current.json` sequence, same per-engine load/unload calls (fake engines), retirement keep-3, unlend unloads all | 1.5 d |
| S6 | GPU smokes (≤ 2 rt_HF each): 9B staged smoke (pool 1 rt_HF + trainer 1 rt_HF + rt_HC) and 35B LoRA staged smoke on `src/infra` + pusher | the same checks as `trainer-defaults-smoke1` / `lora35-smoke2`: engines at labels 1..n, spool calls recorded with engine/adapter versions, 0 unaligned, probe logprobs on v2 match the trainer (35B), unlend leaves every engine at 0 with no adapters, nothing lent | 1.5 d (+ queue) |
| S7 | phase 2 host apply in the agent (stock SGLang only), trainer-restart reseed (F1), restarted-engine replay; then **delete `third_party/harnessforge`** and the out-of-tree paths; guard test | CPU: agent apply tests on the real stream; restart scenarios on fake engines; guard test: no `harnessforge` in `src/ scripts/ configs/ tests/` (except a docs history note), `python -c "import src.infra..."` with `sys.modules` free of `harnessforge`, and `third_party/harnessforge` absent. GPU: rerun the 9B smoke once (≤ 2 rt_HF) with `/pull_weights` disabled | 2 d |
| S8 (after D2) | miles-tinker: one MSL branch (msl-kl + the 35B LoRA training fixes + disk-lora writer) or the mainline evaluation | stage b/c LoRA GPU checks on that branch | 1-3 d |

Total about **14-16 working days** to S7, plus S8 depending on D2. Every stage keeps the default path working (the
re-exports), so the stages can land as separate PRs onto `defaults/new-stack` (or `main` after #36).

### Risks

- **Sink completeness**: an endpoint miles calls that the sink does not answer, or answers wrongly, fails the
  warmup. Mitigation: S4 unit tests from msl-kl's `SGLangApiClient` method list + the router probe. The first GPU
  smoke is the real check.
- **LoRA still needs miles code for the adapter write** (C1): option c keeps msl-lora as is (pointed at the sink);
  b folds it into one MSL branch; a (mainline) is a larger port with a new SIF. D2.
- **retract semantics**: today's push retracts in-flight requests and resumes them on the new weights (one call can
  span versions; the forwarder records `weight_version_end`). Parity keeps it. A `drain` mode (writer lock waits
  for in-flight calls; exact per-call versions) is possible later, but a 100k-token generation can hold a push for
  minutes.
- **Host RAM**: two host copies per stream during a reseed (36 GB for the 9B on a 2 TB rt_HF node) is fine; the 35B
  is LoRA-only (no host copy).
- **Multi-host lends** (several pool nodes): the push is per host, so it is fine in principle, but only 1-node lends
  have been run (today and in the S6 smokes). A 2-node lend needs a 3rd rt_HF and is outside the ≤2 limit, so it is
  deferred.
- **Agent upgrade**: host-side apply needs pools started by the new agent (feature flag); old pools use
  `/pull_weights` until restarted.
- **Fleet code is the largest move** (2k lines, async daemon). It is copied, not rewritten, and the CPU smoke is the
  gate.

---------------------------------------------------------------------------------------------------------------------

## 5. Decisions needed from the user

- **D1 (scope/order)**: run the weight push (S4-S6) before the pool/fleet/trainer-job moves (S1-S3)? Recommended:
  S1 → S3 → S4 → S5 → S6 → S2 → S7 (the fleet is independent of the push; doing it last keeps the GPU smokes early).
- **D2 (LoRA adapter writer)**: (a) mainline miles-tinker native LoRA (no push in miles at all, new SIF, 35B LoRA
  re-validated, no KL needed for LoRA); (b) one MSL miles-tinker branch = msl-kl + the 35B LoRA training fixes
  (`c06f11c32` MTP drop, `42c3d7b1f` TP/EP grad window, `39650b821` model script) + the disk-lora writer, with engine
  calls going only to the sink; (c) keep msl-lora unchanged, pointed at the sink, for now. Recommended: (c) for S5/S6,
  then (b) in S8. The training fixes are needed on any branch that trains the 35B; they are not push code.
- **D3 (labels)**: keep `label = stream version + offset` (`SPOOL_VERSION_SHIFT=-1`, recommended), or switch to
  label = steps trained (shift 0) later.
- **D4 (push timing)**: synchronous (miles' save returns once the engines serve it; today's behaviour, recommended)
  or asynchronous (the pusher follows the stream; faster steps, larger lag between platoon's version and the engines).
- **D5 (unlend base restore)**: keep reloading the pool policy from the shared path (~45 s-2.5 min), or keep a
  pristine host copy (+18 GB host RAM per lent host for the 9B) for a ~5 s restore.
- **D6**: fold `--weight-version-offset` / engine-key additions out of msl-kl? They become unused with the sink (miles
  talks only to the sink, unkeyed), so msl-kl would be needed for the KL term only, as asked.

---------------------------------------------------------------------------------------------------------------------

## 6. Findings on the current path (from code reading and the CPU replay; not GPU-verified)

- **F1, trainer restart within one lend**: sglang-miles `/pull_weights` keys the host-local copy only by a numeric
  applied-version marker. A restarted miles trainer starts a new delta stream at v1 (it wipes the delta dir at
  warmup; harnessforge's gateway-job moves the old one aside), and `pull(target=1)` on a host already at v5 is a
  silent no-op (replay job: 0.00 s). The engines keep the old v5 bytes under the new labels until the new stream
  passes v5, then fail the checksum. Today's lend dir is per lend, not per stream. The pusher keys host copies by
  `stream_id` (3.3 step 6).
- **F2, `/dev/shm` leak**: `engine_local_dir` (18 GB per 9B lend per host) is never deleted at unlend; it lives until
  the pool job ends.
- **F3, restarted lent engines** come back on the base labelled 0 (honest, dropped as stale) until miles replays the
  whole stream; with the pusher they come back on the current host copy.

---------------------------------------------------------------------------------------------------------------------

## 7. Evidence (CPU jobs, 2026-12-24; scripts and logs in `/groups/gai51740/aci18914wh/msl/infra-design/`)

| job | what | result |
|---|---|---|
| 3289526 / 3289542 / 3289556 (`extract*.sh`) | SGLang source from miles.sif | `0.5.20.dev56+g3283911`, base image `lmsysorg/sglang:v0.5.19`; `pull_weights` in `srt/weight_sync/local_checkpoint.py` (sglang-miles); endpoints listed in C3 |
| 3289600 (`tests.sh`) | `pytest tests/pool tests/serve` on `defaults/new-stack` | 50 passed in 42 s |
| 3289604 (`replay.sh`) | `local_checkpoint.pull` over `trainer-defaults-smoke1`'s stream v0..v5 on node-local disk | seed 12.5 s (19 GB); v2/v3/v4 3.2/2.9/2.8 s; checksums OK; fresh-stream `pull(1)` after v5: no-op (F1) |
| 3289636 (`router_probe.py`) | sglang-router 0.3.2 (miles.sif) + stdlib stub engine: `POST /workers`, then `GET /workers`, stub request log | `POST /workers` 202, worker listed `is_healthy: true` and still healthy 45 s later; the stub saw only `GET /health`, `/server_info`, `/model_info` (once each); a non-fatal tokenizer-registration error for the fake `model_path` (the sink reports the real `hf_checkpoint`) |
| gateway head log of `trainer-defaults-smoke1` (read only) | 9B disk-delta per step | density 1.8-2.2 %, 0.73-0.89 GB, `update_weights` 10.5-15.7 s |

---------------------------------------------------------------------------------------------------------------------

## 8. Implementation status (branch `infra/own`, 2026-12-24)

Decisions taken (user / coordinator): D1 order pool -> trainer job -> weights (full) -> LoRA -> GPU smokes -> fleet ->
removal; **D2 = (a) miles-tinker mainline** (native LoRA), one branch: neulab/miles-tinker `msl-kl` updated by a merge
(`45a8974f2` = mainline `f8cf16be` + the ported KL term, history keeps `9c9bd0d39..a7714c298`); D3 labels as today
(shift -1); D4 synchronous push; D5 base restore by reload from shared storage; D6 the miles patch is the KL term (+ the
disk-delta dtype cast, finding 4); **one SGLang for pool and trainer: 1.0.1** (`miles-dev-202612110843.sif`).

| piece | where | state |
|---|---|---|
| pool (S1) | `src/infra/{contracts,launch,pool}` | done; agents run `python -m src.infra.pool.agent` |
| trainer-engine job (S3) | `src/infra/trainer_job` | done; serve_tinker args identical to harnessforge for msl-kl runs |
| weights (S4/S5) | `src/infra/weights/{sink,pusher,records,stream,host_apply}` | done; parity replays of both smokes match |
| mainline flavour | `BACKEND_MILES=mainline` (backend.py / backend.pbs / serve) | done; `msl-kl` flavour unchanged and still the default |
| trainer image | `miles-dev-202612110843.sif` + `~/hf-dev/train/extra-site-mainline` (tinker 0.40.1 + pyqwest) | the image ships no tinker SDK |
| miles-tinker | detached worktree `~/hf-dev/train/miles-tinker-msl-kl-<commit>`, pinned by commit in backend.py | `bd695fc99` = `45a8974f2` + 3 fixes (findings 4, 7, 9); pushed to `msl-kl` (fast-forward) |
| trainer algorithm | `~/hf-dev/train/platoon-msl-main-venv` (platoon 0.7.2 + tinker 0.40.1) + `docs/port/platoon-0.7-msl.patch` | mainline accepts only tinker 0.40.1 clients |
| pool image | training-stack specs (`labsel*-plat`, `9b-lendtest`, `q36-lend`) and the eval specs (`q36-eval*`, `9b-eval*`, `mlexpert-eval`, `q36-cc`, `mlexpert-cc`) on miles-dev (SGLang 1.0.1) | `POOL_SIF=/home/aci18914wh/mho-model-harness-optimization/miles.sif` (or the spec's `sif`) brings back SGLang 0.5.20 to reproduce old numbers |
| host-local weight work (S7) | `src/infra/weights/agent_channel.py` + the node agent (`weights` feature) | done; adapters staged per host, deltas applied by the agents (no `/pull_weights`), host-local dir removed at unlend |
| fleet (S2) | `src/infra/fleet` (+ `src/sandbox/fleet_client.py`) | done; host jobs run `python -m src.infra.fleet`, `harnessforge_src` dropped from the specs |
| removal (S7) | `third_party/harnessforge` deleted; `tests/infra/test_no_harnessforge.py` | done |

### GPU findings (each fixed and covered by a test)

1. mainline asserts the trainer loads the engines' frozen HF base: no `--ref-load` (torch_dist) for mainline full FT;
2. ... it loads through megatron-bridge (`--megatron-to-hf-mode bridge`), as mainline's full-FT examples;
3. mainline external rollout needs `--rollout-num-gpus` (its e2e test passes it; without it: no SGLang model group);
4. mainline disk-delta refused Qwen3.5's F32 tensors trained in BF16 (`linear_attn.A_log`): msl-kl's disk-delta cast
   ported onto mainline (`7b4d70fee`);
5. tinker 0.40's LoRA client asks for `train_unembed=True`; mainline refuses a layout other than its targets: the
   platoon patch passes `PLATOON_LORA_TRAIN_UNEMBED`, MSL sets 0 for LoRA (the old 35B recipe: attn + mlp);
6. an auto-stop watcher outlived a manual `down trainer` + `up` and tore the new run down: it now exits when the run's
   trainer job is no longer the one it watches, and `down trainer` clears the job;
7. mainline's gateway refuses loss inputs a loss does not read: with `--tinker-kl-coef > 0` every loss but
   cross_entropy now reads (and requires) `weights` (msl-kl `bda9bd66a`);
8. without a KL (35B) the experiment-norm weights are not sent (`PLATOON_EXPERIMENT_NORM_WEIGHTS`, set from the run
   config);
9. tinker 0.40's client combines metrics by `name:reduction`: the KL term's per-datum metrics are reported as
   `<key>:sum` (msl-kl `bd695fc99`);
10. `down experience` no longer aborts the teardown when the service is already gone.

### GPU smokes on the new stack (pool SGLang 1.0.1, mainline trainer engine, platoon 0.7.2, MSL pusher)

| | 9B full FT + KL 0.01 (`infra-smoke9c`) | 35B LoRA r16 (`infra-smoke35b`) |
|---|---|---|
| stages | all 5 passed; 3 steps (9 / 11 / 12 datums), 24 experiences consumed | all 5 passed; 3 steps (9 / 12 / 13 datums), 24 consumed |
| pushes | disk-delta via the sink: v1..v5 -> labels 0..4 (warmup, launch, 2 steps, final), 4.4-7.0 s each on 8 engines (host pull 2.0-2.3 s) | adapters `msl@1..5` (launch, 3 steps, final) loaded on 8 engines, 37-48 s each (2.4 GB, stacked 3D experts) |
| forwarder records | 755 calls, 0 unaligned: engine versions 0 (490), 1 (118), 2 (120), 3 (24), 4 (3) | 678 calls, 0 unaligned: base v0 (285), then `msl@1..5` (48 / 137 / 195 / 12 / 1), source `adapter` |
| KL | `optim/kl_ref_weighted` 0.0009 at step 3 | KL 0 (as the old recipe) |
| exports | `hf/step_0` = v3, `step_1` = v4 | `hf/step_0..2` (adapter dirs) |
| teardown | auto-stop: unlend (base reload verified), all jobs gone | adapters unloaded, base untouched (versions 0), all jobs gone |

The 35B adapter load above was ~5x slower than msl-lora's 7-8 s (2.4 GB per engine read from /groups by 8 engines at
once). Fixed in S7 by host-local staging through the node agents, and the 9B deltas moved to the agents too:

### S7 smokes: host-local weight work by the node agents (frozen worktree, 2 rt_HF each)

| | 9B full FT + KL 0.01 (`infra-smoke9f`, commit `fdf958b`) | 35B LoRA r16 (`infra-smoke35c`, commit `c357168`) |
|---|---|---|
| pushes | labels 0..4 on 8 engines, all ok; host pull by the agents (`pull_via agents`, no `/pull_weights`): 0.21 / 2.62 / 2.62 / 2.62 / 0.21 s; push 5.8 / 7.1 / 7.1 / 7.4 / 4.9 s | `msl@1..5` on 8 engines, all ok: 3.1 / 2.3 / 2.3 / 1.9 / 2.1 s (was 37-48 s), of which staging 1.4-1.8 s (2.56 GB copied once per host to /dev/shm) |
| forwarder records | 822 calls, 0 unaligned | 620 calls, 0 unaligned: base (271), then `msl@1..5` (28 / 101 / 152 / 43 / 25) |
| cleanup | unlend removed the run's /dev/shm dir (`host_local_removed` in rollout.json) | retired adapters' local copies removed; unlend removed the run's /dev/shm dir |
| teardown | auto-stop, all jobs gone | auto-stop, all jobs gone |

The 9B gate (`~/infra-work/smoke_gate.py`, written to `~/infra-work/infra-smoke9f.done` after the run ended) checks labels
0..4, all engines ok, `pull_via agents` only, 0 unaligned calls, the host-local dir recorded as removed, and the teardown.
A first attempt (`infra-smoke9e`) never trained: one engine on hnode416 hung twice in SGLang's prefill CUDA-graph capture
(same GPU, 22.6 GB available), the pool readiness wait timed out; torn down, rerun as 9f.

S2 checks: `tests/infra/test_fleet.py` (fake-provider host: exec / stdin / upload / download / stop through
`fleet_client`); 1-host CPU smoke `sbh-msl-infra-s2` (real hpc-sandbox pod in 39 s, exec, relayed route); the new
controller pings hosts still running the old daemon (same protocol).

Known gaps: replaying weights into an engine that restarted mid-run (F1's stream-keyed host checkpoint is done, the
replay is not). The eval specs moved to SGLang 1.0.1 (below); the 35B base is re-measured on it after the merge.

### Old-vs-new pool parity (for the record; job 3291579)

Fixed prompts (32 chat prompts, tokenized once and sent as input_ids), greedy, 64 new tokens, prompt + output logprobs;
TP1 engines of SGLang 0.5.20 (`miles.sif`) vs 1.0.1 (`miles-dev`), same weights. `/groups/.../infra-design/pool-parity/`.

| model | exact sequence match | token match | mean abs dlogprob, generated (common prefix) | mean abs dlogprob, prompt tokens (max) |
|---|---|---|---|---|
| Qwen3.5-9B base | 30/32 (93.8 %) | 99.4 % | 0.0026 | 0.0099 (0.19) |
| Qwen3.6-35B-A3B base | 24/32 (75 %) | 89.6 % | 0.0045 | 0.074 (0.84) |

The 9B is numerically the same model across the two SGLang versions; the 35B MoE moved more on prefill logprobs (kernel
/ routing changes between 0.5.20 and 1.0.1). Eval baselines measured on 0.5.20 are not directly comparable for the 35B;
re-measure the 35B base on 1.0.1 before comparing new 35B evals to them.

**Eval specs on 1.0.1 (2026-12-24).** The Lite / lab eval pools (`msl-pool-q36-eval*`, `msl-pool-9b-eval*`,
`msl-pool-mlexpert-eval`) and the Claude Code pools (`msl-pool-q36-cc`, `msl-pool-mlexpert-cc`) now start on
`miles-dev-202612110843.sif`. CPU check in both images (`~/infra-work/eval_spec_probe.{sh,py}`): every switched spec's
engine argv (rendered by the agent + the keyed launcher's keys) parses, the CC pools' parsers exist (reasoning `qwen3`,
tool calls `qwen3_coder`), the router args parse, and each `msl.request_defaults` validates as an SGLang chat request,
with its `chat_template_kwargs` rendering through the model's chat template. Baselines measured on 0.5.20 are
comparable to 1.0.1 numbers only within seed noise (the lpdiff investigation of the 35B prefill differences); the 35B base
is re-measured on 1.0.1 right after the merge. To reproduce an old number exactly, start the pool with
`POOL_SIF=/home/aci18914wh/mho-model-harness-optimization/miles.sif` (SGLang 0.5.20); the spec's `sif` can be set the same way.

### 35B stage (b) on the new stack (2026-12-24, `scripts/port/lora_parity_test.py`, `PARITY_FRESH=512`)

8 recorded 35B prompts (42k-126k tokens) freshly sampled at the base on a lent SGLang 1.0.1 engine (trainer and sampler
share weights and SGLang version; the old spool was recorded on 0.5.20), through the mainline LoRA trainer engine
(TP2 x EP8, CP1, r16) at its initial adapter, one PPO step (lr 1e-5), again. `/groups/.../infra-design/stage-b-mainline/`.

| | mainline LoRA (now) | msl-lora (2026-12-23) |
|---|---|---|
| trainer vs sampler mean abs dlogprob, init | 0.0201 | 0.0199 |
| mean signed / ESS / max abs | -0.0043 / 0.9967 / 0.53 | -0.0008 / 0.997 / 0.51 |
| one PPO step (530k tokens incl. a 126k datum) | 91.3 s, 10.9k tok/s, no OOM | 86.5 s, 6.2k tok/s |
| after the step: mean abs / ESS | 0.0229 / 0.9957 | 0.0229 / 0.996 |

Same-batch MILES-vs-miles-tinker LoRA parity: still not comparable. Mainline's native LoRA trains per-expert adapters
(stacked 3D experts) and separate GDN q/k/v/z targets; the MILES LoRA path trained shared-outer expert adapters and the
fused GDN in_proj. Grad norms differ by construction; the logprob gap above is the comparable part.
