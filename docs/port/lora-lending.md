# LoRA on the new training path: lending LoRA pools to the miles-tinker backend

Status: design + implementation (branch `port/lora-lend`, miles-tinker branch `msl-lora`). Context: C1b
(`platoon-lend.md`) lends full-FT pools; the 35B (Qwen3.6-35B-A3B) trains a LoRA adapter (`qwen36.md`), and until now
`msl_lend` refused LoRA pools because miles-tinker had no way to push an adapter into engines it did not start.

## What existed

| where | what | gap for lending |
|---|---|---|
| miles-tinker `--tinker-train-mode lora` | multi-LoRA slots (`--multi-lora-n-adapters`); every `save_weights_for_sampler` pushes the slot's adapter under a **new name** `<model_id>@<version>` (`service._publish_sampler` -> `actor.push_slot` -> `WeightUpdater.push_adapter`), keeps the newest `--tinker-sampler-versions-to-keep` (3) loaded, unloads older ones | the only LoRA transport is `broadcast`: an NCCL group trainer <-> every engine + a pause/register/begin/end session per push. Disk-delta refuses LoRA. |
| miles-tinker external mode (`--rollout-external`) | attaches engines it did not start; checks `enable_lora` on them in LoRA mode | broadcast into another job's engines needs NCCL across jobs and pauses them every push; over-the-wire adapters are not reloadable by SGLang (a restarted engine cannot get them back) |
| MHO PR #88 (harnessforge `gateway.train_mode lora`) | the gateway config for the tinker LoRA mode (slots, rank, alpha, targets, triton, bridge mode, `--no-gradient-accumulation-fusion`), 131k LoRA probe at TP4 passed | engines are miles-managed; `weight_sync` must be broadcast |
| MSL LoRA pool (`msl-pool-q36-lora.json`, `msl_pool.load_adapter`, forwarder `lora_path`) | the old miles path's adapter hot-load: `<pool>/adapter.json` names the adapter, the forwarder names it per call and records its version (`weight_version_source: adapter`) | written by the weight watcher (old path); shared-outer expert layout |
| SGLang 0.5.20 (`miles(_latest).sif`) | `/load_lora_adapter {lora_name, lora_path}` (admin route), `/unload_lora_adapter` (waits for in-flight requests of that adapter), `/v1/models` lists adapters, requests pick an adapter with `lora_path` (= the name), a disk-loaded adapter is reloadable after eviction, per-expert and shared-outer MoE LoRA layouts | `weight_version` is per engine, not per adapter: it cannot label an adapter |

## Push mechanism: disk-lora (new miles-tinker transfer mode)

`--update-weight-transfer-mode disk-lora` (`protocols/disk_lora.py`), the LoRA twin of disk-delta:

1. `push_adapter(name)` streams the slot's HF-named adapter tensors exactly as broadcast would (same iterator, same
   names, rank-trimmed); rank 0 holds the gathered adapter (PP = 1 under multi-LoRA) and writes a PEFT dir
   `<--update-weight-disk-dir>/<name>/`: `adapter_model.safetensors`, `adapter_config.json` (= the config broadcast
   registers: r, lora_alpha, target_modules, ...), `version.json`. Written as `.<name>.partial`, renamed when complete.
2. Rank 0 has **every** engine `/load_lora_adapter` it (in parallel, admin route, the pool's single key). A load is
   atomic per engine: the name is either fully registered or absent. No pause, no drain, no base change; calls on
   older names keep running.
3. Only when every engine loaded it, rank 0 writes `<disk dir>/current.json` `{name, version, path, engines}` and the
   version state file. A failed load raises (the push fails, `current.json` keeps naming the previous version).
4. Retirement (`actor.unload_adapter`, the service's keep-3 rule): engines unload, then the directory is deleted
   (never the one `current.json` names).
5. An engine that comes back as a new generation (restarted by its node agent: base only) gets the resident adapters
   re-loaded at the next connect (before the next push / unload).

Chosen over broadcast because: no NCCL group across PBS jobs, no pause of the lent engines per step (the push is a
~0.5-2 GB file write + parallel loads; the old bench measured 1.4 s per engine load), restarts are recoverable
(disk adapters are reloadable), and each version's directory *is* the `hf/step_N` adapter export.

Alternative considered: merged weights through disk-delta into non-LoRA engines (the old 35B default, no 28-40% LoRA
decode slowdown). In LoRA mode every targeted tensor changes each step (~all of the 67 GB), so each push is a dense
67 GB delta written + pulled per host + a full reload with drain (~2 min per step measured on the old path). Kept as a
follow-up if decode speed matters more than push cost.

## Versioning

- Name = `<model_id>@<sampler version>`; `current.json.version` = sampler version + `--weight-version-offset`
  (`auto`: the state file `<disk dir>.version.json`, so a restarted backend continues). Same numbering as full-FT
  disk-delta: the launch push is v1, the weights after k optimizer steps v(k+1); `SPOOL_VERSION_SHIFT=-1` unchanged.
- `msl_lend.lend` puts `adapter_record = <trainer run>/adapters/current.json` on the lent entries in `pool.json`.
- Forwarder (`FWD_INCLUDE_LENT_TO`): a chat call routed to a lent engine names the run's current adapter
  (`lora_path`, record cached 3 s) and records its version with `weight_version_source: "adapter"` (exact: the request
  names its weights). Before the first push there is no record: the call runs on the base, recorded as the engine's
  version 0 (source `engine`). An engine answering 400 "never been loaded" (restarted after the last push) is skipped
  for 60 s and the call retried on another lent engine.
- Unlent engines of a LoRA pool keep the pool's own `adapter.json` (old watcher path), per engine.

## Lend / unlend

- `lend` on a LoRA pool (`"msl": {"lora": true}`) checks, per engine, with the key: `enable_lora`, `max_lora_rank >=
  rank` (16), **no** `experts_shared_outer_loras` (miles' multi-LoRA trains the per-expert layout only),
  `max_loaded_loras >= keep + 1` (4), and no adapters already loaded (a previous run's leftovers). `rollout.json`
  gets `lora`, `adapter_dir`, `adapter_record`, `lora_rank`, `lora_keep`.
- `unlend` clears `forward`, unloads **every** adapter from the lent engines (SGLang's unload waits for in-flight
  calls), verifies `/v1/models` lists none (else the nodes stay lent), and returns the nodes **without** a base reload
  (`SGLangPool.unlend(reload=False)`) unless an engine reports a `weight_version` other than the pool policy. The base
  is never written by disk-lora, so the 67 GB x 8 reload (~3 min) is skipped.

## Memory (lent engines)

Pool spec `configs/pool/msl-pool-q36-lend.json`: TP1 engines with `enable-lora`, `max-lora-rank 16`,
`lora-target-modules all`, `max-loaded-loras 5`, `max-loras-per-batch 4`, triton backend, per-expert layout.
Per-expert rank-16 LoRA on 256 experts x 40 layers is ~0.92 B params (~1.85 GB bf16) per GPU buffer slot, so 4 slots
~7.4 GB of the 141 GB (weights 67 GB); the rest stays KV. The adapter file per version is ~2 GB (attention + GDN +
routed + shared experts). LoRA engines decode 28-40% slower than plain ones (qwen36.md bench); this is the price of
the adapter path.

## Trainer layout and long context (35B)

Old miles path (`run_q36*.sh`, `run_train.py _lora_overrides`): r16 / alpha 32, lr 1e-5 (lab3 5e-6), KL 0, targets
attention qkv/proj + GDN in/out proj + routed + shared experts of the decoder layers, shared-outer expert LoRAs,
TP2 x CP4 x EP8, bshd, micro-batch 1, 1 trainer node; samples up to ~119k tokens (cap 131072 = `SPOOL_MAX_TOKENS`),
pool context 262144.

New path (backend `src/platoon_spool/backend.py`, rollout.json `lora`): 1 rt_HF node, **TP2 x EP8 (ETP1), CP1**,
thd packing (multi-LoRA requires it), dynamic batch `max_tokens_per_gpu = 131072`, log-prob chunk 1024, full
recompute, same rank / alpha / lr / targets, per-expert layout, `--megatron-model-type qwen3.6-35B-A3B_multilora`
(= the 35B model args without `--moe-permute-fusion`, which multi-LoRA MoE refuses).

- **CP + LoRA**: the tinker gateway asserts `context_parallel_size == 1` in every mode (it returns per-datum
  logprobs). MHO's "131k LoRA ok" was the 9B-class model at TP4 without CP. A headwise CP implementation exists for
  full FT on miles-tinker `origin/feature/full-ft-cp` (not on `msl-kl`); LoRA + CP is not implemented anywhere. For
  the 35B, CP1 relies on TP2 + SP and chunked log-probs: the old path's CP1 OOM was 45 GiB of unchunked fp32 logits at
  98k tokens; the hidden size is 2048 and EP8 leaves ~11 GB of weights per GPU. Whether a 131k datum fits is checked
  by the GPU stages; if not, the fallbacks are `BACKEND_MAX_TOKENS` 98304 (drops longer segments, like C4's cap) or
  porting the CP branch to LoRA.
- **TP/EP grads**: multi-LoRA ran Megatron's finalize hook after every `forward_backward` call while grads
  accumulate across the optimizer window, so the explicit TP/EP SUM of params tagged `_lora_grad_sum_group` counted
  earlier units TP/EP-size times (the gateway warned "prefer TP=1, EP=1"). miles-tinker `42c3d7b1f` sums them once
  per window, at `optim_step`. Only the Inkling LoRA plugin tags params that way; the bridge's MultiLoRALinear
  (Qwen3.5 / 3.6, the 35B here) tags none, so this fix does not change the 35B (its TP/EP adapter grads come from the
  bridge's own autograd collectives). It stays on `msl-lora` for Inkling-style adapters.
- **KL**: miles-tinker's KL reference is the full-FT starting weights; for LoRA the backend refuses `KL_COEF != 0`,
  as the old 35B recipe did (`run_train.py`).

## Exports

`hf/step_N` = adapter version N + 2 (same map as full FT), hard-linked from `<trainer run>/adapters/<name>/` by
`src/platoon_spool/export.py` `LoraExporter` (host python; survives retirement), with `HF_EXPORT.json
{"adapter": true, "base": ...}` and `hf/latest.json`. A merged export (base + adapter) is not produced; MSL's LoRA
pool path and the weight watcher (`adapter_dir()`) load adapter dirs directly.

## Files

- miles-tinker `msl-lora`: `protocols/disk_lora.py`, `protocol.py` (factory), `updater.py` (adapter config hook),
  `actor.py` (retire on unload), `sglang_api_client.py` (`load_lora_adapter`), `arguments.py` / `rollout_external_args.py`
  (mode), `lora/executor.py` + `lora/utils.py` + `model.py` (TP/EP grad window), `tinker_args.py`,
  `scripts/models/qwen3.6-35B-A3B_multilora.py`; tests `test_disk_lora.py`, `test_lora_marked_grad_window.py`.
- MSL: `src/pool/msl_lend.py`, `src/relay/node_forwarder.py`, `src/platoon_spool/{backend,frontend,export}.py`,
  `configs/pool/msl-pool-q36-lend.json`, `configs/runs/labsel-35b.yaml`; tests `tests/pool/test_lora_lend.py`,
  `tests/pool/test_forwarder_lora.py`.

## GPU stage (a): 1-node lend / push (2026-12-23, passed)

`scripts/port/lora_lend_test.py` in an rt_HC job (3282048): pool `msl-pool-q36-lend` (1 rt_HF, 8 TP1 LoRA engines)
+ the backend (`backend.pbs`, 1 rt_HF, job 3282122: miles-tinker `msl-lora`, TP2 x EP8, disk-lora) with
`FRONTEND_CMD = scripts/port/lora_lend_client.py`; MSL forwarder in local mode with `FWD_INCLUDE_LENT_TO`.
Summary: `/groups/gai51740/aci18914wh/msl/lora-lend/stage-a/summary.json`.

| step | result |
|---|---|
| pool start / lend | 751 s (cold) / 14.2 s; LoRA checks passed (enable_lora, max_lora_rank 16, max_loaded_loras 5) |
| before the first push | 8 calls through the forwarder: base, recorded `(lora None, v0, source engine)` |
| backend ready | 370 s after start (35B LoRA, TP2 x EP8, 8 cells attached) |
| push v1 (launch, B = 0) | adapter 1.89 GB, all 8 engines loaded in 8.0 s, `save_weights_for_sampler` 11.6 s; 8 calls recorded `(model-...@1, v1, adapter)`; probe logprobs under v1 = base exactly (mean abs diff 0.0) |
| push v2 (3 SGD steps on the probe, lr 1e-4) | 11.7 s; 8 calls recorded `(model-...@2, v2, adapter)`; probe mean logprob base -3.545 -> v2 engine -0.4787 vs trainer -0.4778 (mean abs diff engine vs trainer 0.014, vs base 3.07): the served adapter is the trained one (expert-LoRA export OK, per-expert layout); engine 0 = engine 5; v1 still served unchanged |
| end | frontend exit -> `hf/step_0` + `latest.json` exported, backend stopped, unlend: 2 adapters unloaded per engine, no adapter left, **no base reload**, all versions 0, base probe logprobs identical to before the lend, router back to 8 workers, nothing lent |

A first attempt failed before training: the backend was qsub'd with `-V` from inside the rt_HC job and inherited
`RTYPE=rt_HC` (no GPUs); the test now scrubs PBS / resource variables before `qsub -V`.

## Findings from the GPU stages (fixed)

- **MTP head** (miles-tinker `c06f11c32`): the bridge builds Qwen3.5/3.6's MTP layer from the HF config whatever
  `--mtp-num-layers` says, and the untrained head runs a full-vocab loss over every whole sequence: a 126k-token
  forward at TP2 OOMed allocating 58 GiB of fp32 MTP logits (stage b, first attempt), and its auxiliary gradient
  reaches the trunk's adapters. LoRA mode now builds the model without it unless `--enable-mtp-training`.
- **Tokenizer for the frontend**: platoon's renderer loads `Qwen/Qwen3.6-35B-A3B` from the HF hub cache offline
  (`HF_HUB_OFFLINE=1`); the first stage-c attempt failed there. The cache entry
  `~/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B` now holds the snapshot's tokenizer/config files (copied
  from `/groups/.../base/hf/Qwen3.6-35B-A3B`).
- **qsub -V from a job**: a backend qsub'd with `-V` from inside an rt_HC job inherits `RTYPE=rt_HC` (no GPUs);
  `launch_lab.sh` runs on the login node and is not affected; the test drivers scrub the job's variables.

## GPU stage (b): one batch on the LoRA backend vs the sampler (2026-12-23)

`scripts/port/lora_parity_test.py` (rt_HC 3282379; own pool `msl-pool-q36lendb` + backend 3282466, miles-tinker
`c06f11c32`): 8 recorded 35B calls from `labeval-q36-base` (the last call of each of the first 8 trials: 42k-126k
tokens, 1,398 response tokens; base weights, no presence penalty) through the backend at its initial adapter (= base),
then one PPO step (lr 1e-5, advantages +1/-1). `/groups/.../lora-lend/stage-b/parity-backend.json(.npz)`.

| | miles-tinker LoRA (TP2 x EP8, CP1, thd) | old MILES LoRA gap test (qwen36.md: TP2 x CP4 x EP8, bshd, 8 sequences of the same spool) |
|---|---|---|
| trainer vs sampler, per token, mean abs | 0.0199 | 0.0070 as logged (MILES' reduction reads ~half the per-token value, i.e. ~0.014) |
| mean signed diff | -0.0008 | -0.0011 |
| ESS | 0.997 | 0.994 |
| max abs | 0.51 | - |
| 126k-token datum | forward 62 s for the batch, step 86.5 s (6.2k tok/s, 3 units), no OOM | needed CP4 |
| after one step (lr 1e-5) | mean abs 0.0229, ESS 0.996, grad_norm 2210 (unnormalized sum loss: weights 1/len per datum, 530k tokens) | - |

Not a same-batch MILES-vs-tinker comparison: the MILES side is its recorded gap test on 8 sequences of the same spool
(not necessarily the same 8), and the expert-LoRA layouts differ (MILES: shared-outer, miles-tinker: per-expert), so
grad norms are not comparable. The first attempt OOMed (58 GiB MTP logits, fixed by dropping the untrained MTP head).

## GPU stage (c): 3-step labsel smoke on the default path (2026-12-23, passed)

`stage_c_chain.sh` (run `lora35-smoke2`): `run_labsel.sh` with `TRAINER_BACKEND=platoon EXPERIENCE=1
DISPATCH_AGENT_KIND=external`, `RUN_CONFIG=configs/runs/labsel-35b-smoke.yaml`, `POOL_SPEC=msl-pool-q36-lend.json`,
the labsel smoke fleet (1 x 8), 2 toy tasks. Pool 1 rt_HF + backend 1 rt_HF + rt_HC (fleet, experience service,
client).

- Backend ready in 6 min; platoon ran 3 steps (13 / 11 / 10 datums, 113 / 204 / 147 s per step, grad_norm
  0.019 / 0.048 / 0.052), experience service: 33 experiences scored, 24 consumed.
- disk-lora pushes v1..v5 (launch, 3 steps, platoon's final save): 1.89 GB each, written in 1.2-1.4 s, loaded on 8
  engines in 6.7-8.1 s.
- Spool: 660 calls, 0 unaligned; 307 before the first push (base, `engine` v0), then 71 / 154 / 91 / 15 / 22 calls
  on adapters v1..v5, each recorded with `weight_version_source: adapter` and its version.
- `hf/step_0..2` exported (+ `step_3`: platoon's final save re-published v4's adapter as v5; the exporter now skips
  unchanged versions), `latest.json` adapter-only.
- End: unlend unloaded 24 adapters (3 kept per engine x 8), base untouched (all engines version 0), nodes returned;
  auto-stop tore down the fleet, service, client and pool. The first attempt (`lora35-smoke1`) failed at the
  frontend's tokenizer (HF cache), see above.

## What remains before LoRA is a default

- A same-batch MILES-vs-miles-tinker parity with grad norms needs one adapter layout on both sides (MILES per-expert
  LoRA, or shared-outer in miles' multi-LoRA); the logprob gap above is the comparable part.
- A long run at scale: batch 49+, real tasks, several pool nodes; the 28-40% LoRA decode slowdown of the engines
  applies to every rollout.
- 131k: the backend handled a 126k-token datum in a 530k-token batch at CP1; longer contexts (the pool serves 262k)
  would need CP for LoRA in miles-tinker.
- No KL under LoRA (as the old recipe). Merged `hf/step_N` exports are not produced (adapter dirs only).
- The frontend needs the tokenizer in the HF cache (done on ABCI for Qwen3.6-35B-A3B); a fresh machine needs it too.
