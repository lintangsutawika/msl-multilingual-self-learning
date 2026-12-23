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
- **TP/EP grads (fixed)**: multi-LoRA ran Megatron's finalize hook after every `forward_backward` call while grads
  accumulate across the optimizer window, so the TP/EP SUM of replicated LoRA params' partial grads counted earlier
  units TP/EP-size times (the gateway warned "prefer TP=1, EP=1"). MSL windows have many units (unit budget 262k
  tokens), so the 35B at TP2 x EP8 needed this fixed: the executor now sums those grads once per window, at
  `optim_step`, for the stepped slot (DP all-reduce stays per call: it is linear).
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
