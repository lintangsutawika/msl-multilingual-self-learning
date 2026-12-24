# Lending MSL pool nodes to a trainer engine (miles-tinker) (port step C1b)

Context: the platoon port (design study: `platoon_port_design.md`, section 3 and C3 of section 6). With
`TRAINER_BACKEND=platoon` the MILES trainer (`scripts/trainer.sh`) and the client's weight watcher are replaced by a
trainer engine (miles-tinker) in **external mode**: it attaches to engines of MSL's own SGLang pool
(`--rollout-external --rollout-external-engine-addrs`) and pushes disk-delta weights into them. MSL's rollout side is
unchanged: the forwarder keeps routing the lab agents' calls, now to the engines lent to its own run, and records the
version each engine reports.

Names: **miles-tinker** (Tinker API server + Megatron trainer + weight push to the lent engines) is the **trainer engine**;
**platoon** (the trainer client) is the **trainer algorithm**; MSL's dispatcher, forwarder and spool are the rollout side. Nodes
are lent "to the run's trainer engine". (MHO/harnessforge call the Trainer job the "gateway", e.g. `harnessforge.train.gateway`.)

This is the same mechanism harnessforge/MHO uses (`harnessforge/docs/train.md`, "External mode" and "Lending pool
nodes to a trainer"); this page covers MSL's parts.

## Pieces

| piece | where |
|---|---|
| lend / unlend / lent (MSL keys, checks, rollout.json, forward flag) | `src/pool/msl_lend.py`, CLI `scripts/port/pool.sh lend\|unlend\|lent` |
| single-key pools | `src/pool/msl_pool.py` (`"msl": {"single_key": true}`) |
| forwarder opt-in | `src/relay/node_forwarder.py` (`FWD_INCLUDE_LENT_TO`, `FWD_INCLUDE_UNLENT`) |
| no weight watcher | `scripts/rollout.sh` (ignores `LATEST_FILE` when `FWD_INCLUDE_LENT_TO` is set) |
| launcher | `scripts/port/launch_lab.sh` (`TRAINER_BACKEND=platoon`), `run_labsel.sh`, `run_labsel_smoke.sh` |
| specs | `configs/pool/msl-pool-labsel-smoke-plat.json` (smoke), `configs/pool/msl-pool-9b-lendtest.json` (lend test) |
| tests | `tests/pool/test_platoon_lend.py`, `tests/pool/test_forwarder_lent.py` (fake keyed engines) |

## Pool tooling: nothing to change

MSL pools run harnessforge's pool code vendored in `third_party/harnessforge` (2026-11-27). Its `pool/*.py` are
byte-identical to `~/hf-dev/pool-lend`, `harnessforge-main`, `-maxrl`, `-opcd` and the opcd worktree: the node agents
already advertise `features: ["lend"]`, and `SGLangPool.lend/unlend` are there. Every MSL pool started from this
repo can be lent; no separate pool-tooling copy is needed.

## Image: `miles.sif` is kept

(Superseded 2026-12-24: the training-stack and eval pool specs start on `miles-dev-202612110843.sif`, SGLang 1.0.1;
`POOL_SIF=/home/aci18914wh/mho-model-harness-optimization/miles.sif` still selects this image. See docs/port/infra-ownership.md section 8.)

Both SIFs carry the same SGLang, byte for byte (all 3,618 `.py` files under `/sgl-workspace/sglang/python/sglang`
hash-equal; 0.5.20.dev56+g3283911, sglang-router 0.3.2, `/pull_weights` present). `miles.sif` is built *from*
`miles_latest.sif` (its label: `deffile.from: .../miles_latest.sif`), so the engines run the same server code either
way. MSL keeps `miles.sif` so its evals and runs stay on one image. The disk-delta endpoints the trainer engine calls
(`/pull_weights`, `/pause_generation`, `/flush_cache`, `/update_weights_from_disk`, `/continue_generation`) are all in it.

## Keys

MSL engines start with `--api-key` and `--admin-api-key` (`src/pool/keyed_launch.py`). SGLang 0.5.20's rule
(`srt/utils/auth.py`):

- `/health*` and `/metrics*` are always open;
- admin routes (`ADMIN_OPTIONAL`: `update_weights_from_disk`, `pull_weights`, `pause/continue_generation`,
  `flush_cache`, `update_weight_version`, ...) need the **admin** key when one is set (the API key is not accepted);
- everything else (`/v1/*`, `/generate`, `/server_info`, `/model_info`) needs the **API** key.

So:

- **miles sends one key** (`--sglang-api-key`). A pool for a backend must use `"msl": {"single_key": true}`: both
  key files hold one secret, which unlocks both kinds of routes. `launch_lab.sh` refuses `TRAINER_BACKEND=platoon`
  without it.
- **harnessforge's checks** (`harnessforge.train.external.check_engine`) call `/server_info` and `/model_info`
  without a key and get 401 from any keyed engine. `msl_lend.check_engine` runs the same checks with the key
  (msl_pool's `_install_auth`, which also covers harnessforge's `lend/unlend` control calls).
- **Agents never reach admin routes.** With one key the forwarder's injected key would unlock them, so the forwarder
  now refuses (403) every SGLang admin route, whatever the key setup (path normalized: dot segments, `//`, a
  `/sessions/<trial>` prefix).
- `rollout.json` names the key **files** (`api_key_file`), never the key.

**Not yet true on the miles side (C3 blocker):** miles-tinker `external-engines-fixes` (`~/hf-dev/train/miles-tinker-ext-run`)
sends the key only in its health probes (`external_engines.py:120`, `server_cell.py:177`). `SGLangApiClient` (server_info,
pull_weights, pause/continue, flush_cache, update_weights_from_disk, update_weight_version) and the rollout
`/generate` client send no `Authorization` header, so every one of those calls gets 401 from a keyed engine. The
trainer engine needs a small miles patch: send `Bearer <sglang_api_key>` on every engine request (the
`GeneralHttpClientProvider` client's default headers and the rollout HTTP client). It should also read the key from a
file or env, not argv: `--sglang-api-key <key>` would put it in `ps` and the job log.

## Lend / unlend

LoRA pools (the 35B) are lent too: the backend pushes adapters with miles-tinker's disk-lora sync, see
`lora-lending.md` (extra lend checks, the run's adapter record, unlend unloads the adapters without a base reload).

```bash
POOL_SPEC=configs/pool/msl-pool-labsel-smoke-plat.json scripts/port/pool.sh lend --to msl-backend-<name> --node 0 \
    --run-dir /groups/.../runs/trainer-<name> [--on-restart latest|down] [--hf-checkpoint <path>]
scripts/port/pool.sh lent                 # lent nodes, their engines' weight_version, held engines, router workers
scripts/port/pool.sh unlend --to msl-backend-<name> --run-dir /groups/.../runs/trainer-<name>
```

`lend` (`msl_lend.lend`):

1. Refuses: a pool policy path that is not the
   trainer's checkpoint (`--hf-checkpoint`, default the pool policy); a non-integer policy id; nodes lent to
   another run; fewer than `gpus_per_node / tp` healthy engines per node.
2. Writes `<run-dir>/engine_restart_policy.json` = the pool's **base** policy with its integer id (`"0"`).
   A lent engine that dies is restarted by its node agent on this file (`on_restart=latest`), never on a later
   export (the trainer engine replays every delta from the base onto a new engine generation; deltas applied to an
   export would be applied twice). Until the replay it reports `"0"`, so the forwarder records its calls as base
   samples (honest; the stale filter drops them).
3. `SGLangPool.lend`: the lent nodes go into `pool.json` `lent`; node 0's agent drops their engines from the router;
   lend waits until the router no longer lists them and their in-flight requests drained.
4. Checks each lent engine with the key (local `model_path` == checkpoint, `tp_size` 1, `weight_version` == pool
   policy or unset). On any problem the nodes are returned and `rollout.json` says `refused`.
5. Sets `"forward": true` on the lent entries (see the forwarder below) and writes `<run-dir>/rollout.json`:
   harnessforge's fields (`status: lent`, `pool_id`, `state_root`, `nodes`, `engines` host:port, `engine_local_dir`,
   `policy`) plus `pool_spec`, `run_id`, `engine_urls`, `hf_checkpoint`, `restart_policy_file`, key file paths.
   `engine_local_dir` defaults to `/dev/shm/<user>-mslbackend-<run>-<timestamp>/engine-local` (host-local, run-unique;
   18 GB per host for the 9B, RAM-backed until the pool job ends).

`unlend` (`msl_lend.unlend`): clears `forward` first (the forwarder stops sending new calls within 10 s), then
`SGLangPool.unlend`: reloads the pool's policy into every live lent engine (`update_weights_from_disk`, in-flight
requests aborted) and verifies `weight_version`; only then are the nodes returned to the router. If the reload fails
the nodes stay lent and `rollout.json` records `unlend_error`. Idempotent.

## Forwarder

`FWD_INCLUDE_LENT_TO=<run id>` (needs `POOL_SPEC` and engine routing, the default; router routing is refused at
start: the router never lists lent engines):

- routes to the engines of nodes lent to that run **with `forward: true`** (set by `lend` after the drain and the
  checks; routing to them earlier would keep lend's drain from ever finishing);
- never to nodes lent to another run;
- unlent engines only with `FWD_INCLUDE_UNLENT=1` (default 0 when the opt-in is set: with no weight watcher they
  serve the base forever, i.e. stale samples). Without the opt-in nothing changes: unlent engines only.
- With no such engine ready, a call fails (502) and `/health` reports the upstream down (the dispatcher holds new
  trials); it never falls back to the router.

**What the engines report, and what the spool records.** The trainer engine's disk-delta sync
(`protocols/delta.py:_reload_engines`) calls `/update_weights_from_disk` with `weight_version=str(k)`, `k` the miles
updater's counter: the first sync only captures the baseline and leaves the engine's `"0"` (`_update_weight_version_if_unset`
keeps a set version), later syncs set 1, 2, 3, .... SGLang puts it in every response's `metadata.weight_version`; the
forwarder records it per call (`weight_version_source: "engine"`, `upstream: <engine url>`), exactly as for MSL's own
pool. SGLang serves a request under one version (the update takes the model writer lock), so the per-call version is
exact. The fallback (`weight_version_source: "floor"`, response without a version) is the run's `weight_version` file,
which stays at 0 with no watcher: conservative. Caveat: `k` restarts at 0 when a trainer engine restarts without restoring the
updater's counter, so versions would go backwards across a trainer engine restart; C3 must carry the counter over (or offset
it) before the stale filter can rely on it.

## Launcher (`TRAINER_BACKEND=platoon`, the default)

Since `defaults/new-stack` this is the default Trainer (docs/port/README.md "Defaults and opt-outs"); with it the
launcher also defaults to the external agent and the experience service (`EXPERIENCE=1`, run config required). LoRA
pools are lent too (disk-lora adapter push; `lora-lending.md`).

`scripts/port/launch_lab.sh start` (and `run_labsel.sh` / `run_labsel_smoke.sh`, which pass it through):

- refuses a pool spec without `single_key`, and a trainer run dir that belongs to the other trainer
  (`<trainer run>/BACKEND`: one run never has two trainers);
- starts the pool on its spec policy (no `--from-latest`: the trainer engine replays its own deltas);
- `lend`s `LEND_NODES` (default: every node) to `BACKEND_RUN_ID` (default `msl-backend-<NAME>`), `rollout.json` in the
  trainer run dir;
- the trainer is the Trainer job: `BACKEND_SCRIPT=<pbs script>` is qsub'd with `ROLLOUT_JSON`, `BACKEND_RUN_ID`,
  `TRAINER_DIR`, `SPOOL_DIR`, `POOL_SPEC`. **Stub until C2/C3**: without it no trainer job is submitted (and no
  auto-stop), the lent engines serve the base;
- the client gets `FWD_INCLUDE_LENT_TO` and no `LATEST_FILE` (no weight watcher);
- `stop` waits for the Trainer job to end (up to 10 min) and unlends; `status` shows `rollout.json` and the lent engines'
  versions. `TRAINER_KIND=miles` (the opt-out; also the old MILES LoRA path) is unchanged.

## Real 1-node test (2026-12-18, passed)

`scripts/port/lend_test.py` in an rt_HC job (3238209) against `configs/pool/msl-pool-9b-lendtest.json` (1 rt_HF node,
8 TP1 Qwen3.5-9B engines on `miles.sif`, single key), the forwarder in local mode with `FWD_INCLUDE_LENT_TO`. No
Trainer job: the version push is simulated with `/update_weight_version`. Log: `/groups/gai51740/aci18914wh/msl/c1b/real.log`.

| step | result |
|---|---|
| keys | `/server_info` without a key -> 401 (what harnessforge's check gets); with the one key -> 200; `/update_weight_version` (admin route) with the same key -> 200 |
| before lend | opt-in forwarder: `/health` upstream down, a call -> 502 "no ready engine lent to c1b-dummy-run" (no router fallback) |
| lend node 0 | 12.4 s (router removal + drain + keyed checks); router workers 8 -> 0; router call -> 503; `rollout.json` lent, 8 engines, policy 0, `forward: true` |
| forwarder | `/health` up within its 10 s refresh; 40 calls all served by lent engines, each recorded with the serving engine's version (`weight_version_source: engine`) |
| pushed version | after `weight_version=1` on one engine, its 4 later calls recorded v1, its earlier ones v0, every other engine v0 |
| admin route via forwarder | `/update_weights_from_disk` -> 403 |
| unlend | 45.5 s (base reloaded into all 8 engines, all report 0); router back to 8 workers; router call -> 200; `rollout.json` returned; `lend_history` lend, unlend |
| teardown | forwarder and pool stopped; no job left in qstat |

Earlier attempts: one driver bug (connect error before the forwarder listened), one wrong assertion (an engine's calls
from before the version change were v0, correctly); the lend path itself behaved the same in all three.
