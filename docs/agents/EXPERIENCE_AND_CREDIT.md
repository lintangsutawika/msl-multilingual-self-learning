# Experience service and credit estimators (design)

**Default since `defaults/new-stack`:** `launch_lab.sh` / `run_labsel*.sh` run the experience path with no switch set
(`TRAINER_BACKEND=platoon`, `DISPATCH_AGENT_KIND=external`, `EXPERIENCE=1`, `CAPTURE=0`), and a run config is
required (`run_labsel.sh`: `configs/runs/labsel1.yaml`, `credit: lab`; smokes: `configs/runs/labsel-smoke.yaml`).
Opt-out: `TRAINER_BACKEND=miles` (or `EXPERIENCE=0` for the spool path on platoon, C4 arm A). LoRA pools take the
default path too (docs/port/lora-lending.md). Deprecated, removed later: `SpoolWorkflow`, the forwarder spool, the `SPOOL_LAB_*` environment
(docs/port/README.md "Defaults and opt-outs").

Status: design (companion to `EXTERNAL_LAB_AGENT.md` §17). E0, E2 and E3-prep are implemented on branch
`port/experience` (§9 records what was built and measured). E1, the PeerSource `LabCredit` estimator, was built on
`port/labcredit-est` and is merged into `port/experience`.
Architecture: the user's page (https://claude.ai/artifact/DKCh7g6t323rtp9jZb5cdh), figures 1-5.

Naming: the **Trainer** is one component of two parts: the **trainer algorithm** = platoon (ExperienceWorkflow, credit
estimators, TrainStep / stale filter, run config) and the **trainer engine** = miles-tinker (Tinker API, Megatron,
exporter). Older code and logs call them frontend and backend. The spool becomes the **experience service**.

Versions checked in source: platoon 0.6.0 (`~/hf-dev/train/platoon-msl-venv`, with our loss-weights patch), Harbor
0.22.0 (`~/msl-ext-venv`, same version as the MSL venv). Every platoon / Harbor claim below cites the file it was read in.

## 0. Terminology (task groups, branch `feature/task-groups`)

These terms are used everywhere (code, configs, docs, logs), with the lab's own (visit, experiment, selector, lab
record):

| Term | Meaning | Config |
|---|---|---|
| **episode** | one agent trajectory: an experiment, or a selector run | — |
| **group** | the episodes of ONE task produced together: the n-th experiment of each of the task's G slots (§3.11) | — |
| **group size** G | episodes per group: an active task runs ⌈G / K⌉ concurrent lab visits of K = `LAB_PARALLEL` parallel experiments (the deep preset, the training default: K = 2, so G = 4 is 2 visits) | `dispatch.group_size` (4) |
| **batch** B | groups per training step (platoon's `train.batch_size` counts groups): B = 32 × G = 4 ≈ 128 episodes per step | `trainer.batch_groups` (32) |

A group is claimed once, whole (§3.11). An ungrouped experience (G = 1, and every selector run) is claimed on its own,
exactly as before. `trainer.batch_experiences: N` is deprecated and reads as `dispatch.group_size: 1`,
`trainer.batch_groups: N` (today's behaviour) with a warning; it is refused beside either new key.

Three decided pieces:
1. A separate, durable, always-on **experience service** (option (a)); platoon is one of its clients.
2. **LabCredit** as a platoon credit estimator.
3. **OPCD** (`ContextDistill`) as a platoon credit estimator.

## 1. What platoon gives us (verified)

| Fact | Where (platoon 0.6.0) |
|---|---|
| `environments[].credit` + `credit_options`. A name resolves as a built-in (`group`, `keyed`, `reverse_kl`), then `@credit_estimator` registrations, then `module:Class`. Options are parsed against `options_schema`, then `check(options, ctx)` runs. Errors are `ConfigError` (exit 78). `lock.json` records the choice with its parsed options. | `train/credit/registry.py` (`choose_credit`, `credit_lock_records`) |
| The workflow must declare `applies_credit = True`. Otherwise loading refuses an entry's `credit`. `GroupRolloutWorkflow` declares it. A subclass loses it only by overriding `compute_baselines` or `assign_advantages`. | `registry.workflow_problems`, `workflow/protocol.py`, `workflow/group.py` |
| `assign(group)` runs once per training group, in the trainer process, after every member has settled and **before** the error-token filter and `group_verdict`. Groups are credited concurrently; each yields at its awaits. | `workflow/group.py` `_run_group`, `credit/api.py` |
| `assign_timeout_seconds` defaults to 600; `None` means no limit. An `assign` that raises or times out **stops the run** (`CreditEstimatorError`). Only `ScoringFailed` fails the group alone (`credit/failures`). | `credit/runtime.py` `assign_credit` |
| `settle(group)` is synchronous. It is called when the run files the group with the groups a full checkpoint keeps. `state()`/`load_state()` are saved at the same point, so a checkpoint never holds state for a group it does not hold. | `credit/runtime.py` `settle_credit`, `credit_states` |
| `PolicyView.score(datums)` is the policy's `sampling_client.compute_logprobs_async(model_input + last target)`. It returns one logprob per target token and is bounded by the policy's `sample_timeout_seconds`. A frozen policy is a `policies:` entry with `trainable: false` and may have its own `tinker_base_url`. | `train/policy/policy.py` `score`, `policy/spec.py` |
| `reverse_kl` sets the advantage to `-kl_coef (logp_student_sampled - logp_teacher) + reward_coef (r - baseline)` on action tokens. Its `assign_timeout_seconds` is None. It refuses a teacher with a different tokenizer. | `credit/reverse_kl.py` |
| Conversion runs in the rollout body (worker or in-process), not in the credit stage: `get_train_data_for_trajectory_collection(collection, interactions{completion_id: TinkerLLMInteraction(obs, action, version)}, ...)` → `TrajectoryCollectionResult(datums, task_reward, task_reward_valid, own_versions, datum_calls, ...)`. `trajectory_to_data` merges calls whose prompts extend each other: one MSL segment = one datum (verified in C1). | `train/workers/run.py` `convert`, `utils/tinker_data_processing.py` |
| `train.batch_size` counts **groups**, not datums. | `train/config_defs.py` |
| The stale filter is `policy version - datum version > max_staleness`, per datum under `stale_filter: datum` (with `own_versions`). | `train/step/staleness.py`, `tinker_data_processing.py` |
| The outcome taxonomy: `scored`, `invalid`, `error`, `timeout`, `cancelled`. Only `scored` trains. `Outcome.infra(failure_kind)` is "untrainable, says nothing about the policy". | `envs/service.py` |

Harbor 0.22.0 (verified): `Trial._finalize` writes `result.json`, **then** emits `TrialEvent.END` with the full
`TrialResult` (including `verifier_result`). A trial that is cancelled emits `TrialEvent.CANCEL` (`harbor/trial/trial.py`). Hooks are registered
by a **job plugin**: `harbor run --plugin module:Class --pk key=value` builds a `BaseJobPlugin`, whose `on_job_start(job)`
can call `job.on_trial_ended(cb)` (`harbor/cli/jobs.py`, `cli/job_plugins.py`, `models/job/plugin.py`; the Harbor
Hub uploader is built this way). **No wrapper and no Harbor patch are needed** for the rewards path.

## 2. The boundary (decided)

| Who | Owns | Never does |
|---|---|---|
| Verifier (task tests, grade.json) | rewards per split, validity, the signed validation scores | credit |
| Agent + Harbor plugin | steps (exact tokens), the record dict, the outcome status (scored / invalid / error / ...) | reward shaping |
| Experience service | stores and serves facts: steps, outcomes with their raw facts, claims, leases; readiness only **counts** (≥ min_peers finished peers within ±window versions, or peer_timeout) | any advantage math: it imports no `lab_credit.credit` / `estimator` / `engine` (tested) |
| Trainer algorithm estimators (LabCredit, ContextDistill, group) | all advantage math: R(e) under the rule (split, noval_r, auto-submit factor, copy guard, frontier bonus), peer baseline, frontier, selector advantage, distillation | blocking on peers |

`PeerSource` (`src/lab_credit/peers.py`) serves facts only: per experiment the record dict, grade.json (verifier rewards per
split) and the archive's private entries, t, finished, status, kind; peers in experiment-id order; selections. The
estimator shapes R with `RewardShaper` (today's `accum_raw` → `experiment_reward`) and takes the frontier from the
experiment's own snapshot records.

## 2b. Component map

| Piece | Today (C3 / Stage 1) | New | Status |
|---|---|---|---|
| Token source | forwarder spool → `SpoolScan`; or trial dirs → `TrialScan` | LabAgent streams steps to the **experience service**, and still writes ATIF into the trial dir | the trial dir stays Harbor's artifact; the service is what the trainer reads |
| Rewards | `lab_credit` reads `grade.json` / `trajectory.json` from trial dirs at each poll | Harbor job plugin `src.experience.harbor_plugin:ExperiencePlugin` posts the outcome at `TrialEvent.END` | — |
| Readiness, consumed set | `SpoolQueue` + `trainer_consumed.json` + `accum_fixed.json` in the trainer | the service's **ready policy** + take/consume log | the peer wait moves here |
| Credit | `lab_credit.LabCredit.eligible()` at claim time; A frozen on the first claim | `src.credit.lab:LabCredit` platoon estimator (`credit: lab`) over the service's read API | pure functions in `lab_credit/credit.py` reused unchanged |
| Workflow | `SpoolWorkflow` / `TrialWorkflow` (custom, returns finished datums, bypasses credit) | `src.experience.workflow:ExperienceWorkflow` (a `GroupRolloutWorkflow` subclass: returns converted trajectories; platoon's converter and credit stage run) | — |
| Loss normalization | `norm_group` side channel + `PLATOON_EXPERIMENT_NORM` patch | unchanged; the workflow stamps `norm_group` = experience | — |
| OPCD | MHO `harnessforge.train.credit_opcd:ContextDistill` | `src.credit.opcd:ContextDistill` (`credit: opcd`); lessons come from the service | — |
| Old path | — | `SpoolWorkflow` + `lab_credit` are kept, and stay the **default**, for C4 arm A and labsel1 replays; retired after E3 | retire = delete after one release |

## 3. Experience service

### 3.1 Shape
- One process per deployment, a FastAPI app run with the platoon venv's Python. `zstandard` is not in any venv, so it
  lives in `~/msl-experience-deps/py3.X` on `PYTHONPATH`. The service runs on a CPU node as its own qsub job
  (`scripts/experience/service.pbs`), is started before any trainer or rollout job and outlives them. A restart
  rebuilds its state from disk, so a walltime end costs minutes, not data.
- **Single writer.** Only the service writes its store, so durability needs no cross-host locking on Lustre. The SQLite
  file is opened with exclusive locking, so a second service on the same store fails at start (tested).
- Clients:
  - the LabAgent and single-agent harnesses (ingest);
  - the Harbor plugin (outcomes);
  - `ExperienceWorkflow` (take/consume, version);
  - estimators (read);
  - the OPCD lesson builder and analysis (read, write lessons).

### 3.2 Data model

| Entity | Key | Content |
|---|---|---|
| run | `run_id` | config: `version_shift`, `max_staleness`, `ready_policy` + options, `peer_runs` (other runs whose experiences count as peers), `kinds`; token hash |
| experience | `(run_id, exp_id)`; `exp_id` = forwarder session (`<trial>` in training, `<trial>.<tag>` in lab mode) | `task`, `kind` (`experiment`/`selector`/`episode`), `t` (record size at start), `record_ids`, `agent` |
| step | `(exp_id, seq)` | one model call, exactly as in the ATIF agent step: `call_id`, `ts`, `prompt_token_ids`, `completion_token_ids`, `logprobs`, `aligned`, `weight_version` (+ source, floor, lora), `finish_reason`, `usage_id` |
| outcome | `exp_id` | `status` (§3.4), `reason`, `failure_kind`, `finished_at`, `facts` (the lab dict from the root trajectory's `extra.lab`, the verifier's `grade.json`), `selection` for selector trials |
| lease / consumed | `(consumer, exp_id)` | `taken_at`, `policy_version` at take, `status` (`taken`/`trained`/`dropped_stale`/`failed`), `step` |
| lessons | `lessons_id` (content hash) | text, scope (task or `*`), source experiences, author, `created_at` |
| credit log | `(consumer, exp_id)` | estimator, advantage(s), case, peers, `lessons_id`: an audit record, written by estimators |

The service stores **raw facts**, never derived rewards. R, peers and A are the estimator's business. Two estimators
(or two parity runs) can then read the same store.

### 3.3 API (v1, JSON; tokens as int arrays)

| Call | Who | Semantics |
|---|---|---|
| `POST /v1/runs` (admin token) | launcher | creates a run and returns its token (written 0600 to `<store>/runs/<run>/token`, never logged) |
| `GET /v1/runs/{run}` | all | run config + `policy_version` (the handshake, §3.6) |
| `PUT /v1/runs/{run}/policy_version` | ExperienceWorkflow | `{version}`, from platoon's `publish_model_binding` |
| `POST /v1/runs/{run}/experiences` | agent | opens an experience `{exp_id, task, kind, t, record_ids, agent}`; idempotent |
| `POST /v1/runs/{run}/experiences/{exp}/steps` | agent | appends steps `[{seq, ...}]`; idempotent by `seq` and `call_id` (retries are safe); refuses a gap in `seq` |
| `POST /v1/runs/{run}/experiences/{exp}/end` | agent | `{n_steps, ended_by}`; a count mismatch marks it `capture_gap` (untrainable, as today) |
| `POST /v1/runs/{run}/experiences/{exp}/outcome` | Harbor plugin | `{status, reason, failure_kind, facts, selection}`; the first write wins, and a later different one is refused with 409 |
| `POST /v1/runs/{run}/take` | ExperienceWorkflow | `{consumer, policy_version, n, kinds, prefer_kinds, wait_s, lease_s}` → up to n **manifests** (claim_many), oldest first by first-call `ts` (`prefer_kinds` ranks a kind first). Long-polls up to `wait_s`. Each claim is a **lease** |
| `POST /v1/runs/{run}/renew`, `/release`, `/consumed` | ExperienceWorkflow | heartbeat for all of a consumer's leases; return unconsumed claims to ready (a restarted trainer algorithm); mark claims consumed (a durable checkpoint covers them) |
| `GET /v1/runs/{run}/credited/{exp}`, `/metrics` | estimators, launchers | the credit log; pipeline metrics (§3.9) |
| `GET /v1/runs/{run}/experiences?task=&kind=&status=&finished_before=` | estimators, analysis | metadata + outcome facts, no tokens |
| `GET /v1/runs/{run}/experiences/{exp}` (`?tokens=1`) | analysis, OPCD builder | one experience, tokens optional |
| `GET /v1/runs/{run}/peers/{exp}?as_of=take` | LabCredit | the experience's facts and those of every experience of the same task in this run and in `peer_runs`, finished at `as_of` (default: the time this consumer took it) |
| `GET /v1/runs/{run}/records/{task}` | LabCredit (selector) | each record id → its trial's grade entry (the `private_from_trials` join, done once at outcome time) |
| `POST/GET /v1/lessons` | OPCD builder / ContextDistill | stores and reads lessons by id or by task |
| `POST /v1/runs/{run}/credit_log` | estimators | audit records (idempotent by `(consumer, exp_id)`) |

**Auth.**
- Every call carries `Authorization: Bearer <token>`. The run token covers that run.
- Reads across runs need the run's config to list them in `peer_runs`, or the admin token.
- External users get their own `run_id` and token. Nothing in their run is visible to another run unless that run's owner lists it.
- The service binds to the node's cluster address. It is HTTP inside the ABCI network; TLS is an open question (§8).

### 3.4 Outcome taxonomy (platoon's `Outcome.status`)

| Case today (`lab_credit.engine`) | status | Peer? | Trains? |
|---|---|---|---|
| graded, submitted, valid | `scored` | yes | yes |
| no submission, unverified signature, invalid on test, a copy | `scored`, with `reason`. R = `noval_r` is a **policy** outcome, computed by the estimator | yes | yes |
| `infra_failure.json` (sandbox lost) | `error`, `failure_kind=sandbox_lost` | no | no |
| no `trajectory.json` / no grades (crashed, stopped) | `error`, `failure_kind=agent_crash` or `verifier_missing` | no | no |
| grade without verifier rewards (old task tree) | `invalid`, `reason=no_verifier_reward` | no | no |
| task without a metric direction, excluded task | `invalid`, `reason=no_metric_direction` / `excluded` | no | no |
| Harbor `CANCEL`, agent timeout without a record | `cancelled` / `timeout` | no | no |
| capture gap (step count mismatch) | experience flag `capture_gap`; the outcome stays as graded | yes (it is a real attempt) | no |

The plugin decides the status with **one shared function**, `lab_credit.status.experiment_status(trial_dir, ...)`. It
is factored out of `LabCredit.experiments()`'s skip rules, so the service's peer set equals today's `experiments()` set.

### 3.5 Ready policy (per run, pluggable)
- `immediate`: ready once the outcome is in and trainable (single-agent episodes, OPCD).
- `lab_peers` (the **peer wait moves here**): an experiment is ready when:
  - its outcome is `scored`;
  - it is not `capture_gap`;
  - `lab_credit.credit.peer_term` (the estimator's own rule, called with the same clock) returns a decided case. That
    means it has at least `min_peers` peers (other finished, peer-eligible experiments of the task with
    `|t' - t| ≤ window`, from this run and `peer_runs`), **or** `peer_timeout` has passed since it finished.

  So "ready" means "`assign` will find a decided case" (tested on c3plat1), and `assign` never waits.
- Selectors are ready once their selection is stored and every candidate's record has a grade (today's
  `selector_eligible` skips become `invalid` outcomes).
- Stale pre-filter: experiments whose **newest** call is already stale for `policy_version` would leave no row, so they
  are not handed out (they stay readable, and count as peers).

### 3.6 Version handshake
- The run config fixes `version_shift` (the engine label to "steps trained" map, today's `SPOOL_VERSION_SHIFT`: −1 under
  the Trainer) and `max_staleness`.
- `ExperienceWorkflow` reads them at start and **refuses to start** when they differ from its own
  `train.max_staleness` and `version_shift`. With `stale_filter: datum`, each datum carries
  `eff_version(min weight_version)` as its own version, the rule `segment_version` uses today.
- `publish_model_binding(client, version)` → `PUT policy_version`. `take` sends its version too, so readiness and
  platoon's stale filter judge the same number.

### 3.7 Storage and durability (decided: SQLite + compressed delta payloads)

Behind one interface (`src/experience/store.py` `Storage`); `SqliteStore` implements it, and Postgres can replace it later.

```
<store>/                                  /groups/gai51740/aci18914wh/msl/experience/<deployment>/
  experience.sqlite                       metadata and state: runs, experiences (task, t, kind, status, outcome +
                                          facts, reward, ready_at, max weight_version, payload end), step index rows
                                          (call id, ts, version, aligned, token counts, frame offset/length), claims
                                          (lease_until, status, n_claims), lessons, credit log, queue samples
  payload/<run>/<exp>.steps               token payloads: append-only frames, one per model call, zstd (zlib fallback)
  runs/<run>/token, config.json           the run's bearer token (0600; the database keeps its sha256)
  admin_token                             0600
  lessons/<id>.md
```

- **State machine:** ingested → rewarded → ready (`ready_at`, the first take that found it ready) → claimed →
  consumed. The last two are per consumer. Each transition is one transaction (`BEGIN IMMEDIATE`), so there is exactly
  one live claim per experience and consumer.
- **SQLite settings:** WAL with `locking_mode=EXCLUSIVE`, so WAL needs no shared memory, which Lustre does not provide
  reliably. `synchronous=FULL`.
- **Payload:** each call's prompt is stored as a delta. `p_base` is the length of the common prefix with the previous
  call's prompt + completion, and `p_suffix` is the rest. Every 32nd call is a keyframe holding the whole prompt.
  Reconstruction is exact, which is tested with prompts that extend, break and are absent. On c3plat1, the 266 MB spool
  → **9.1 MB** of payload.
- **Write order:** frames are appended and fsync'd, then the index rows are committed, then the write is acknowledged.
  Bytes past the indexed end, from a crash between those steps, are truncated when the file is next opened for writing.
  The client's retry is idempotent by seq / call id. A SIGKILL test loses nothing acknowledged.
- **Memory:** only caches (peer pools per task, the last full sequence of experiences being written), rebuilt from the
  database on demand.
- **Why this choice:**
  - The ready / claim state machine needs transactions and indexed queries (per task, per consumer); an append-only
    event log replays slowly and reimplements a database.
  - One writer keeps SQLite safe on `/groups`.
  - Tokens are >95% of the bytes and mostly repeated prompt prefixes, which deltas + zstd remove. A whole-experience
    read is sequential.
  - Kept as files, not BLOBs, so the trainer algorithm can read them directly from the shared filesystem (§3.8).

### 3.8 Platoon side: `ExperienceWorkflow` (implemented)
- It subclasses `GroupRolloutWorkflow` and overrides `arun_episode` and `arun_episode_single`, which `members.py` names
  "the override point of a workflow that runs its rollouts its own way". `applies_credit`, `takes_stale_filter` and
  the verdicts stay as they are. `group_size: 1`: **one draw = one group = one claimed experience**.
  - The service never pushes batches; platoon assembles the batch of `batch_size` groups.
  - To avoid one round trip per draw, a claim takes `prefetch` items (claim_many). The others wait in a local queue
    under their leases.
- **Manifests:** a claim returns the ids, task, kind, `t`, versions, an outcome summary (status, reward, finished_at)
  and the payload file with `[seq, offset, length]` frames. Token data takes one of two paths:
  - On `/groups`, the trainer algorithm reads the frames itself (`payload.read_frames`).
  - Otherwise (`shared_payload: false`) it streams them through `GET .../experiences/{exp}?tokens=1`.
- **Conversion** (`build_result`):
  - The steps are sorted by ts. Segments that today's `seg_ok` drops (unaligned, over `max_tokens`, or stale at the
    claim's policy version) become excluded steps (`exclude_from_training`).
  - The rest go through `get_train_data_for_trajectory_collection`, with each call a `TinkerLLMInteraction` whose
    version is `eff_version(weight_version)`.
  - The rows must equal the kept segments call for call; otherwise the experience fails loudly.
  - `norm_group` is stamped for the per-experiment normalization. Then platoon's credit stage, error filter and verdict
    run.
- **Consumption tied to checkpoints (leases):**
  1. Platoon gives the workflow its entry estimators after construction. The workflow wraps each one
     (`TrackedCredit`): `settle(group)` adds the experience to a settled set, which the estimator's checkpointed state
     carries (`credit` in each `checkpoints.jsonl` row).
  2. A watcher tails `checkpoints.jsonl` and marks each durable row's experiences consumed.
  3. A group that ends untrained (no settle) is added when it returns.
  4. A heartbeat renews the consumer's leases. A lease that expires returns to ready.
  5. A restarted trainer algorithm marks the resumed checkpoint's settled set consumed (`load_state`) and releases its other old
     claims before its first draw.

  So each experience trains once. Those after the last durable checkpoint train again only because the resume rolled
  their update back. This is tested: settle → checkpoint → crash → resume, and every experience is trained exactly once.

  Platoon writes full checkpoints at launch and at the end. Between them only `checkpoint.every`, and a 9B save is about
  120 GB, so the checkpoint cadence is the consumption cadence (open decision 8).
- **Version handshake:**
  - At construction, the workflow reads the run config and refuses (`HandshakeError`) a different `version_shift`,
    `max_staleness` or `critic_only_steps`.
  - `publish_model_binding` → `PUT policy_version`, and every take carries the version. The service's stale
    pre-filter, the workflow's segment drop and platoon's `stale_filter: datum` (own versions) then all judge
    `policy_version − eff_version(min weight_version) > max_staleness` on the same numbers.
- **Trainer algorithm → trainer engine:** unchanged (Tinker `forward_backward` / `optim_step`, same node).

### 3.10 Run config (stage 1, implemented): settings out of the environment

The new path reads one file, `configs/runs/<name>.yaml` (`src/experience/runconfig.py`). It has four sections:
- `dispatch`: group_size (G; §3.11);
- `credit`: the estimator and its options;
- `trainer`: steps, batch_groups (B; `batch_experiences` is deprecated, §0), lr, kl_coef, max_staleness, max_tokens,
  loss_norm, version_shift, critic_only_steps, checkpoint_every, W&B;
- `experience`: store, run, consumer, prefetch, kinds, prefer_kinds, lease_s, ready (min_peers, window, peer_timeout;
  group_min_finished, straggler_grace_s, group_max_s).

The launcher (`launch_lab.sh`, `EXPERIENCE=1` by default, `RUN_CONFIG=...` required) fills in the service url, the run and the token
**file path**, then writes the resolved copy to `<trainer run>/run-config.yaml` and `<rollout run>/run-config.yaml`.

- `src/experience/frontend.py --config` builds the trainer settings and `credit_options` from the file alone.
- `LabCreditEstimator` and `ExperienceWorkflow` read no `SPOOL_*` variable. `ServicePeerSource` no longer reads
  `SPOOL_NOW`; replays pin its clock with `set_clock`.
- A `SPOOL_LAB_*` variable beside a config is refused (exit 78). The launcher strips them from the Trainer job.
- `options_from_env` and `runconfig.from_env` remain only as converters for old runs and the parity scripts.
- `configs/runs/c4-B.yaml` equals `run_labsel.sh`'s environment: identical `credit_options` (tested). Rerunning the 4
  smoke parity replays with options built from it is exact on all 4.

Environment variables that remain on the new path:

| Variable | Where | Why |
|---|---|---|
| `RUN_CONFIG`, `NAME` (`EXPERIENCE=1`, `TRAINER_BACKEND=platoon`, `DISPATCH_AGENT_KIND=external`, `CAPTURE=0` are the defaults) | launcher | which run and path |
| `POOL_SPEC`, `HPCSB_FLEET_SPEC`, `QUEUE`, `PROJECT`, `WALLTIME`, `AUTO_STOP`, `POOL_WAIT`, `EXPERIENCE_STORE` / `_PY` / `_WALLTIME` / `_WAIT` | launcher | services and jobs (stage 2) |
| `LAB_*` (agent and lab knobs), `DISPATCH_*` (dispatcher) | client job | rollout side, stage 2 |
| `DISPATCH_EXPERIENCE_URL` / `_RUN` / `_TOKEN_FILE` / `_LAB_ENV` | client job → harbor | set by the launcher from the resolved config |
| `SPOOL_*` inside `<rollout run>/experience-lab-env.json` | Harbor plugin | outcome decisions (paths, reward split / validation for peer-eligibility); a file the launcher derives from the config; stage 2 |
| `KL_COEF`, `NUM_ROLLOUT`, `GLOBAL_BATCH_SIZE`, `ROLLOUT_BATCH_SIZE` | Trainer job | set by the launcher from the config: the Trainer's KL penalty and log lines |
| `ROLLOUT_JSON`, `TRAINER_DIR`, `BACKEND_RUN_ID`, `MSL_REPO`, `FRONTEND_CMD` | Trainer job | job wiring |
| `PLATOON_EXPERIMENT_NORM` | trainer algorithm → platoon | the loss patch's switch, set by the trainer algorithm from `trainer.loss_norm` |
| `TINKER_BASE_URL`, `TINKER_API_KEY`, `HF_HUB_OFFLINE`, `PYTHONPATH` (zstandard deps) | trainer algorithm → platoon | process wiring |
| `MSL_LLM_API_KEY` | agent | a secret: never in a file or on a command line |

Stage 2 (after C4) moves `LAB_*` / `DISPATCH_*` into the same file and deletes the legacy `SPOOL_*` modes.

### 3.11 Task groups (branch `feature/task-groups`)

**Shape: continuous visits with position-based waves** (user's decision, 2026-12-23).
- Training runs lab format v2 **deep** by default (`LAB_PRESET=deep`: 2 parallel experiments per visit, 150 min / 500
  steps per experiment; `run_labsel.sh`, the serve stages' client environment). An active task runs ⌈G / K⌉
  concurrent lab visits of K = `LAB_PARALLEL` experiments: G **slots**, all sharing the task's lab record (appends are
  locked, `src/agents/record_store.py`).
- A visit runs for its **lab budget**, as the lab does (`LAB_TOTAL_SECONDS` / `LAB_TOTAL_STEPS`, the selector's share
  reserved: `lab_runner.continuous_cfg`): each of its slots keeps starting experiments, one after another, while
  `lab_runner.plan_next` allows a new one (`LAB_MIN_START_SECONDS` / `LAB_MIN_START_STEPS` left), each with the
  preset's experiment budget cut to what the visit has left; each experiment reads the shared record as today. Slots
  are not synchronized. A slot's model calls count against its visit's step budget, as in the lab.
- **Group n of the task = the n-th experiment of each of its G slots (a wave).** Groups overlap in time; there is no
  barrier between waves. When a visit's slots have all ended its selector runs; when all of a task's visits have ended
  the next task takes its place (`src/rollout/task_groups.py` `GroupScheduler`; the active set and GPU-pool
  oversampling as the LabScheduler's).
- Every episode records its place: the dispatcher passes `--ak group=… wave=… slot=… visit=…` to the LabAgent, which
  puts them in its experience stream's open (the store's `episode` column) and in its trajectories (`extra.episode`, the
  root's `extra.lab.episode`); the dispatcher also registers each member with the service (authoritative).

**Readiness (facts only; `src/experience/groups.py`, the store's `tick_groups`).** With m = `ready.group_min_finished`:
1. A group **closes** at the first of: m of its G experiments finished trainable (scored outcome, steps captured without a
   gap); every member ended (none can finish any more); `ready.group_max_s` after it opened (the hard cap, 10800 s = the
   150-min experiment cap + margin). The close time is computed from the facts (the m-th finish), not from when the rule
   ran.
2. At close the group is **kept** if it holds ≥ min(2, m) trainable finished members (for the cap: "close with what
   finished, provided at least 2 did"), else it is **dropped** (never handed out; its finished members stay facts and can
   be other episodes' lifelong peers).
3. From the close, the members still running get `ready.straggler_grace_s` (1800 s). Any still running then (or whose
   outcome is stamped after that deadline) is a **straggler**: the service names it in `GET group_actions`; the
   dispatcher SIGTERMs its trial (`timeout` relays it: Harbor stops the sandbox), retracts any record it wrote into the
   task's lab record (`RecordStore.retract`; the agent of a cancelled trial appends none), acknowledges
   (`POST members/{exp}/cancelled`), and the slot moves on to its next wave. A straggler is never handed out, never a
   peer (`_peer_pool`, `ServicePeerSource.peers`), and logged per task.
4. A kept group is **ready at close + grace, or as soon as every member has ended**, and is claimed **once, whole**: all
   its trainable finished members (none after the deadline). So B = 32 groups ≈ 128 episodes.
5. A slot that reaches wave n after group n closed skips it, and a slot whose visit's budget has ended skips every later
   wave (both registered as `skipped` members, which count as ended), so a group never waits for an experiment that
   will not come.

*Known race (left for now):* a straggler's record is retracted after the cancel; an experiment that loaded the lab
record between the straggler's append (just before the cancel) and the retraction saw that record.

Ungrouped experiences (G = 1, selectors) keep the run's ready policy (`lab_peers`), so a run without groups is handed
out exactly as before (tested: same manifests, same order; and the C4 arm B replay, §9).

**Selectors** run one per visit as today and are each **claimed on their own** with their own rule (`A_sel`), not group
members (a selector cannot finish before the waves it judges; its readiness, claim and credit stay exactly today's).

**API** (run token): `POST /v1/runs/{run}/groups` `{grp, task, size, opened_at, meta}`; `POST …/groups/{grp}/members`
`{exp, wave, slot, visit, launched_at, state: running|skipped}`; `POST …/members/{exp}/ended` `{at, exit}`;
`POST …/members/{exp}/cancelled`; `GET …/group_actions` → `{cancel: [stragglers], open: [groups]}`;
`GET …/groups[/{grp}]` (members with wave / slot / visit / state, `fill_s`, `start_spread_s`, close reason, kept,
`ready_at`). `take` returns a group as `{exp: group id, group, task, kind: "group", members: [manifest], group_info}`.

**Trainer algorithm.** `ExperienceWorkflow` claims whole groups: platoon's `workflow_config.group_size` stays 1 (one draw
= one group; the service gives the members), each member is converted alone (rows equal the ungrouped path's) and its
result carries `experience_id` / `experience_group` for the estimator; settle marks every member consumed at the next
durable checkpoint.

**Credit (`LabCreditEstimator`, §4.5).** Each member's peer baseline is **leave-one-out**: the mean over the group's
OTHER finished members as of the take (stragglers never), plus, with `credit.options.lifelong_peers` (default on), the
task's other finished experiments within ±window (labsel's peers, `window` = max_staleness by default) that are not of
this group; the episode itself is never in its baseline. Case `group` / `group+lifelong`; with nothing to average,
today's fallback (`group-fallback`, `group-fallback-empty`). The frontier term is unchanged; selectors keep `A_sel`.

**Metrics.** Service `GET metrics` → `groups`: group fill time (open → close), group size at close (members kept),
start-time spread within a group, close reasons, dropped groups, stragglers cancelled (total and per task). Trainer
algorithm: `experience/group/{fill_s,size_at_close,start_spread_s,stragglers,members}` and
`credit/lab/group/{baseline_members,lifelong_peers,baseline,members}`; one `experience_pipeline.jsonl` line per group
with each member's wave / slot / visit / reward.

**Config keys** (defaults): `dispatch.group_size: 4`, `trainer.batch_groups: 32`,
`experience.ready.group_min_finished: 3`, `experience.ready.straggler_grace_s: 1800`,
`experience.ready.group_max_s: 10800`, `credit.options.lifelong_peers: true`; the lab's own `LAB_PRESET` (deep),
`LAB_PARALLEL`, `LAB_TOTAL_SECONDS`, `LAB_TOTAL_STEPS`. The launcher passes the dispatcher `DISPATCH_GROUP_SIZE`
(`runconfig.dispatch_env`) and the service run its `group_options` (`runconfig.service_run_config`; absent for G = 1).

### 3.9 Instrumentation (service, trainer algorithm, trainer engine)

| Metric | Where |
|---|---|
| experiments finished per hour; finished → ready; ready → claimed; ready-queue length over time (sampled every 60 s); claims, re-claims | service: `GET /v1/runs/{run}/metrics` (`src/experience/metrics.py`) |
| claim round trip; claims per round trip; staleness histogram of claimed segments; fraction dropped as stale; zero-advantage action-token share; per-group rows / tokens / verdict | trainer algorithm: `<platoon log>/experience_pipeline.jsonl` + `experience/*` stats |
| Trainer busy fraction per step = (`actor_train_time` + `kl_ref/time_s`) / wall between optimizer steps | `<trainer>/backend/tinker/perf.jsonl` |
| weight-push pause per step on the lent engines; agent call latency during pushes vs not | `Timer update_weights start/end` in `gateway.head.log`; call `ts` / `latency_s` in the trial ATIF |

`scripts/experience/pipeline_report.py` joins them; E2 reports them, and E3's arm B logs the same (arm A has the
Trainer and push rows).

## 4. LabCredit as a platoon estimator

`credit: src.lab_credit.estimator:LabCreditEstimator` (also registered as `lab`), from E1 (`port/labcredit-est`,
merged). It reads one **PeerSource** interface, `src/lab_credit/peers.py`, reconciled from both branches:
- `now()`;
- `experiment(id)`;
- `peers(task, version_window, exclude_experiment)` → `[Peer(exp_id, version = t, reward = R under the estimator's
  rule, status, finished)]`, **in experiment-id order**, so the float sum of the baseline is bit-equal to today's;
- `frontier(task, as_of_version, k)`;
- `selection(id)`;
- `credited(id)`;
- optional `credit_log(record)`.

Two sources implement it:
- `LabRunSource`: the run's files, E1's parity source.
- `ServicePeerSource` (factory `service_source`): the facts the Harbor plugin stored, with R from the same
  `accum_raw` → `experiment_reward` (score keys and metric directions from the run's lab env). On the E0 c3plat1
  store it gives the same (A, case) as `LabRunSource` for every experiment at 3 clocks (tested).

The trainer algorithm builds `credit_options` with `options_from_env(<run lab env>, max_staleness = train.max_staleness)` and
`source = service_source(url, run, token_file)`. `src.credit.engine_lab:EngineLabCredit` (today's engine over the
trial dirs, wrapped as an estimator) remains as `credit: {estimator: engine}` in the run config (formerly
`EXPERIENCE_CREDIT=engine`).

### 4.1 Options (`credit_options`) ↔ today's env

| Option | Today | Default |
|---|---|---|
| `service_url`, `run_id`, `token_file` | — | required |
| `alpha` | `SPOOL_LAB_ALPHA` | 0 |
| `frontier_ref`, `frontier_k` | `SPOOL_LAB_FRONTIER_REF/K` | best, 5 |
| `normalize` | `SPOOL_LAB_NORMALIZE` | `alpha > 0` |
| `window` | `SPOOL_LAB_WINDOW` (default `max_staleness`) | `max_staleness` |
| `min_peers`, `peer_timeout`, `fallback_n` | `SPOOL_LAB_MIN_PEERS/PEER_TIMEOUT/FALLBACK_N` | 2, 10800, 8 |
| `reward_split` | `SPOOL_LAB_REWARD_SPLIT` | test |
| `validate` | `LAB_VALIDATE` | true |
| `noval_r` | `SPOOL_LAB_NOVAL_R` | −0.1 |
| `auto_submit_factor` | `SPOOL_LAB_AUTO_SUBMIT_R_FACTOR` | 1.0 |
| `frontier_bonus` | `SPOOL_LAB_FRONTIER_BONUS` | 0 |
| `selector`, `sel_weight`, `sel_nonom` | `SPOOL_LAB_SELECTOR`, `SPOOL_SEL_WEIGHT`, `SPOOL_SEL_NONOM_A` | off, 1, −0.1 |
| `copy_guard` | implicit (`validate` on: sha or val+test equal; off: sha or test equal) | `auto` (today's); `sha` / `off` |
| `score_keys_dir`, `directions_file` | `SCORE_KEYS_DIR`, `METRIC_DIRECTIONS` | required with `validate` |
| `request_timeout_s` | — | 30 (`assign_timeout_seconds` = 4 × it) |
| `lifelong_peers` | — (task groups) | true: a group member's (leave-one-out) baseline also averages the task's same-window episodes |

`check(options, ctx)`:
- validates ranges (today's `LabConfig.check`);
- requires `group_size == 1`, `stale_filter: datum`, and `window` / `max_staleness` consistent with the run config;
- requires `reward_split: val` to have `validate`.

### 4.2 Semantics
- **Group = one experience.** Rows = its segments. Each row gets `set_advantage(A(e))`. A selector trial is its own
  group, with `A_sel` from `sel_advantage` over its candidates' record rewards (`GET records/{task}`).
- `assign`:
  1. `GET peers/{exp}?as_of=take` returns the facts of the experience and its peers (stale, unclaimed and `peer_runs` experiences included: they are rows of the service, not of the estimator).
  2. Compute R with `accum_raw` → `experiment_reward`, the same functions on the same facts.
  3. Compute the frontier term and `accum_advantages` with `now = as_of`.
  4. Combine them. If the experience is already in the frozen state, reuse that A (a resume).
  5. Write a credit log record.
- **State** (`settle`/`state`/`load_state`): `{exp_id: [A, case]}` of the filed groups only. Nothing else: peers are never
  cached across groups.
- Stats are kept under `credit/lab/*`: the case counts and the R / F / A means. The batch monitor (`batch/accum_*`, `batch/sel_*`)
  becomes per-group stats that the step aggregates.
- **Per-experiment normalization** is unchanged: `norm_group` = the experience, and the patch computes `1/(G·N_e)` over the
  trained batch.

### 4.3 Semantic differences from today

| Today | New | Effect |
|---|---|---|
| Group = one segment. Segments of one experiment can land in different steps. A is frozen on the first claim. | Group = one experiment. All its segments are in one step. | A is the same (frozen at the first claim = computed at take). Segments that today went to a later step and were stale there now train, or the reverse. |
| `batch_size` 128 = 128 segments | `batch_size` counts experiments (≈ 2.6 segments each) | Default **49 experiments per step** (about today's 128 segments), a setting (`GLOBAL_BATCH_SIZE`, `C4_B_BATCH`). **Open decision.** |
| The peer set is computed at the poll that claims | The peer set is as of take time | The same when take = today's first claim. It differs when a ready experiment is taken at another time than today's first claim (today a full batch made it wait while peers arrived). |
| `trainer_consumed.json`, `accum_fixed.json` on the run dir | the service's take log, the estimator's checkpointed state | A restart without a checkpoint loses the frozen As of taken but untrained groups. They are lost groups anyway (marked `taken`). |

### 4.4 Parity plan (E1)
- Replay accum1 on CPU: `scripts/port/parity_spool.py` at the same 96 polls as C1 (`~/wbq/lab/platoon/parity/`).
  1. Ingest accum1 into a scratch service: steps from the spool, outcomes from the trial dirs through the plugin's
     status function.
  2. At each poll, take the experiences whose first segment C1's new path claimed at that poll. Credit them with the
     estimator, `as_of` = the poll time.
  3. Compare A per experiment with `accum_fixed.json` from `new_accum1.json`.
- Expected: **equal for every experiment** (C1 itself is equal to the old trainer except on saturated tasks).
- Second pass, `as_of` = **first readiness** (the time the new ready policy first says ready): count the experiments
  whose A changes, broken down by case (peers ↔ fallback, peer count) and by how long the batch backlog held them.
  This is the size of the claim-time vs settle-time difference. It is reported, not gated.
- Gate: pass 1 has 0 differences; pass 2 is reported. labsel (alpha 0.5, topk 5, normalize, selector) is replayed the same way
  on `labsel-smoke1`, so the selector branch is covered.

### 4.5 Task groups
A task group (§3.11) is one CreditGroup whose members are the group's episodes (each member's result carries its
`experience_id` and `experience_group`). `assign` credits each member: experiment → `group_advantage` (R(e) − mean R
over the group's OTHER finished members as of the take, + lifelong peers when on, e never: leave-one-out; frontier and
combination as in §4.2); selector → `A_sel`. The frozen state stays per experience (`{exp: [A, case]}`); `settle` freezes every member. The
facts-only boundary holds: the service gives the group's membership and finish facts (`GET groups/{grp}`,
`PeerSource.group`), the estimator does all the math. An ungrouped experience takes the unchanged §4.2 path.

## 5. OPCD as a platoon estimator (`ContextDistill`)

- Credit `opcd` (`src/credit/opcd.py`), ported from MHO `harnessforge/train/credit_opcd.py`. It uses `insert_point`,
  `splice`, `unsplice` and `distill_advantages`. The advantage is `reverse_kl`'s, with the teacher seeing `c` spliced at the end of
  the first system message (before the first `<|im_end|>`).
- **Student:** single-agent external OpenHands (`src.agents.openhands_agent:OpenHandsAgent`), on `tbs-harder-1`:
  500 native Harbor tasks, `/groups/gai51740/aci18914wh/msl/data/science-rl/tasks/tbs-harder-1`. Experiences are
  `kind=episode` with the `immediate` ready policy. Group = one trial (`reward_coef 0`), or `group_size` trials of one
  task when `reward_coef > 0` (then the workflow takes per task).
- **Teacher:** frozen base. Two transports:

| | `teacher: policy:<id>` (PolicyView) | `teacher: sglang` (direct) |
|---|---|---|
| Path | `policies.<id>` `trainable: false`, `tinker_base_url` = a Tinker-compatible service; `compute_logprobs_async` | POST `/generate` `{input_ids, max_new_tokens 0, return_logprob, logprob_start_len}` to frozen base engines (a router) |
| Exact tokens | yes (ids in, one logprob per position) | yes (ids in) |
| Numerics vs the sampler | depends on what serves `compute_logprobs` (the Trainer's FFT service serves only the latest weights, so it cannot be the frozen teacher; a second Tinker service for a frozen model does not exist here) | the **same engine kind as the student's sampler** (SGLang), so at `c = ∅` the teacher reproduces the sampler's logprobs on base weights: a built-in zero test |
| Context | the service's limit | the engine's `context_length`, which must be ≥ the student's longest call + \|c\| |
| Verdict | later, if a frozen Tinker service exists | **recommended**: frozen base engines, not lent, outside the lend lifecycle (`on_restart: base`) |

- **Lessons `c`:**
  - read from the service (`GET /v1/lessons?task=`), versioned by content-hash id;
  - one per task, or a shared `*` playbook;
  - built offline by the lesson builder from service experiences, with the in-context gate (O1) deciding which ids are live;
  - each group's credit log records its `lessons_id`, so every trained row is traceable to the exact text.

  A task without lessons trains nothing: its rows are set to 0 and counted under `credit/opcd/no_context`, as MHO does.
- **Options:**
  - `teacher`, `teacher_url`, `kl_coef` 1, `reward_coef` 0, `adv_clip` (null), `separator`;
  - `concurrency` 16, `timeout_s` 600;
  - `lessons_scope` (`task`|`shared`), `min_lessons_version`;
  - guard thresholds.
- **Guards:**
  - The inkling report's collapse came from a **top-k** reverse-KL loss (mass moved off the scored set). The
    sampled-token estimator here is unbiased for the full-vocabulary reverse KL, so that loophole does not apply. Its
    variance does, so we keep the report's other guards:
    - a minimum number of action tokens per step (`min_batch_tokens`: the workflow holds the step until reached);
    - grad clipping (`train.optimizer.grad_clip_norm` → `AdamParams.grad_clip_norm`, which platoon passes);
    - `adv_clip`.
  - A guard on a quantity **not** trained:
    - the student's mean sampled-token logprob per version, which drops when generations degrade;
    - the share of calls hitting the length cap;
    - optionally, forward KL and top-k mass. These need the teacher's top-k from SGLang and the sampler's top-k from
      the forwarder (`top_logprobs`): an O2 option.

    A trip stops publishing (rollback is the Trainer's checkpoint).

## 6. Staged plan

| Stage | What | Gate |
|---|---|---|
| **E0** (CPU) | Service (store, API, auth, ready policies, handshake), Harbor plugin, the `experiment_status` refactor, `ExperienceWorkflow`, an ingest tool for existing runs (spool or trial dirs). Unit tests: concurrent ingest (N writers, idempotent retries), restart durability (kill -9 mid-write, then replay), taxonomy, readiness. | Replay of **accum1** (spool, vs `SpoolWorkflow`) and **c3plat1** (trial dirs, vs `TrialWorkflow`): every datum `ExperienceWorkflow` builds is **byte-equal** to the reference under the same advantages (`FixedCredit`). Results: §9 |
| **E1** (CPU) | `LabCredit` estimator; parity replay §4.4 | pass 1: 0 differences; pass 2: counted and explained; labsel replay covers the selector |
| **E2** (GPU, ≤ 4 rt_HF) | labsel smoke, 3 steps: external LabAgent → service → ExperienceWorkflow + `lab` → Trainer on a lent node | versions/staleness as C3; KL; per-experiment norm weights; selector groups **trained** within the 3 steps; exports; unlend |
| **E3** | C4 A/B, 20 steps: arm A = today's path (spool + `SpoolWorkflow`), arm B = service + `lab` | prepared, not launched without the user: segments/experiment, tokens/row, mismatch metrics, `own_reward`, evals at fixed steps within noise |
| **O1** | OPCD in-context gate: base ± lessons on tbs-harder-1 held-out, ≤ 2 GPUs | ≥ +3 points pass@1 with a non-overlapping CI, else stop or change lessons |
| **O2** | OPCD pilot (ContextDistill, frozen SGLang teacher, guards) | recovers ≥ 70% of the in-context gain without `c`; guards never trip |

## 7. Risks
1. **Service as a single point of failure.** Rollouts block on ingest if it is down. Mitigations: the agent buffers steps and
   retries, and the trial dir still has the ATIF (re-ingest tool); readiness is rebuilt on restart.
2. **Batch semantics shift** (groups of experiments, not segments). This changes G in the norm and the step size; E3 must fix
   `batch_size` first.
3. **Peers across runs** (`peer_runs`) change baselines silently if misconfigured. They are listed in the run config, logged in
   every credit record, and refused by `check` unless explicit.
4. **Throughput**: ~2-6 MB of token JSON per call. Ingest is append-only, and reads stream from offsets. Measure in E2 at 16+
   concurrent experiments.
5. **The status function diverging** between plugin and estimator. There is one function, and the parity replay goes through it.
6. **OPCD**:
   - the teacher's context must fit the student's longest call + |c|;
   - the splice is exact only if the system message is first (the OpenHands harness: yes);
   - the error-token filter runs after credit and may zero distill tokens (logged).

## 8. Open decisions (for the user)
1. `batch_size` under group = experiment: 49 (≈ 128 rows, closest to MSL; the default for now as a setting) or 128
   experiments?
2. Mark consumed at take (today's claim semantics, the E0 default) or add leases that expire and re-offer unconsumed groups after a crash?
3. Service deployment: its own long-walltime rt_HC job (recommended) or inside the rollout-client job?
4. Auth for external users: bearer tokens over plain HTTP inside ABCI enough, or TLS?
5. Cross-run peers (`peer_runs`): allowed for training runs, or eval/analysis only?
6. OPCD teacher: SGLang direct (recommended) or wait for a frozen Tinker-compatible service?
7. Retire `SpoolWorkflow` after E3, or keep it for replays of old runs?
8. Checkpoint cadence (= consumption cadence): a full 9B checkpoint is about 120 GB. Keep launch + final only (leases
   renewed in between, and a crash retrains since the last checkpoint, which is today's behaviour too), or every N
   steps?
9. Storage: SQLite on `/groups` (chosen, single writer) or Postgres for multi-service deployments later?

## 9. Implementation record (branch `port/experience`)

| Piece | Files | Tests / gates |
|---|---|---|
| Store, payload codec, service, clients | `src/experience/{store,payload,service,client,metrics,admin}.py`, `scripts/experience/service.pbs` | `tests/experience/test_store.py` (10): payload exactness (zstd, zlib), idempotent + concurrent ingest (24 writers), SIGKILL durability + truncation, single-writer lock, lab ready rule = `accum_advantages` on random runs, leases (claim / expire / release / consume), HTTP auth (per-run tokens, peer_runs scoping, 0600 files) |
| Outcomes, plugin, stream, ingest | `src/experience/{outcomes,harbor_plugin,stream,ingest}.py`; `lab_credit.engine.trial_facts` / `selector_facts` (refactor; tests/accum + labsel 124 passed); `src/agents/capture.py` (sink listeners), `lab_openhands_agent.py` (`--ak experience_*`) | `test_plugin_stream.py` (5, ext venv): stream round trip, service down never blocks, plain outcomes, backfill from the trial dir, **plugin statuses = `experiments()` / `selector_eligible()` on c3plat1** |
| ExperienceWorkflow, estimators | `src/experience/workflow.py`, `src/credit/{fixed,engine_lab}.py` | `test_workflow.py` (3): datums = `segment_datum` (unaligned + stale drops), handshake refusal, crash + resume exactly once |
| Trainer algorithm, launcher, dispatcher | `src/experience/frontend.py`, `launch_lab.sh EXPERIENCE=1`, `dispatch.py` `DISPATCH_EXPERIENCE_*` | `platoon config validate` ok (credit resolved) |
| E0 parity | `scripts/experience/e0_parity.py` | c3plat1: 4 polls, **227/227 datums byte-equal, PASS**; accum1 (C1's polls 10, 40, 80; 16,156 outcomes ingested, 152,903 steps of the 2,404 claimed experiments): **13,385/13,385 datums byte-equal, PASS** (1 h 43 min, 130 GB RSS); store 1.6 GB |
| E1 merge + facts-only refactor | `port/labcredit-est` → `port/experience`; one `PeerSource` (facts only), `RewardShaper` in the estimator, `ServicePeerSource`, counting readiness | E1's 4 labsel smokes rerun: **parity exact on all 4** (claim pass equal on every experience and token, as before the refactor); estimator over the service = over the run files on c3plat1; sandbox venv 168 passed, platoon venv 65 passed |
| E1 accum1 parity on the facts-only source | `scripts/port/parity_est.py` (assign timeout off for replays: E1's own accum1 jobs 3245102/3245103 died after ~3 min on platoon's 120 s `assign_timeout_seconds` while the source built its first view of 16k trials; not OOM, not walltime) | see the table below |
| Attempts / cancels | a rerun (harbor job resume) replaces an ungraded attempt's steps; cancelled trials post no outcome | orphans (SIGKILL before result.json) and error outcomes never ready, never peers (test) |
| E2 | `scripts/experience/e2_gates.py`, `pipeline_report.py` | runs 1-4 found bugs, all fixed: platoon builds an eval-phase workflow (made inert); pool queue wait; the forwarder needed per-request ids (now per request, flag removed); the gate parser missed "Step N" lines; a shared zstd decompressor across threads corrupted 2 decodes (now one per thread); the final checkpoint was written after the watcher's last pass (now a final sweep). **Run 5 (`e2-labsel-exp4`): PASS** (below) |
| E3 prep | `scripts/experience/c4_arm.sh`, `c4_compare.py`, `configs/{pool,sandboxhost}/*c4-{A,B}.json` | not launched |

### E3 / C4 plan (prepared, not launched)

`scripts/experience/c4_arm.sh A|B start` runs 20 Trainer steps of labsel (9B, `LAB_MIXED=0`, seed 1219). Both arms
use the same Trainer, trainer algorithm settings, tasks and credit settings; only the data path differs.

| | Arm A (today) | Arm B (experience path) |
|---|---|---|
| Agent / tokens | installed lab agent → forwarder spool | external LabAgent → experience service (stream + Harbor plugin) |
| Trainer algorithm | `SpoolWorkflow` + `src/lab_credit` at claim | `ExperienceWorkflow` + `LabCreditEstimator` over `ServicePeerSource` |
| Batch | 128 segments / step | 49 experiences / step (≈ 128 rows) |
| GPU | pool `msl-pool-c4-A` (1 rt_HF, 8 × TP1, lent to the Trainer) + Trainer job (1 rt_HF) | the same, `msl-pool-c4-B` |
| CPU | fleet `msl-fleet-c4-A` (4 rt_HC × 12 sandboxes) + client (1 rt_HC) | the same + the service (1 rt_HC) |

Estimate per arm:
- Rollouts: 48 experiments in flight at ≤ 30 min each, about 100–120 experiments/h ≈ 260–310 segments/h, i.e. about
  2.3 steps/h.
- Trainer: about 5 M tokens per 128-row step at about 7k tokens/s (C3's perf.jsonl), plus the KL-reference pass, i.e.
  about 15–20 min per step.

So the run is Trainer-bound at about 3 steps/h at best: **about 10–12 h of wall time per arm, including startup**
(walltimes set to 24 h).

Plan: both arms in parallel = **4 rt_HF + 11 rt_HC for about 12 h**; or one arm after the other = 2 rt_HF + 5–6 rt_HC
for about 24 h, with arm B first. Compare with `scripts/experience/c4_compare.py`. Evals of `hf/step_{5,10,20}` run
one at a time with the usual eval launcher.

### E1 accum1 parity (facts-only PeerSource, `port/experience` 46e3975)

Path A is E1's today's-path output, `e1_today_{accum1,labsel}.json`. Results are in `~/wbq/lab/experience/e1v2/accum1_*`.

| settings | pass | groups | A equal | A diff | rows equal / compared | tokens equal / compared |
|---|---|---|---|---|---|---|
| accum1 | claim | 4,868 | 4,868 | **0** | 12,160 / 12,160 | 55,527,553 / 55,527,553 |
| accum1 | ready | 15,647 | 1,540 | 3,328 | 4,272 / 12,160 | 19,244,992 / 55,527,553 |
| labsel | claim | 4,868 | 4,868 | **0** | 12,160 / 12,160 | 55,527,553 / 55,527,553 |
| labsel | ready | 15,647 | 1,080 | 3,788 | 3,139 / 12,160 | 14,800,608 / 55,527,553 |

- **Claim pass:** equal on every experience and token, as the old source was on the smokes.
- **Ready pass:** every difference is the expected one, "peers → peers: peers added". Today's backlog held an experience
  after it became ready (`held_by_backlog` 4,507 / 4,511 of the claimed experiences), and peers that finished in
  between joined its baseline. In 1,179 (accum1) and 723 (labsel) of those held experiences, A did not change.
- **Example:** `unimelb__1212125050x170` became ready at poll 1 with 3 peers (A −0.671). Today it was claimed at poll 4,
  982 s later, with 7 peers (A −0.591).
- Readiness at first ready is the new design's behaviour.

### E2 run 5 (`e2-labsel-exp4`, 2 rt_HF): PASS

| Gate | Result |
|---|---|
| steps / versions | 3 optimizer steps, policy version 1 → 2 → 3, the service's policy_version 3; all 45 claimed segments at staleness 0, no stale datums |
| KL | kl_sample_train_v1 0.0005 / 0.0004 / 0.0009 (exact tokens); kl_ref_token_mean 0 / 0.0004 / 0.0013 |
| norm | per-experiment normalization on (loss_norm experiment, one microbatch) |
| groups | 24 credited: 17 experiments + 7 selectors, none failed |
| selectors | all 7 were `sel-agree` (nominee = best-validation candidate), so A = 0 by design. Run 4 trained `sel-no-nomination` selectors at A = −0.1, and one `sel-differ` with tied test rewards (A = 0) |
| consumed | 24 / 24 consumed by the final sweep, none re-claimed |
| exports | hf/step_0..2; unlend verified |

Instrumentation:
- **Service:** finished → ready p50 25 s (p90 52 s); ready → claimed p50 74 s; the ready queue peaked at 24.
- **Trainer algorithm:** claim round trip p50 0.09 s (p90 4.1 s, long polls); 1.8 claims per round trip; 0% dropped as stale;
  11.5% zero-advantage action tokens.
- **Trainer:** busy fraction 0.83 per step.
- **Weight pushes:** pause p50 12.1 s (max 15.9 s). Agent call latency during a push was p50 1.7 s (p90 12.3 s),
  against p50 0.74 s (p90 4.6 s) outside pushes.

### E3 / C4 result (arm B `c4-B`, arm A `c4-A2`; 20 steps each; `~/wbq/lab/experience/c4/{c4.json,compare.txt,extra*.txt}`)

The first arm A (`c4-A`) trained nothing. The `/groups` project quota (project 5174001, then about 97.5% full) was hit
10 minutes in, the relay died, and the dispatcher stayed paused. It was relaunched unchanged as `c4-A2`.

**Arm A's staleness collapse is a defect of today's path running on platoon.** It is not the C4 launcher and not the
quota incident; `c4-A2` used fresh run directories.
- `SpoolWorkflow` checks a segment's staleness when it claims it, at the current policy version v.
- Platoon's draws run one step ahead (`max_concurrent_rollouts` = batch), so a group claimed at v is trained at v + 1.
- `SpoolQueue` claims the oldest ready segments first. Once a backlog of eligible segments builds up, the oldest ones
  sit exactly at the bound: age 6 at claim (`policy 8 − version 2`), age 7 when trained.
- At step 10 all 128 prefetched datums (version 2) were stale at policy 9: "Stale rollout detected ... oldest datum
  version 2". Steps 10–11 trained nothing, and steps 12–20 lost 27–110 of 128 rows each.
- The MILES adapter claims and trains in the same step, so it never had this off-by-one.
- Arm B judges staleness the same way, but it had no backlog: claims came p50 0.7 s after readiness. Its claimed
  segments' staleness histogram was {0: 1818, 1: 1270, 2: 422, 3: 135, 4: 19}, nothing was dropped, and it had 0
  stale datums on all 20 steps.
- Fix, only if the old path is kept: claim with `step + 1` (the lookahead), or newest-first within the eligible set.

**Which of the 5 verdict flags are real:**

| Flag | Verdict |
|---|---|
| `kl_sample_train_v1 missing` | **artifact**: arm A has no optimizer step at steps 10–11 |
| `num_datums` (+87.6) | **units**: segments (A, fixed 128) vs rows of 49 experiences (B: 182 ± 26). Arm B's experiments averaged 3.7 rows, not the 2.6 assumed from the older runs. Per row the batches match: 5,605 (A) vs 5,590 (B) action tokens per row |
| `total_action_tokens` (+568k) | **units**, the same cause: B's batch is about 1.42× A's in rows and tokens. A row-equivalent B batch would be about 35 experiences |
| `entropy` (−0.023) | **mostly arm A's degradation**: over A's full-batch steps 1–9 it is 0.267 ± 0.021 (A) vs 0.261 ± 0.014 (B), within noise. The difference comes from A's steps 12–20 (few rows, larger per-token weights) |
| `kl_ref_token_mean` (−0.0003) | **mostly arm A's degradation**: steps 1–9 give 0.00096 (A) vs 0.00087 (B). Afterwards A drifts faster per step on 18–101 rows; B reaches 0.0035 at step 20 |

**Like for like, on arm A's full-batch steps 1–9** (mean ± sd; B on the same steps):

| Metric | A | B |
|---|---|---|
| grad norm | 0.0236 ± 0.0092 | 0.0185 ± 0.0070 (B's bigger batch) |
| server loss | −0.0086 ± 0.0077 | −0.0121 ± 0.0085 |
| entropy | 0.267 ± 0.021 | 0.261 ± 0.014 |
| kl_sample_train_v1 | 0.00073 | 0.00053 |
| kl_ref_token_mean | 0.00096 | 0.00087 |
| action tokens per row | 5,605 | 5,590 |
| wall time per step | 796 s | 725 s |

Both arms have exact tokens: the sampler-vs-trainer KL stayed at or below 0.0024 on every trained step of either arm.
A's grad-norm spike (0.57 at step 19) is the 18-row step.

**Reward trend** (R(e) of finished experiments by hour, the same rule):

| Hour | A (`c4-A2`, files) | B (credited, from the service) |
|---|---|---|
| 0 | 0.255 (n 269) | 0.255 (n 258) |
| 1 | 0.215 (n 274) | 0.266 (n 239) |
| 2 | 0.123 (n 241) | 0.158 (n 246) |
| 3 | — | 0.256 (n 136) |

The hour-2 dip appears in both arms. Both use the same shuffled task order (seed 1219), so it is the task mix, not
learning. As expected at lr 2e-6, 20 steps moves no reward trend beyond noise. Neither arm diverges.

**Arm B's credit cases** (980 groups; arm A: 746 credited trials from its log):

| Case | B: n, mean A ± sd | A: n, mean A ± sd |
|---|---|---|
| peers | 879, 0.036 ± 0.148 | 672, 0.034 ± 0.146 |
| sel-agree | 70, 0 | 38, 0 |
| sel-differ | 26, −0.009 ± 0.025 | 28, −0.076 ± 0.130 |
| sel-no-nomination | 5, −0.1 | 8, −0.1 |

- Selector share is 10.3% (B) vs 9.9% (A).
- Arm B had no early-fallback case and no credit failure.
- Its outcomes: 1,068 scored, 2 error, 1 open (a trial still running at teardown).

**Pipeline:**
- **Trainer busy fraction:** p50 0.79 (B) vs 0.75 (A).
- **Weight-push pause:** p50 10.5 s (B) vs 10.6 s (A). Agent call latency during a push was p50 9.3 s, against 1.1 s
  outside pushes (B, 54k calls).
- **Arm B trainer algorithm:**
  - claim round trip p50 9.2 s (long polls while the queue was empty);
  - finished → claimed p50 0.7 s;
  - 0% dropped as stale;
  - 2.6% zero-advantage action tokens.

**Bottom line: the new path is validated as a training stack.**
- Over 20 steps it trained full batches without staleness.
- It used exact tokens, with a sampler-vs-trainer KL below 0.001.
- Its credit distributions per case match today's credit.
- Its consumption, cleanup and instrumentation worked.
- Its learning signals match arm A wherever A trained a full batch.

The C4 "FAIL" verdict comes from arm A's own staleness defect and from comparing segments with experiences. For a
row-equivalent batch, set `batch_experiences` to about 35 (open decision 1).

**Counts reconciled** (`~/wbq/lab/experience/c4/counts.txt`):

| | Arm A (`c4-A2`) | Arm B (`c4-B`) |
|---|---|---|
| Trials with result.json | 873 = 787 experiments + 86 selectors | 1,070 = 963 experiments + 107 selectors |
| Experiments with facts | 784 (3 crashed) | 961 scored, 2 error, 1 unfinished (the service; the plugin's decision) |
| Groups trained | 128 segments × 20 steps | 980 credited and consumed (879 experiments + 101 selectors) of 1,068 scored; the rest were still unclaimed at step 20 |
| Experiment trials per hour | 265 (span 2.97 h) | 250 (span 3.85 h) |
| Per slot-hour (48 slots) | 5.53 | 5.21 |
| Mean experiment duration | 9.6 min (p50 7.0) | 10.4 min (p50 7.4) |

- **"B 253" in `c4.json` was a comparison-script bug.**
  - Arm B's rollout dir also holds the forwarder's shadow spool, so the script read B with `SPOOL_SOURCE=spool`.
  - Under that source, archived records' rewards come from `records/<task>/private.json`, which the external-agent
    path never writes.
  - So 708 experiments were skipped as "missing verifier reward".
- **Fix (`c4_compare.py`):** the trials source is used whenever the trial dirs hold external-agent trajectories.
- **Correct reward trend for B:** the service's credited R by hour above (879 experiments).
- **"Trials done 1029":** a status snapshot taken before the end of the run.
- **Throughput:** arm B is about 6% slower per slot-hour. Both arms run the same 48-slot fleet with
  `LAB_INFLIGHT=48`; the difference is the external agent's longer experiments (+0.8 min mean). That fits host-side
  tool execution (remote tmux polling, the file-editor server's start of about 3 s per experiment). It is small enough
  not to block labsel1.

**Eval of `c4-B`'s checkpoint:** not worth it now. At 20 steps × lr 2e-6, the KL to the reference is 0.0035, so a
lab eval subset cannot separate it from the base. The mechanics check is the validation. Run evals on the first real
training run on this path, at its usual checkpoints.
