# External lab agent (design; Stages 0-1 implemented; the default lab agent)

**Default since `defaults/new-stack`:** the training launchers (with the experience service) and the lab evals
(`eval_lite_lab.sh`, `eval_full.sh`: tokens off, `CAPTURE=0`) run this agent unless `DISPATCH_AGENT_KIND=installed`
(or, for training, `TRAINER_BACKEND=miles`); see docs/port/README.md "Defaults and opt-outs". The dispatcher's own
fallback for a bare invocation stays `installed`. The forwarder's shadow spool (`CAPTURE=1`) is off by default and
deprecated.

Status: design on `design/external-agent` (off `port/platoon-c3` 242eb67); Stages 0 and 1 implemented on
`port/external-agent` with the decisions of §15 (see §16 for what the implementation changed or found).
Target architecture: the user's page (https://claude.ai/artifact/DKCh7g6t323rtp9jZb5cdh). The bar: lab format v2,
deep preset, **54.5% any-medal for the 35B** (and the 9B result when it lands).

Versions checked in source: Harbor 0.22.0 (MSL venv, hand-patched), OpenHands SDK/tools 1.62.0 (uv cache),
litellm 1.99.0 (MSL venv), SGLang 0.5.20.dev56 (via the forwarder's handling of its fields).

## 1. Goals and non-goals

Goals
- The lab harness is an **external** Harbor agent: the loop runs on the host and drives the sandbox only through
  Harbor's `environment` (`exec`, `upload_*`, `download_*`). It owns experiments, the lab record, the selector, time
  caps and the watchdog.
- It is "like any OpenHands harness": same SDK agent, prompts, condenser, tool schemas and tool semantics as today's
  in-sandbox runner, so the 54.5% holds.
- **Exact tokens go into the trial dir** (`agent/trajectory.json` + per-experiment ATIF trajectories): prompt ids,
  response ids, logprobs and weight_version of every call. The trainer reads trial dirs; the spool goes away.
- One user-facing command: `harbor run -d <tasks> -m <model> -a <...>:LabAgent --ak preset=deep`.
- The lab record across visits is a training-only option (`--ak record_store=<path>`), safe under concurrent visits,
  and replaces the dispatcher's snapshot/merge.
- No Harbor patches beyond what exists today; ideally fewer.

Non-goals (separate designs)
- The continuous-`harbor run` dispatcher. This design works with today's one-`harbor run`-per-trial dispatcher and
  with a continuous one alike: the agent does not care who launches it.
- Token-in-token-out (`input_ids`). Not needed for correctness (§5.4); possible later.
- Changing rewards, credit or the verifier. Rewards stay verifier-owned; `lab_credit/credit.py` and `rewards.py`
  are unchanged.
- Host-side validate grader plumbing (`dispatch.host_grader`, `val` upstream): stays an environment concern.

## 2. The key decision: (A) OpenHands loop on the host vs (B) a thin own loop

What the runner uses from OpenHands today (`src/rollout/lab_runner.py`):

| OpenHands piece | Used for | Host-side under (A) |
|---|---|---|
| `Agent`, `Conversation(max_iteration_per_run)`, `send_message`, `run`, `pause`, `state.events` | each experiment / selector = one conversation in a thread; nudges continue the same conversation; watchdog pauses | unchanged (pure Python, no I/O) |
| `LLM` (litellm, `usage_id`) | model calls, `LLM_TIMEOUT`, temperature | unchanged + a capturing subclass (§5.1) |
| `LLMSummarizingCondenser(max_size, keep_first)` | summary calls when history > `CONDENSER_MAX_EVENTS` | unchanged (LLM call only) |
| `TerminalTool` → `TerminalExecutor` → `TerminalSession` / `TmuxPanePool` → tmux | the shell; v2 wraps `TerminalExecutor.__call__` (caps, time notes, no-timeout interrupt) and `process_priority_prefix` (jail) | **needs a remote backend** |
| `FileEditorTool` (`FileEditor`, 879 lines of direct `open`/`stat`/`is_binary`) | view/create/str_replace/insert/undo | **needs remote execution** |
| `TaskTrackerTool` | task list (memory / optional `TASKS.md`) | unchanged (host memory) |
| `TokenEvent` | not used by the lab (forwarder captures) | not used (it reads the vLLM layout, §5.1) |

How hard the executors are (verified in tools 1.62.0):
- **Terminal.** All session logic (PS1 JSON markers, 30 s no-change timeout, hard timeout, follow-up input,
  `C-c`, output truncation) lives in `TerminalSession`, above a 7-method interface
  (`TerminalInterface`: `initialize/close/send_keys/read_screen/clear_screen/interrupt/is_running`). The default
  backend in the sandbox is the **tmux pane pool** (`TerminalExecutor` uses it whenever tmux exists): a command that
  is still running keeps its pane and the next independent command gets another pane. Lab v2 relies on this
  ("the process keeps running in the pane", background training, follow-ups). Plan: keep `TerminalExecutor`,
  `TerminalSession` and `TmuxPanePool` as they are and make **libtmux remote**: libtmux shells out to the `tmux`
  binary in one place (`libtmux.common.tmux_cmd`); route that call to `environment.exec("tmux -S <sock> ...",
  user="root")`. Plus 4 small host-coupling overrides: `_is_tmux_available` (sandbox), `build_terminal_env` (the
  sandbox's env, never the host's: it would leak host secrets), `process_priority_prefix` (sandbox `nice` + jail
  argv, today's `install_jail`), `_socket_creation_lock`/`mark_socket_owner` (no-op on host). Estimated ~250 lines.
  Correction (code of 1.62.0, and the differential test in tests/extagent): an INDEPENDENT command does not get a
  new pane while an earlier one still runs; it checks out the free pane, which `_prepare_pooled_session` interrupts
  (Ctrl-C) first. Panes > 1 only with concurrent tool calls. Background work survives only with `&`/`nohup`, as in
  the sandbox today (same code, same behaviour).
- **Polling cost.** `TerminalSession` polls `read_screen` every ≤0.5 s (`POLL_INTERVAL`) while a command runs, i.e.
  one `exec` (`capture-pane`) per poll. Mitigation built in from the start: `read_screen` calls a sandbox helper
  `msl-tmux wait --since <hash> --max 2s` that returns as soon as the pane changes, so an idle long command costs
  ≤0.5 exec/s and a busy one keeps today's latency. Stage 1 measures exec latency on fleet pods.
- **File editor.** Too many direct filesystem calls to shim. Run the unchanged OpenHands `FileEditor` **in the
  sandbox** as a one-shot helper (`/installed-agent/oh-file-editor '<action json>'` → observation JSON), with the
  same openhands-tools 1.62.0 Harbor installs there today. Undo history must persist across calls: the helper keeps
  `FileHistoryManager` state under `/var/lib/msl-lab/fe/<exp>/`. Runs as the experiment's user (§15 decision 2;
  today's runner, root, created root-owned files).
- **Threads ↔ asyncio.** Conversations run in threads (as today); the executors call `environment.exec` with
  `asyncio.run_coroutine_threadsafe(..., harbor_loop)`. Every bridged call has a timeout and is cancellable, so a
  stuck tool call can always be unblocked (§8).

Option (B), a thin own loop (httpx to SGLang, own tools, ATIF writer), would have to re-create the system prompt
and tool descriptions, message formatting (litellm conversion, reasoning content, tool-call JSON), the condenser,
stuck detection, the terminal's PS1/no-change/pool semantics and the file editor's exact messages. Each is a
behaviour surface the 54.5% was measured with; any drift needs a new eval to separate "harness changed" from
"policy changed". Its advantages (direct token control, `input_ids`, no threads) are not needed (§5.4).

**Recommendation: (A).** The capture problem is one seam (`LLM._build_completion_result`, §5.1); the executor
problem is a remote tmux backend + a remote file-editor helper, both reusing OpenHands' own code. (B) stays the
fallback if Stage 1 shows remote tmux cannot meet latency at training concurrency.

Host-vs-sandbox differences (A) must neutralise for parity:
- `AgentContext.current_datetime` defaults to the **host's** local time (JST on ABCI) and is in the system prompt;
  set it from the sandbox (`date -Iminutes` at setup) so the prompt text matches today's.
- Tool env: tmux sessions get the sandbox's environment (+ per-experiment env, as today), never host env.
- The same SDK/tools version (1.62.0) on the host as in the sandbox; prompts read from `src/agents/prompts`.

## 3. Component map

| Today | New | Notes |
|---|---|---|
| `src/rollout/openhands_agent.py` `LabOpenHandsSDK` (installed) | `src/agents/lab_openhands_agent.py` `LabAgent(BaseAgent)` | external; `capabilities = AgentCapabilities(atif=True)` |
| `src/rollout/lab_runner.py` (in sandbox) | `src/agents/lab_openhands_agent.py` (`LabRun`: experiments, continuous scheduler, selector, watchdog, final answer) | logic moved as-is: `lab_prompt`, `plan_next`, `command_limits`, `time_note`, `choose_final` stay pure functions |
| `cap_terminal`, `install_jail`, `Jail` (in sandbox) | `src/agents/lab_tools.py` | remote tmux backend, remote file editor, jail via `exec`, capturing LLM, ATIF writer |
| `CondensingOpenHandsSDK` / `LiteOpenHandsSDK` | `src/agents/openhands_agent.py` `OpenHandsAgent` | external single-agent OpenHands (condenser, auto-continue) from the same `lab_tools` |
| `src/rollout/claude_code_agent.py`, `cc_runner.py` | `src/agents/claude_code_agent.py` (moved) | stays installed (CC is a binary); token capture for CC: open question |
| `src/rollout/experiments_cli.py`, `lab_validate_wrapper.sh`, `prompts/` | `src/agents/sandbox/` (`experiments`, `validate` wrapper), `src/agents/prompts/` | still run **in** the sandbox; + hidden `experiments _auto-submit/_nosub/_publish` subcommands the host calls |
| `src/rollout/lab_record.py` + dispatcher snapshot/merge | `src/agents/record_store.py` | host-side, flock, append at experiment end; `private.json` dropped (§6) |
| `src/rollout/dispatch.py` | unchanged at first, then loses `LAB_AE`, snapshot/merge, `lab_index`/`sel_index`, `merge_selection` | launches `-a ...:LabAgent --ak ...` |
| `src/relay/node_forwarder.py` capture + `_strip_for_client` | forwarder passes ids through; capture optional (shadow) | §9 |
| `src/lab_credit/spool.py` `SpoolScan` | `src/lab_credit/trials.py` `TrialScan` (same facts/segments) | §10 |
| `src/platoon_spool/workflow.py` `SpoolWorkflow` | `TrialWorkflow` (same class over `TrialScan`) | MILES adapter gets it too |

## 4. Trial lifecycle with the external agent

Harbor (`trial/trial.py`): start env → `agent.setup(env)` → `agent.run(instruction, env, context)` under
`asyncio.wait_for(agent timeout)` → download `/logs/agent` into `<trial>/agent/` (merge; same names replaced) →
verifier (in sandbox) → `result.json`.

`LabAgent.setup(env)` (as root, via `exec`/`upload_file`):
1. tmux present (the task images have it: today's lab trials log `TmuxPanePool initialized`; install like
   Terminus2's `_install_recording_tools` if missing), openhands-tools 1.62.0 for the file-editor helper (Harbor's
   `uv venv /opt/openhands-sdk-venv` install, as today), the `msl-tmux` helper.
2. `experiments`, the validate wrapper, `/var/lib/msl-lab/{store,archive}`, `config.json` (today's `main()` fields),
   `/workspace` mode 1733, `LAB_VALIDATE=off` removals: the shell of today's `LabOpenHandsSDK.install`, unchanged.
3. Record (training only, `record_store` set): under the store lock, list the task's record folders → `t` = count;
   upload them to `/var/lib/msl-lab/archive` (root-owned, `a+rX`). Unset: empty archive.
4. Read the sandbox clock/TZ and default user (`LAB_EXP_USER`).

`LabAgent.run()`:
1. Mode `lab` (eval; `LAB_CONTINUOUS=1` today): `run_continuous` on the host: up to `parallel` experiments, each one
   OpenHands conversation in a host thread with its own tmux server and jail in the sandbox; the final selector in
   the same trial; `choose_final` copies the pick to `/workspace/predictions.csv` (and `predictions_bestval.csv`) by
   `exec`. Mode `experiment` (training): one experiment. Mode `selector` (training): one selector.
2. Experiment end (any reason): `exec experiments _auto-submit|_nosub` (as today's in-process calls), then
   `_publish` (store + `/logs/agent/records/<id>/` + `/logs/agent/submissions/<tag>.csv` **in the sandbox**: the
   verifier reads `/logs/agent/submissions`), then `download_dir` of the record to the host and, in training,
   append it to the record store.
3. Every LLM call is captured into that experiment's ATIF trajectory on the host (§5).
4. `finally` (also on Harbor's timeout `CancelledError`, bounded by a shielded 60 s): pause conversations, kill
   jails, write records/no-submission records, final answer, flush trajectories.

Host files (never collide with downloaded `/logs/agent` names): `agent/trajectory.json`, `agent/trajectories/*.json`,
`agent/lab/` (selection.json, results, events, timing). Sandbox `/logs/agent`: `submissions/`, `records/` only.

## 5. Token capture and trajectory format

### 5.1 Capture
- The forwarder already adds `logprobs`, `return_prompt_token_ids`, `return_token_ids` (non-streaming) and will
  stop stripping them (§9). The harness LLM sends nothing special. **Do not** put `return_token_ids` into
  `litellm_extra_body`: OpenHands' `Agent._maybe_emit_vllm_tokens` then reads `raw_response["prompt_token_ids"]` and
  `choices[0].provider_specific_fields["token_ids"]` (vLLM layout) and would raise on SGLang's layout.
- litellm (1.99 verified; re-verify on the version openhands-sdk 1.62.0 needs, `>=1.104.3,<1.106`) keeps unknown
  choice keys in `choices[i].provider_specific_fields` (`prompt_token_ids`, `response_token_ids`), keeps
  `choices[i].logprobs`, and sets unknown top-level keys (`metadata`) as attributes.
- Seam: `CapturingLLM(LLM)` overrides `_build_completion_result(resp)`, the one place every accepted chat
  completion passes (agent steps and condenser summaries alike; retried/invalid samples never reach it). It
  appends one call record to the conversation's sink (a private attribute kept by `model_copy`, so the condenser's
  `usage_id="condenser"` copy shares it), keyed by `resp.id`, which OpenHands stores as
  `ActionEvent/MessageEvent/Condensation.llm_response_id`.

### 5.2 Fields

| Source (SGLang response via forwarder) | ATIF `Step` field (one agent step per LLM call, `llm_call_count=1`) |
|---|---|
| `choices[0].prompt_token_ids` | `metrics.prompt_token_ids` (full prompt, as Terminus2) |
| `choices[0].response_token_ids` | `metrics.completion_token_ids` |
| `choices[0].logprobs.content[].logprob` | `metrics.logprobs` |
| `usage.prompt_tokens / completion_tokens / cached` | `metrics.prompt_tokens / completion_tokens / cached_tokens` |
| `metadata.weight_version` (min over `weight_versions` spans) | `metrics.extra.weight_version` |
| forwarder `metadata.msl.{source, floor, upstream, lora}` | `metrics.extra.{weight_version_source, weight_version_floor, upstream, lora_path}` |
| `choices[0].finish_reason`, request sampling params | `metrics.extra.{finish_reason, sampling}` |
| — | `metrics.extra.{call_id, ts, latency_s, aligned, usage_id ("agent"/"condenser")}` |
| message content / reasoning / tool calls | `message`, `reasoning_content`, `tool_calls` |
| the observations of those tool calls | `observation.results[]` (time notes included, as the model saw them) |

`aligned` = ids and logprobs present and equal length (today's `ids_logprobs_aligned`). `call_id` = `resp.id`
(unique; consumed-set key). `weight_version` per call is what the engine reported for that request (SGLang serves a
request under one version); LoRA pools: the forwarder stamps the adapter version (§9).

### 5.3 Files and segments
- `agent/trajectories/<tag>.json` (`exp01`…, `selector`): one ATIF `Trajectory` per conversation,
  `trajectory_id=<trial>/<tag>`, steps in call order (system/user steps for the prompt and nudges, agent steps per
  call). `extra`: `{kind: experiment|selector, tag, dir, t (record size at its start), record_ids, ended_by,
  watchdog, calls, seconds}`. Written at the conversation's end and checkpointed every N calls (atomic rename), so a
  killed trial still leaves what it had.
- `agent/trajectory.json`: the root ATIF trajectory of the lab. Its steps are deterministic dispatch steps
  (`source: agent`, `llm_call_count: 0`) whose `observation.results[].subagent_trajectory_ref` =
  `{trajectory_id, trajectory_path: "trajectories/<tag>.json"}`. `extra.lab`: today's trajectory dict (mode, `t`,
  snapshot ids, experiments/results, store, final, selection).
- `AgentContext.rollout_details`: one `RolloutDetail` per conversation (Terminus2 convention), but only **counts and
  paths** in `metadata`, not the ids again (`result.json` would double the bytes). Open question 3.
- **Segments**: unchanged rule. Today a segment = a run of one trial's calls whose token streams extend each other
  (`lab_credit.spool.extends`); a trial is one experiment. New: the same rule over the agent steps of one
  experiment's trajectory in order. An episode = `(trial, tag)`; in training one trial = one experiment, so episode =
  trial as today. Condenser calls are in the trajectory (`usage_id: condenser`) exactly as they are in the spool,
  so segment parity holds; whether to train them is open question 4.
- `is_copied_context` is not used: steps are LLM calls, never copied history. A condensation shortens the next
  prompt, so the next call simply starts a new segment.

### 5.4 Is token-in-token-out needed?
No. Every call's prompt ids are exactly what the model saw and its response ids/logprobs exactly what it sampled,
so each segment is an exact training sequence. Prefix breaks (chat-template re-rendering of earlier turns,
condensation) only split segments. Measured on the spool (segment index, 2026-12-18): `rollout-c3plat1` 28
experiments, median 39 calls, **2.6 segments/experiment, ~13 calls/segment**, median 36k tokens/segment;
`rollout-lv2-smoke1` 49 experiments, 2.55 segments, 42k tokens. `input_ids` would merge those into fewer sequences
but would show the model raw earlier-turn tokens (e.g. past reasoning the template drops): a behaviour change that
needs its own eval. Defer.

## 6. Record store (training only)

`--ak record_store=<dir>`; unset (evals, users) → a fresh empty record per trial.

```
<record_store>/<task>/
    <id>/record.json + code/ + keep/ + <submission>   immutable once written (today's layout)
    seq                                               last seq
    .lock                                             flock (as lab_record.locked; works on /groups Lustre today)
```
- **Load** (setup): under the lock, list `*/record.json` → `t` = count, ids = snapshot. Upload those folders.
- **Append** (each experiment's end, before the verifier): copy the downloaded record to `.<id>.tmp`, then under the
  lock assign `seq += 1`, write `record.json` with `seq, trial, t, merged_at`, `os.replace` into place. Idempotent by
  id. Concurrent visits only contend on the lock for the rename.
- **`private.json` goes.** Today merge runs after the verifier to store test scores/rewards next to the record. The
  harness appends before grading, so these stay where the verifier writes them: the trainer joins
  `record.trial → <trials>/<trial>/*/verifier/grade.json` (§10). The store holds nothing agents may not see.
- Killed trials: the harness writes a `no-submission` record in its `finally`. A hard kill (SIGKILL of harbor) leaves
  none (today the dispatcher wrote a stub when the spool had calls); the trainer already skips trials without a
  record; the next experiments' `t` is simply the count they saw.
- Kept files: today a hard-link snapshot is bind-mounted (no copy). Uploading adds bytes per trial (records up to
  GBs with `--keep` checkpoints, `LAB_ARCHIVE_WARN_GB=5`). Options in open question 5.

## 7. Selector

- Eval (`mode=lab`): inside the same trial after the experiments, as today (`LAB_SELECTOR=1`, reserved
  `LAB_SEL_MAX_SECONDS/ITER`); the nominee becomes `/workspace/predictions.csv`.
- Training: a **separate trial** `--ak mode=selector --ak record_store=...`, launched by the dispatcher when a visit's
  experiments are all appended (its scheduling decision, unchanged). The selection goes to `agent/lab/selection.json`
  and the root trajectory's `extra.lab.selection`; the trainer reads it there instead of `selections/<trial>.json`.
  Recommended over "inside the last experiment's trial": the selector must see the whole visit and its own trial
  keeps its tokens, `t` and reward separate.

## 8. Time caps, watchdog, isolation

| Concern | Today (in sandbox) | New |
|---|---|---|
| Experiment deadline, pause, nudges, `LAB_RUN_GUARD_SECONDS` | runner threads | host threads, same code |
| `command_limits`, time notes, no-timeout interrupt | wrapper on `TerminalExecutor.__call__` | same wrapper on the host's `TerminalExecutor` |
| Submit / nominate detection | thread polls `.submitted` / `.nominated` every 2 s | one `exec test -e` after each terminal/file action (no extra poller) |
| Force-stop (`LAB_EXP_GRACE_SECONDS`) | kill jail, pause, abandon thread, `os._exit` | kill jail by `exec`; cancel the bridged `exec` futures so the tool call returns; **never `os._exit`** (it would kill harbor) |
| PID namespace per experiment | `unshare` holder + `nsenter/setpriv` prefix | **still in sandbox**: holder started by `exec` (root, `setsid`), prefix injected into the tmux window shell |
| tmux server | root, outside jails | same (one server per experiment, root, outside its jail) |
| `/workspace` 1733, per-exp TMPDIR/cache, thread caps, memory watchdog | runner + env | same (env via tmux session env; memory watchdog is hpc-sandbox's) |
| Model access | runner holds `LLM_API_KEY` + URL in the sandbox | **host only**: key and URL never enter the sandbox |
| Runner killed by `kill -9 -1` | prevented by running it as root outside jails | impossible: it is not in the sandbox |

The jail is still needed: it protects siblings and the tmux server, not the runner.

## 9. The forwarder's reduced role

Keeps: session routing `/sessions/<trial>.<tag>/v1` (sticky engine per experiment → prefix cache; `.`, not `~`: the
spool file name keeps only `[A-Za-z0-9_.-]`, so `~` would vanish and break the session <-> spool join), engine routing
(the router drops `response_token_ids`), lent-engine and LoRA routing, `request_defaults`, `MAX_GEN_TOKENS` cap and
its context-length retry, admin-route block, health. Changes:
- Pass ids through: no `_strip_for_client` of id fields; add `logprobs/return_*` as today.
- Stamp the version it knows into the response: `metadata.msl = {weight_version, source: engine|adapter|floor,
  floor: [v0, v1], upstream, lora_path}` (today's `extra`), so the harness records exactly what the spool did.
- Capture: off by default; kept as a **shadow** (`CAPTURE_DIR`) for Stages 1–3 parity (call-by-call equality).
- `EPISODE_BUDGET` / `TRIAL_MAX_*` notes rewrite prompts in the forwarder; unused by the lab and incompatible with
  "inference only turns tokens into tokens": drop (any such note belongs in the harness).

## 10. Trainer side

- `lab_credit/trials.py` `TrialScan`: same interface and facts as `SpoolScan` (`[first call id, aligned, seq len,
  min weight_version]` per segment, cached by `(size, mtime_ns)` of the trajectory files, same index file). It reads
  `agent/trajectories/*.json` and yields call dicts in the spool's shape (`id, ts, prompt_token_ids,
  response_token_ids, response_logprobs, ids_logprobs_aligned, weight_version, finish_reason`), so `segments`,
  `seq_len`, `aligned`, `min_version` and everything downstream are untouched.
- `engine.LabCredit.experiments()`: iterate trial dirs with `result.json` (not `lab_index/`); `t` from the
  trajectory's `extra`; archived records' test scores/rewards from the join of §6 (a small cached
  `record id → reward` map) instead of `records/<task>/private.json`; selections from selector trials' trajectories.
- `credit.py`, `rewards.py`, `config.py` (+ `SPOOL_SOURCE=trials|spool`) and the frozen advantages unchanged.
- `platoon_spool/workflow.py`: `TrialWorkflow` = `SpoolWorkflow` over `LabCredit(source=TrialScan)`; datum building
  (`segment_datum`, version map `SPOOL_VERSION_SHIFT`, experiment norm) unchanged. `spool_rollout.py` (MILES) gets
  the same switch.
- `dispatch.fresh_validates` (reads the spool) → read the trajectory's validate observations, or drop
  (`--stop-after-validates` is not used by the lab).

## 11. Harbor patches

| Hand-edited file in the MSL venv | Needed by the external agent? |
|---|---|
| `agents/installed/openhands_sdk.py` (no `LLM_REASONING_EFFORT`; stdout → `steps.jsonl`) | No (installed OpenHands only). Keep while installed agents are in use. |
| `agents/installed/openhands_sdk_runner.py` (LLM timeout; live `rollout.jsonl`) | No: the harness builds its LLM (timeout explicit) and writes its own trajectories. |
| `trial/trial.py` (skip secret scrub of `config.json` for `job resume`) | No, if no secret is in agent kwargs: the key comes from the host env (`MSL_LLM_API_KEY`), never `--ak`. Verify with a resume in Stage 1, then drop. |
| `agents/installed/mini_swe_agent.py` (`--with mcp`, no `--exit-immediately`) | Unrelated; unchanged. |
| (also differs: `environments/singularity/singularity.py`, older retry counts) | Unused with hpc-sandbox. |

New dependency: openhands-sdk/-tools 1.62.0 **in the host venv** next to harbor 0.22.0. It needs litellm
`>=1.104.3,<1.106` (venv has 1.99.0; harbor allows `>=1.92`) and pulls heavy extras (browser-use, tom-swe): install
tools with `--no-deps` + the few deps of terminal/file_editor/task_tracker. Pin both in a `lab-agent` extra.

## 12. User-facing CLI

```
export MSL_LLM_API_KEY=...            # never on the command line (config.json, trial.py patch)
harbor run -d <tasks> -m litellm_proxy/<model> -e src.sandbox.hpc_sandbox_env:HpcSandboxEnvironment \
    -a src.agents.lab_openhands_agent:LabAgent --ak base_url=http://127.0.0.1:<fwd port> --ak preset=deep -n 8
# training (dispatcher): --ak mode=experiment --ak record_store=<run>/records [--ak tokens=on]
#                        --ak mode=selector   --ak record_store=<run>/records
```
- `--ak` keys = today's `LAB_*` names in lower case without the prefix (`parallel`, `exp_max_seconds`,
  `auto_submit`, `sel_top_m`, …); `preset=wide|deep` fills them (explicit keys win), replacing `eval_lite_lab.sh`'s
  preset logic and the dispatcher's `LAB_AE` list. Env fallbacks (`LAB_*`) kept for one migration period.
- `tokens=on|off`: ids/logprobs in trajectories. Default on for `mode=experiment|selector`, off for `mode=lab`.
- The user's `msl.agents...:LabAgent` path needs an `msl` package (pyproject mapping `msl` → `src`); until then
  `src.agents...` (open question 1).

## 13. Migration plan

| Stage | What | Gate |
|---|---|---|
| 0. CPU unit tests (qsub rt_HC) | (a) capture: recorded SGLang responses (spool + raw dumps) → steps; ids, logprobs, alignment, version spans, LoRA stamp. (b) `TrialScan` vs `SpoolScan`: a converter writes existing c3plat1 spool + trial dirs as new-format trajectories; facts, segments, advantages and `segment_datum_dict` byte-equal. (c) remote tmux backend on a local fake `exec` env running OpenHands' own terminal cases (no-change, hard timeout, pool follow-up, `C-c`, jail prefix). (d) file-editor helper round trips incl. undo. (e) record store: N processes appending, snapshots consistent, ids unique, seq dense. | all pass |
| 1. 1-task smoke (hpc-sandbox fleet, short budgets, 35B pool) | `mode=lab` and `mode=experiment` + `mode=selector` with a record store; forwarder shadow capture on | trajectories validate as ATIF; **100% call-by-call equality** of ids/logprobs/version vs the shadow spool; verifier grades; record store appends; exec rate and p50/p99 latency logged; `harbor job resume` works without the `trial.py` patch |
| 2. Lab v2 eval parity | 35B, deep preset, same task set and run count as the 54.5% reference; then the 9B against its result | any-medal within the reference's run-to-run noise (decide the margin before looking: e.g. paired per-task, ±1 SE); behaviour distributions comparable: experiments/run, steps and calls/experiment, submitted/auto-submitted/no-submission rates, condensations, tool-error rate, selector nominate rate, watchdog events |
| 3. C4 A/B training | the C3 platoon config, arm A = installed agent + spool, arm B = external agent + `TrialWorkflow`, same tasks/seed | B: segments/experiment and tokens/segment as A; trainer-vs-sampler logprob mismatch (`mismatch_metrics`) as A (exact tokens); `batch/own_reward` and evals at fixed steps within noise |
| 4. Retire | forwarder capture off, dispatcher snapshot/merge/`lab_index` removed, `private.json` readers removed, installed lab agent deleted after one release | — |

## 14. Risks

1. **exec throughput/latency** on fleet pods: terminal polling × hundreds of trials. Mitigations: `msl-tmux wait`,
   batching `exec` (capture + status in one call); measured in Stage 1; fallback (B) or an in-sandbox tool server.
2. **Behaviour drift** from host-side execution (timing of polls, tmux env, datetime/TZ in the prompt, file editor
   as a helper). Stage 2 gates it; Stage 0(c) catches semantic differences early.
3. **Host venv**: litellm bump to 1.104.x under harbor 0.22.0 (harbor's own LiteLLM wrapper, installed agents);
   heavy optional deps. Test the existing installed agents after the bump.
4. **Host load**: OpenHands + litellm in every harbor process on the CPU client node (hundreds in flight).
   Measure RSS/CPU per trial in Stage 1; one harbor process with `-n` concurrency (continuous run) amortises it.
5. **Cancellation**: Harbor cancels `run()` at its timeout; threads cannot be killed. All bridged calls must be
   cancellable and the cleanup bounded; a stuck thread must not hold the event loop.
6. **Record upload size** (kept checkpoints) vs today's zero-copy bind mount.
7. **Lost records on hard kill** (no dispatcher stub any more).
8. **Trajectory size**: full prompt ids per step ≈ today's spool bytes, now in trial dirs (deep eval experiments
   could reach ~200 MB each; hence `tokens=off` for evals).
9. **SGLang/litellm field drift** (ids moved, router dropping them): Stage 0(a) fixtures + a startup self-check
   (first call must carry aligned ids when `tokens=on`, else fail the trial loudly).
10. **libtmux internals** (`tmux_cmd`, socket handling) are private API: pin libtmux; Stage 0(c) covers it.

## 15. Open questions (decisions for the user)

1. Package name: `msl.agents` (needs a pyproject mapping) or `src.agents` for now?
2. File editor: remote helper running the unchanged OpenHands `FileEditor` (recommended, parity) or a host
   reimplementation over `exec`? And keep it as root (today) or run it as the experiment's user?
3. Token storage: full prompt ids per step (ATIF/Terminus2 convention, recommended) or prompt ids only at segment
   starts + deltas (≈10× smaller, non-standard)? Duplicate ids into `result.json` `rollout_details` or not?
4. Train on condenser calls (today: yes, implicitly, since they are in the spool)?
5. Archive in the sandbox: upload all record folders incl. kept files (simple), upload without `keep/` and fetch on
   `experiments fork` (needs a host round trip from inside the CLI), or bind-mount `record_store` read-only via the
   environment's mounts (today's zero-copy, but job-wide and exposes other tasks' records to root in the pod)?
6. Training selector as a separate trial (recommended) or inside the visit's last experiment trial?
7. Drop `private.json` and join rewards from trial dirs (recommended), or have the dispatcher keep writing it?
8. Parity margin for Stage 2, fixed before the run: which noise estimate and how many runs?
9. Claude Code agent tokens: leave CC on the forwarder spool (capture stays for CC only) or out of scope?
10. `input_ids` (TITO) as a later experiment, given 2.6 segments/experiment today?

## 16. Implementation (Stages 0-1, branch `port/external-agent`)

Decisions of §15 applied: 1 `src.agents` (`src.agents.lab_openhands_agent:LabAgent`); 2 the file editor runs in the
sandbox as the experiment's user; 3 full prompt ids per step, `tokens=on|off` (off for `mode=lab` unless set, on for
experiment / selector; the smoke sets it on); 4 condenser calls are captured (`metrics.extra.usage_id = condenser`);
5 the archive is uploaded without `keep/`, kept files are uploaded when a command runs `experiments fork ID`
(the host sees it in the command before running it; no CLI round trip needed); 6 the training selector is its own
trial (`mode=selector`); 7 no `private.json`: `lab_credit.trials.private_from_trials` joins record.trial -> grade.json;
8 Stage 2 not run; 9 Claude Code unchanged; 10 no `input_ids`.

What the code is (and where it differs from §2-§12):
- Modules instead of one `lab_tools.py`: `bridge.py` (thread -> asyncio exec with stats), `remote_tmux.py`,
  `remote_file_editor.py` + `sandbox/oh_file_editor.py`, `capture.py`, `atif.py`, `record_store.py`,
  `sandbox/lab_sandbox.py`.
- Remote tmux: libtmux's `tmux_cmd` is replaced by a dispatcher that routes only servers whose `tmux_bin` is an
  `msl-remote:<key>` token; `RemoteTmuxPanePool` / `RemoteTerminalExecutor` override only `initialize` /
  `_create_pane` / `__init__` (host couplings). The tmux server starts under `env -i <sandbox env + exp env>`.
  `read_screen` waits in the sandbox (`lab_sandbox.py screen`, up to 2 s) only inside a poll loop.
- No hidden `experiments _auto-submit/_nosub/_publish` subcommands: `lab_sandbox.py` (run with the OpenHands venv's
  python, `MSL_LAB_PURE=1`) calls `lab_runner.publish / choose_final / Jail` and the CLI's `auto_submit_record /
  nosub_record / candidates` directly, so the sandbox side is byte-for-byte the runner's. `lab_runner.py` imports
  OpenHands optionally and reads its configuration through `ENV`, a per-thread overlay of os.environ (the host runs
  several trials' configurations per process); unchanged in the sandbox.
- The conversation workspace is the sandbox path (it is in the file editor's tool description); LocalConversation's
  host `mkdir` of it is skipped for registered sandbox dirs. `OH_PERSISTENCE_DIR` is set to an empty dir before
  OpenHands is imported (ABCI's `~/.openhands` exists).
- Sessions are `<trial>.<tag>` (§9 note); a request that asks for its ids (per request; formerly `FWD_PASS_IDS=1`) keys shadow spool records by the response
  id, which is the trajectory step's `call_id`, so trajectories and spool join call by call.
- The dispatcher (`DISPATCH_AGENT_KIND=external`) passes the key as `MSL_LLM_API_KEY` only; with the record it writes
  `lab_index` / `sel_index` from the trajectory's `extra.lab.t` after the trial.
- Harbor patches: the MSL venv differs from harbor c178c20 in 5 files (trial.py config scrub, installed
  openhands_sdk{,_runner}.py, mini_swe_agent.py, singularity.py); the external agent uses none of them and its venv
  (`scripts/port/mk_ext_venv.sh`, `~/msl-ext-venv`: litellm 1.105.7, libtmux 0.70.0) has none. `harbor job resume` with stock Harbor 0.22.0 (no trial.py patch) works: tested with 3 trials,
  SIGTERM mid-trial: the config matches (no secret in the external agent's config), the finished trial is kept,
  the cancelled one deleted and rerun, every result.json complete, no sandbox / tmux left; a cancelled trial no
  longer appends to the record store. The trial.py patch is not needed by the external agent.
- Found: Harbor uploads the host agent dir back into the sandbox after `run()` (`_upload_agent_logs`), so token
  trajectories are copied into the sandbox before the verifier (cost; see Stage 2 prerequisites).

Stage 0 (CPU, all green): MSL suites 169 passed (installed path unchanged); tests/extagent 18 passed (remote tmux incl.
a differential test against OpenHands' local terminal, env isolation, file editor = local editor action for action
incl. undo and a 180 kB create, capture through litellm 1.105.7 and through the forwarder vs its shadow spool, ATIF,
record store with 6 concurrent appenders, config / dispatch); tests/accum/test_trialscan.py; rollout-c3plat1:
55 spool files / 1714 calls converted, facts, eligible lists and 111 datums (119 MB) byte-equal at 4 polls. CPU end to
end (fake SGLang, real dispatcher / forwarder / hpc-sandbox pod): 22/22 calls token-equal, TrialScan == SpoolScan,
submit + auto-submit + time notes + selector nomination + verifier grade; exec p50 6 ms (tmux), file editor 3.8 s per
call (OpenHands import in the one-shot helper), harness CPU 1.5% of wall.

Stage 1, first GPU smoke (extagent-s1): no model call succeeded. The launchers export LLM_TIMEOUT=0 meaning "the
agent's default"; LabAgent read it as a 0 s timeout ("Connection error" on every call). Fixed (0 = unset for the
plain keys); the gates now fail an experiment that crashed or made no call. File editor: now a per-experiment server
in the sandbox (`oh_file_editor.py --daemon`, fully detached; stdlib client per action): ~5 ms per edit in a pod
(start ~3.3 s once per experiment), one-shot fallback. Rerun: extagent-s1b.

Before Stage 2 (the file-editor latency is fixed); token
trajectories outside the upload-back (or `tokens=off` evals as planned); the parity margin (§15 decision 8); the
Stage 1 gates on the GPU smoke; `harbor job resume` without the trial.py patch.

## 17. Next: experience service and credit estimators

The successor of the spool and the credit path are designed in [`EXPERIENCE_AND_CREDIT.md`](EXPERIENCE_AND_CREDIT.md): a
durable experience service that the LabAgent streams steps to and a Harbor job plugin posts outcomes to; an
`ExperienceWorkflow` that returns trajectories so platoon converts and credits them; `LabCredit` and OPCD
(`ContextDistill`) as platoon credit estimators; stages E0-E3 and O1-O2.

## 17. TITO (token-in-token-out), opt-in (`port/tito`)

`--ak tito=on --ak tito_tokenizer=<served model's HF dir>` (dispatcher: `LAB_TITO=1`, tokenizer default the
POOL_SPEC policy's path). `src/agents/tito.py`; boundary rules as platoon's `gateway/tito.py`. A call whose messages
are the previous call's + the echoed reply + new messages is sent with SGLang `input_ids` = previous prompt ids +
sampled ids [+ `<|im_end|>` if the completion was cut] + the template's suffix after the last assistant turn's end
marker (tool responses / user turn + `<|im_start|>assistant\n<think>\n`); messages and tools still go along for
SGLang's tool-call and reasoning parsers. Everything else falls back to SGLang's own rendering with a reason
(condenser: `history_changed`; a real user turn on Qwen3.5/3.6 without preserve_thinking: `rerender_differs`; reply
changed, tools changed, other stop token). The call record keeps `tito.{reason, n_input_ids, n_prefix}`.
TITO stitches on the previous call's prompt / response ids, so a TITO conversation always asks for them per request
(`CAPTURE_REQUEST`: `return_prompt_token_ids` + `logprobs` in `litellm_extra_body`), also with `tokens=off`; the call
records then drop the ids as usual (`tokens=off`), but the forwarder sees an id-asking request (shadow spool, if on).
Stitch modes (`--ak tito_stitch=suffix|extend`, `LAB_TITO_STITCH`; default `suffix`):
- `suffix` (default): the suffix is the template's rendering of the NEW messages taken in context -- the text after
  the echoed assistant turn's end marker in a render of the whole conversation, so consecutive tool messages are
  grouped into one user turn of `<tool_response>` blocks and closed by what follows, as the template does -- appended
  to the raw stream. The full re-render is NOT required to extend the previous history render, so a real user turn
  (a nudge) stitches. Difference from the native template, intended (on-policy): after a nudge the stitched prompt
  keeps the earlier turns' raw reasoning, which Qwen3.5/3.6's template would drop once the nudge is the last user
  query; the model is conditioned on exactly what it produced. preserve_thinking is then unnecessary for TITO.
- `extend` (conservative, platoon's rule): also requires `full.startswith(history)`; a nudge falls back
  (`rerender_differs`) and starts a new stream.
`--ak preserve_thinking=on` (`LAB_PRESERVE_THINKING=1`) sends `chat_template_kwargs.preserve_thinking` in text mode
and TITO alike (Qwen3.6's template reads it; Qwen3.5-9B's does not).

Text-mode prefix breaks, extagent-s1b (9B, 189 consecutive call pairs; `tests/extagent/prefix_breaks.py`): 178
extend; 11 break: 7 same text re-tokenized differently, 2 tool calls re-serialised by the template (a JSON `true`
rendered `True`; a parser-repaired function name), 2 condenser. No real user turn came between calls (time notes are
inside tool output; nudges were not used): (a) and (d) are 0 there. TITO removes the 9 non-condenser breaks.

Segments over `SPOOL_MAX_TOKENS`: a segment's sequence is its LAST call's prompt + response, so splitting at call
boundaries cannot shorten a call; a TITO stream that crosses the cap today loses ALL its calls (the segment fails the
cap filter). `SPOOL_SEG_CAP_SPLIT=1` cuts the segment before the first call that would cross the cap: the calls up to
the cap stay one exact datum, and each later call is over the cap on its own (its own context is longer), so it needs
context parallelism to be trained at all. Training later calls on a truncated context ("unmasked prefix" windows)
is not on-policy (the model sampled them with the full context) and is not recommended; the choice is CP (or a
larger cap) vs dropping the calls past the cap.
