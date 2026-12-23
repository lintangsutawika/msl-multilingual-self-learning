# tbs-harder-1 on MSL's sandbox stack (OPCD student tasks)

Status: checked 2026-12-19 on CPU nodes (rt_HC), no GPU, no LLM. Companion to `OPCD.md`.
Data: `/groups/gai51740/aci18914wh/msl/data/science-rl/tasks/tbs-harder-1` (500 native Harbor tasks), index
`data/tbs-harder-1.jsonl`. Outputs: `/groups/gai51740/aci18914wh/msl/runs/opcd-tasks/` (`survey.json`, `smoke1`..`smoke5`).

**Verdict.** After five fixes to `src/sandbox/hpc_sandbox_env.py` (commit b284001) and with prepared SIFs (agent and verifier),
the oracle passes **8/8** and an empty answer (`nop`) scores **0/8**: one task per domain, Harbor 0.22 + `HpcSandboxEnvironment`,
local pods on one rt_HC node. Without the fixes nothing runs: 0/16 trials got to the verifier.

## 1. What the tasks are (all 500, `scripts/opcd/task_survey.py`)

| Property | Value (all 500 unless noted) |
|---|---|
| Domains | msc2020 76, nasa-engineering 73, mesh 68, physh 62, acm 60, gcmd 59, uat 52, edam 50 |
| Schema | task.toml `schema_version = "1.4"` (Harbor 0.22 supports it) |
| Timeouts | agent 14400 s, verifier 14400 s, no `build_timeout_sec` |
| Resources | agent and verifier: 2 cpus / 4 GB (244 tasks), 4 cpus / 8 GB (256), one at 16 GB; **0 GPUs**, no CUDA in any Dockerfile |
| Network | agent `public`; verifier `no-network` |
| Users | agent `user = "65534"` (nobody); verifier `root` |
| Verifier | **`environment_mode = "separate"`**: its own image from `tests/Dockerfile`; the agent's `artifacts` (1–10 paths under `/work`) are copied to it |
| Images | `FROM python:3.12-slim` (491) or the same image by digest (9); single stage; only FROM/RUN/ENV/WORKDIR/COPY/USER: all replayable |
| Packages | pinned pip installs (numpy 1.26–2.5, scipy, …) + apt (curl, git, sometimes make); **284 distinct agent and 284 verifier signatures** |
| Oracle | `solution/solve.sh` ships with every task |
| Reward | binary, `reward.txt` (0/1) at `/logs/verifier`; `reward.json` only appears in a `rm` |
| Grader | `tests/launch.py` → `verifier-command.sh` → `verifier/grade.py` with `trusted/submission_harness.py`: it **re-runs the agent's submission program** without network (on held-out instances in 245 tasks, says the instruction), in a seccomp fence, and checks its outputs; `runtime.json` `namespaces: false` everywhere |
| Size | `environment/` median 1.2 MB, p90 9.4 MB, max 40 MB |

## 2. What broke, and the fixes

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | `mkdir: cannot create directory '/work': File exists` at agent env start (16/16) | the sandbox creates the final WORKDIR at start; the Dockerfile's `RUN mkdir /work && chown 65534:65534 /work` comes before its `WORKDIR` line | replay rewrites `mkdir <workdir>` → `mkdir -p` |
| 2 | verifier env: `pip install` / `apt-get` fail, `name resolution` (16/16) | the separate verifier is `no-network`, and hpc-sandbox replays `RUN pip install` **inside the started sandbox** | **prepared SIFs for the verifier Dockerfiles** (`scripts/opcd/build_tbs_prepared.sh`, any CPU job with network): no code fix possible |
| 3 | (found in the code, fixed before it surfaced) every agent command would fail under `su '65534'` | `user = "65534"` (a string) is passed to `su` as a name | numeric strings are uids (`getent passwd` → `nobody`) |
| 4 | agent cannot write `/work` (`mkdir results: Permission denied`) | (a) SIF extraction (`build --sandbox --fix-perms`) makes every baked file root-owned, so the baked `chown 65534 /work` is lost; (b) uploading a directory into `/work` also reset `/work` to the source dir's owner; (c) `COPY --chown` was dropped | replay baked mkdir/chown/chmod-only steps (idempotent `mkdir -p`); a dir COPY keeps an existing dst's owner and mode; `--chown` is applied to the copied entries |
| 5 | verifier: `IsolationError: Trusted path must be root-owned and immutable: /logs` (4/16; the others failed earlier) | MSL's start made `/logs` mode 1777 | `/logs` stays 755; `/logs/{agent,verifier,artifacts}` stay 1777 |
| 6 | oracle: `/solution/solve.sh: Permission denied` (126) | the PBS umask 027 is inherited by the sandboxes: harbor's `chmod +x` (which honours the umask) gives no `o+x`, and root-created files are unreadable to uid 65534 | **`umask 022` in the job script** (Docker's default). Not changed in code: see open decision 2 |
| 7 | (oracle only) solution files unreadable | our dataset copy is mode 600/700 | `STAGE_TASKS=1` copies the tasks to a private node-local dir, world-readable inside; the agent's `/work` is fine without it (fix 4c) |

Not tested here: fleet (remote) pods (`HPCSB_FLEET_SPEC`), and the external OpenHands agent running as uid 65534
(`HOME=/tmp`, the toolchain mount, the file-editor server writing as nobody). Both are the next smoke.

## 3. Measured costs (smoke5, 8 tasks × {oracle, nop}, 16 at once on one rt_HC node)

| | |
|---|---|
| Prepared SIF build | 8–19 s each (pip + apt from PyPI/Debian), 67–164 MB; 10 SIFs for 8 tasks (agent + verifier) = 1.2 GB |
| All 500 tasks | ≈ 568 SIFs ≈ 65–70 GB and ≈ 2.5 h serial (parallel builds in one job: well under 1 h). Or merge signatures (§5) |
| Agent env start (prepared SIF) | 42–43 s |
| Oracle run | 0–16 s |
| Separate verifier (env start + grade) | 3–8 s typical, 26 s and 140 s for two tasks |
| Whole trial | 45–80 s; one 199 s |

## 4. Calibration (`muse-glimmer-tbsp-s30`, 5 trials per task, from the index)

| Domain | n | mean pass@1 | tasks at 0/5 · 1/5 · 2/5 |
|---|---|---|---|
| acm | 60 | 0.077 | 45 · 7 · 8 |
| edam | 50 | 0.076 | 37 · 7 · 6 |
| gcmd | 59 | 0.027 | 53 · 4 · 2 |
| mesh | 68 | 0.085 | 49 · 9 · 10 |
| msc2020 | 76 | 0.026 | 69 · 4 · 3 |
| nasa-engineering | 73 | 0.033 | 65 · 4 · 4 |
| physh | 62 | 0.065 | 48 · 8 · 6 |
| uat | 52 | 0.058 | 40 · 9 · 3 |
| **all** | 500 | **0.054** | 406 · 52 · 42 (none at ≥ 3/5) |

Only 94 tasks have any calibration pass. Pass rates are this low for the calibration model; the student (Qwen) is
unmeasured here.

## 5. What "validate" could mean (only a final verifier exists)

The verifier re-runs the submission on data the agent never sees and returns 0/1. Options, cheapest first:

1. **No validate** (lab-v2 `no-validate` rule): the agent only has the instructions and the public files. Lessons
   then come from the final verdicts after the experiment, never during it.
2. **Capture check** (all 500): run the task's own `trusted/submission_harness.py` capture step on `/work` in the agent
   env. It says whether the submission is complete and runnable (the `nop` failure: "Missing or unsafe captured file"),
   without any truth. It leaks nothing, but it is a format check, not a score.
3. **Dev score** (88 tasks ship public dev labels, e.g. `data/dev_truth.json`; 44 ship `examples/`): run the submission
   on the public dev instances and compare against those labels in the agent env. This is a real signal, but the
   agent can compute it itself, so it adds a convenience, not information.
4. **Hidden verifier as validate:** the separate verifier on the agent's current artifacts, no-network, reward only.
   This leaks the test signal (k probes = k bits per task). Use it only on a train split, never on O1/O2 held-out tasks.

Recommendation: (1) or (2) for the student; (4) only inside the lab on training tasks, if at all.

## 6. Open decisions

1. Prepared SIFs: build all ~568 (≈ 70 GB on /groups) or merge signatures into fewer images (one per numpy major + apt
   set), which changes package versions slightly from the task's pins.
2. Umask: set `umask 022` in every rollout/eval job script (done in `oracle_job.sh`), or force it in
   `HpcSandboxEnvironment` exec (Docker parity, but it changes file modes for the running MSL lab jobs too).
3. Dataset permissions: keep the dataset at 600/700 (only the oracle needs staging) or make it group-readable.
4. Validate mode for the OPCD student (§5).

## Reproduce

```
cd ~/msl-opcd
qsub -q R9920261300 -P gai51740 -v RTYPE=rt_HC -o logs/ scripts/opcd/survey_job.sh                # survey (§1, §4)
qsub -q R9920261300 -P gai51740 -N opcd-oracle -l select=1 -l walltime=03:00:00 -j oe -o logs/ \
  -v RTYPE=rt_HC,RUN=<name>,TASKS_FILE=<file of task dirs>,PAR=16,BUILD_PREPARED=1,STAGE_TASKS=1 \
  scripts/opcd/oracle_job.sh                                                                        # §2-3
```
