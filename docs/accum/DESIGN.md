# Accumulating lab (port/accum) — design

Status: approved direction (user, 2026-12-12); OpenHands harness. Supersedes lab3's per-round record.

## Why
- lab3 (9B, lr 5e-6) and q36-lab3 (35B LoRA, lr 5e-6) both learned to **spam `validate`** (9B: 12 → ~30 validations
  per experiment) because R = the best of all validated scores; validated quality then fell and held-out evals dropped.
- Half of all rollout compute (phase 1) was never trained on, and each round's record was discarded although each task
  is revisited ~7 times per run. The motivation is lifelong learning: knowledge should accumulate.

## 1. Experiments and records
- An experiment = one OpenHands conversation (as now: per-experiment folder, session, isolation from lab3).
- `validate FILE` = feedback only: prints a signed score on the validation split; **creates no record**. Optional
  per-experiment cap `LAB_VALIDATE_CAP` (default 0 = off once the private reward is on; 15 otherwise).
- `experiments submit FILE --hypothesis T --summary T --conclusion T --details T [--tags a,b]`, **once**, ends the
  experiment and creates its **single record**. Each text field non-empty with a minimum length (e.g. 20 chars;
  `LAB_MIN_FIELD_CHARS`). A second submit is refused.
- No submit by the time/step limit → the runner writes a minimal record (status `no-submission`, auto summary: calls,
  time, last validated score if any). Its reward is the no-submission value (SPOOL_LAB_NOVAL_R, −0.1).
- Record fields: id, seq (publish order), tags (agent + system), hypothesis, summary, details, conclusion,
  score (the submitted file's VALIDATION score, signed — the only score shown to agents), code + submission copies,
  status. Never shown: trial, record index t, raw times, signature, private (test) score.
- What a record keeps of the experiment's code (user addition, 2026-12-12):
  - ALL source files in the experiment's own folder, recursively: .py .sh .ipynb .md .txt .json .yaml .yml .toml .cfg
    .r; skipped: data/caches/outputs (any other extension: .csv .parquet .npy .pkl .pt .bin, images, ...), hidden files
    and dirs (.tmp/.cache/.records/...), __pycache__, catboost_info & co. Per-file cap 2 MB (`LAB_CODE_FILE_MAX_MB`),
    per-record cap 10 MB (`LAB_CODE_MAX_MB`), filled entry point first, then programs, notes, configs/outputs, smallest
    first; whatever was dropped is listed in the record (`code_truncated`). Stored under `<record>/code/<relative path>`.
  - Entry point: `experiments submit FILE ... --entry PATH` (required; relative to the experiment folder; must exist).
  - Small artifacts: `--keep PATH` (repeatable; files or folders in the experiment folder), at most 200 MB per record
    (`LAB_KEEP_MAX_MB`; a submit over the cap is refused with a message). Stored under `<record>/keep/<relative path>`;
    they persist in the per-task archive like the code. `experiments show ID` prints the record folder and the paths of
    the entry point, the code folder, the kept files and the submission (archive records live under
    /var/lib/msl-lab/archive/<id>/, this round's under /var/lib/msl-lab/store/<id>/).
  - The prompt (lab_workflow.md) tells agents to write code to files in their folder (only those are kept), to give
    --entry, that --keep saves reusable artifacts, and that `experiments show ID` gives the paths.
  - Storage: the dispatcher logs each task archive's size at every merge and warns above `LAB_ARCHIVE_WARN_GB` (5 GB).
- System tags from the experiment's code (libraries used: lightgbm/xgboost/catboost/sklearn/torch/…; gpu used yes/no).
  Agent tags normalized (lowercase, hyphens); suggested vocabulary in the prompt. **No reward depends on tags.**

## 2. Asynchronous lab: one experiment per trial; the record accumulates per task (user change, 2026-12-12)
- No phases and no rounds. Unit of work = ONE experiment per Harbor trial / sandbox: one OpenHands conversation with
  the same tools, isolation, prompt, submit-once and caps (60 min, 200 calls, 600-s commands).
- One persistent record per task and run: `runs/<run>/records/<task>/` on /groups (records + code/submission/kept
  copies, `seq` counter, `private.json` with test scores and t, never shown to agents). An experiment starts from a
  snapshot of it (taken when its trial is launched) and its record is merged back IMMEDIATELY when its trial ends
  (file lock; seq assigned at merge). An experiment started after another one finished sees its record.
- Record index t(e) = number of records in the task's archive when e's snapshot was taken (runs/<run>/lab_index/
  <trial>.json, record.json `t`, private.json; never shown to agents).
- Scheduler (dispatcher): `LAB_INFLIGHT` experiments in flight (default 160); when one ends another starts. Active
  tasks = ceil(LAB_INFLIGHT / LAB_PER_TASK) (default 4 per task -> 40 tasks), each with up to LAB_PER_TASK experiments
  in flight, started at least `LAB_TASK_GAP` apart (default 60 min / 4 = 15 min: staggered, never synchronized). A task
  leaves the active set after `LAB_TASK_QUOTA` experiments in a visit (default 8) and the next task of the task list
  (reshuffled each pass) takes its place, so every task is visited and revisits continue its archive.
- Sandbox: one experiment each, `LAB_CPUS` 2 / `LAB_MEMORY_MB` 16384 (rt_HC host = 32 cores / 320 GB; 16 sandboxes
  per host, 10 hosts = 160). hpc-sandbox applies no CPU limit (pods see all 192 node cores), so the runner caps thread
  pools to LAB_CPUS (OMP/MKL/OpenBLAS/NumExpr/loky/polars/rayon/torch env vars); memory is a watchdog limit. Today's
  lab3 gave 4 experiments 64 GB and ~6 cores per round sandbox: 16 GB each, about the same CPU.
- `experiments list [--sort score|recent] [--limit N] [--tag T ...]`, `experiments show ID`, `experiments best`,
  `experiments tags` (tag -> count, best score). Default limit 20. The record is just "finished experiments".

## 3. Reward and advantage
**Since port/platoon-c0 (2026-12-18) the task owns the reward (Harbor design).** The verifier
(src/rollout/accum_verifier/grade_experiments.py, in the `-accum-reward` task trees built by
scripts/port/make_accum_tasks.py) grades every submitted file on the test AND validation splits and writes, per
experiment, validity, the raw scores and the reward of each split (leaderboard percentile in the task's direction from
tests/reward.json; -0.1 invalid; 0.0 without a leaderboard) into grade.json; lab_record copies them into private.json.
The trainer's credit layer (src/lab_credit) computes advantages only (peers, frontier, alpha, normalization, freezing,
staleness, selector, copy guard, no-submission value). The own-run ranking of saturated tasks is gone: saturated tasks
are not dispatched for training (`DISPATCH_EXCLUDE_SATURATED=1`, default in run_labsel.sh / run_accum*.sh). Grades
without rewards (older trees) are skipped; replays of old runs use `SPOOL_REWARD_BACKFILL=verifier`. The text below
is the original design (its "option-3" = the verifier's percentile for non-saturated tasks).

- R(e) = leaderboard percentile (option-3 own-run ranking for saturated tasks) of the experiment's **submitted file
  graded on the TEST split** by its trial's verifier (tests/test.sh as root; grades logs/agent/submissions/exp.csv into
  grade.json "experiments"). No submission / invalid / unverified / copy -> SPOOL_LAB_NOVAL_R (−0.1). Saturated seed
  for accum: base/saturated_tasks_dojo_accum.json (the old list + the tasks lab2/lab3/q36-lab3 found saturated online,
  incl. playground-series-s3e12; 28 tasks).
- Advantage: A(e) = R(e) − mean R over e's PEERS = the same task's other FINISHED experiments with
  |t(e') − t(e)| <= W (`SPOOL_LAB_WINDOW`, 4), earlier and later starters alike. e is trainable once it has
  >= `SPOOL_LAB_MIN_PEERS` (2) peers; otherwise `SPOOL_LAB_PEER_TIMEOUT` (3 h) after it finished, against the task's
  running mean R over its last 8 other finished experiments (case "fallback"; none -> 0, "fallback-empty"). The spool
  logs each experiment once: task, t, R, test score or reason, case, peers' t, A, and the running case counts;
  batch/accum_fallback_frac goes to W&B. An experiment's advantage is frozen when its first segment is trained
  (runs/<run>/accum_fixed.json, survives trainer restarts). Weight staleness still bounds every segment. Every
  experiment is trainable. No batch centring (SPOOL_LAB_ADV_CENTER none).
- Optional frontier bonus (`SPOOL_LAB_FRONTIER_BONUS`, default 0): + bonus if R(e) beats the best R in e's snapshot.
- Novelty: not applied by SPOOL_REWARD=lab_accum (kept for SPOOL_REWARD=lab).
- Copy guard (submission level): sha256 equal to a record in e's snapshot, or validation AND test score both equal to
  one -> no-submission value.
- Training segments: unchanged (the experiment's calls, sharing its advantage).

## 3b. Options (user, 2026-12-12)
- `SPOOL_LAB_REWARD_SPLIT=test|val` (default test): R from the submitted file's TEST-split score, or from its signed
  VALIDATION score recorded at submit; same option-3 mapping; the spool logs the split per experiment (`test=` /
  `val=`).
- `LAB_VALIDATE=on|off` (default on), passed into the sandbox. off: the validation oracle is removed at install
  (validate, validate.orig, validate-root, the sudo rule, /workspace/validate.py, as the Lite eval does);
  `experiments validate` says it is unavailable; the prompt is src/rollout/prompts/lab_workflow_noval.md and the
  task's rules lines about `validate` are dropped (no mention of validate in any of the 113 tasks' prompts); agents
  build their own validation split and `experiments submit` requires `--self-score X` (stored as `self_score`, shown
  as "self-reported, unverified"); no validation score is recorded (format/row checks still apply). Copy guard when
  off: sha256 identity or equal test score. Smoke finding (LAB_VALIDATE=off, titanic): the equal-test-score rule flagged 2 of
  15 experiments whose predictions differed from the earlier record in 22 and 35 of 323 rows (accuracy on a few
  hundred rows ties often), i.e. false positives; consider sha256-only (or a prediction-similarity threshold) for off. SPOOL_LAB_REWARD_SPLIT=val with LAB_VALIDATE=off is refused (launcher and
  spool import).
- Test scores are never visible to agents, in any mode: they exist only in grade.json (written by the verifier after
  the agent has ended), runs/<run>/records/<task>/private.json (mode 600, never snapshotted) and the trainer's logs.
  Records, snapshots, the in-sandbox archive copy and list/show/best/tags output carry no test score (unit-tested).
- The prompt's Compute rule states the experiment's own sandbox (LAB_CPUS / LAB_MEMORY_MB), not the task's 4 CPUs /
  16 GB.

## 3c. accum1 configuration (user, 2026-12-12) and the overfitting monitor
- accum1 defaults (scripts/port/run_accum.sh): LAB_VALIDATE=on, SPOOL_LAB_REWARD_SPLIT=val, LAB_VALIDATE_CAP=5 (the
  6th `validate` is refused with a message stating the cap and that `experiments submit` is still available; the
  prompt says "You can validate at most 5 times — choose what to check.").
- Every submission is still graded on the TEST split host-side (verifier) and logged, never shown to agents: the
  spool's per-experiment line carries `monitor: val=… test=… R(val)=… R(test)=…`, and W&B gets batch/accum_R_val_mean,
  batch/accum_R_test_mean, batch/accum_val_test_gap (mean R(val) − R(test) over experiments with both scores),
  batch/accum_fallback_frac, batch/accum_reward_split_val. Saturated tasks rank each split against this run's history
  of that split.

## 4. Budget, model, evaluation
- First accum run: 60-min experiments, 200 calls, 10-min commands, 160 experiments in flight (10 CPU hosts x 16), 9B,
  lr 2e-6, batch 128, 100 steps (scripts/port/run_accum.sh). 12 h / 3000-call / GPU-sandbox experiments are a later
  option.
- Lab-format evals (MLE-bench): empty record at start (DISPATCH_LAB_RECORD=0) or an eval-time archive; final = the
  experiment's submitted file; scorer unchanged otherwise.

## 5. What to measure
- Same-task within-mode trend (track.py), validations per experiment, no-submission rate, field quality (length,
  trivial share), tag diversity per task over time, record growth, R by record index t within a task
  (does later = better?), held-out full-suite + Lite evals at checkpoints.
- Later (pinned): retention eval on early training tasks; within-task weight-update experiment.

## Implementation notes (port/accum, 2026-12-12) — where the implementation deviates from or pins down the above
- `experiments submit` refuses (without using up the single submit) a file that does not validate, a file outside the
  experiment's own folder, fewer rows than sample_submission.csv, missing/short fields, a missing --entry, and --keep
  over the cap; errors say what to fix and `--help` documents every command and flag with examples. A successful submit
  writes `<exp>/.submitted`; the runner's watcher pauses the conversation within ~2 s. `validate` /
  `experiments validate` = feedback only, logged in `<exp>/.validations.jsonl` (`LAB_VALIDATE_CAP`, default 0 = off).
- Archive delivery: the dispatcher makes a hard-link snapshot (cp -al, no data copied) of `runs/<run>/records/<task>/`
  per trial in `runs/<run>/record_snapshots/<trial>/` and bind-mounts it read-only at /var/lib/msl-lab/.archive-mount
  (harbor `--mounts`; hpc_sandbox_env binds user mounts also on fleet hosts, from port/fullsuite-eval). Lustre refuses
  the pod's non-root users on that mount whatever the file modes (first smoke: second rounds saw an empty record), so
  the agent install copies it as root into /var/lib/msl-lab/archive (root-owned, a+rX, read-only to agents). Archive
  files are never rewritten in place, so a snapshot stays fixed while other experiments of the task merge.
- Merge (src/rollout/lab_record.py) runs on the client as soon as a trial ends, also for trials stopped by SIGTERM:
  whatever record came back is merged; a trial that made model calls but left no record gets a stub `no-submission`
  record; snapshots are removed.
- Copy guard: "score equals" is pinned to "validation score AND test score both equal" (exact), or equal sha256. A
  single equal validation score is common for discrete metrics (three different titanic models scored 0.818 in the
  smoke), so it alone would punish honest experiments.
- Final predictions of a trial (/workspace/predictions.csv, graded by the task's own verifier as before): the
  experiment's submitted file. The accum task copies (scripts/port/make_accum_tasks.py ->
  data/mle-dojo-harbor-tasks-v2-nokaggle-accum) run the original verifier as tests/test_final.sh, then
  tests/grade_experiments.py (grade.json "experiments", also experiments.json); verifier timeout 3600 s.
- Prompt: the {workflow} body is the user-approved text (2026-12-12) in src/rollout/prompts/lab_workflow.md.
- Lab-format MLE-bench eval (follow-up on port/fullsuite-eval): bring this branch's src/rollout (runner, CLI, prompt,
  install, dispatcher scheduler); DISPATCH_LAB_RECORD=0 for an empty record (or keep the record for an eval-time lab);
  the eval tasks' validate runs on the host (validate_host.py) and prints the same signed line, so `experiments submit`
  should work unchanged (untested); the eval scorer reads grade.json's final score as now.
