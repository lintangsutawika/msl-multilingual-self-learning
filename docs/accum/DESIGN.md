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
  status. Never shown: phase, session tag, raw times, signature, private score.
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

## 2. The record accumulates per task
- One persistent record per task and run: `runs/<run>/records/<task>/` on /groups (records + code/submission copies,
  `seq` counter). A round starts from a snapshot of it (copied into the sandbox store at agent install, read-only to
  agents as now); at round end the round's new records are merged back (by the dispatcher on the client node, from the
  synced trajectory/store). Rounds of the same task running concurrently both start from the same snapshot and merge
  afterwards (seq assigned at merge).
- A round = P phases (`LAB_PHASES`, default 2) of K parallel experiments (`LAB_K`, default 4); every phase reads the
  whole accumulated record (one line per experiment).
- `experiments list [--sort score|recent] [--limit N] [--tag T ...]`, `experiments show ID`, `experiments best`,
  `experiments tags` (tag → count, best score). Default limit 20. (list sort/limit + seq stamping: done, c8af684.)

## 3. Reward and advantage
- R(e) = leaderboard percentile (option-3 own-run ranking for saturated tasks, as now) of the experiment's
  **submitted file graded on the TEST split** (Dojo `tests/private/answers.csv`, never visible to agents). Graded by the
  round's verifier (tests/test.sh, root, in the sandbox): it grades every experiment's submission saved by the runner
  (logs/agent/submissions/<tag>.csv) and writes per-experiment scores into grade.json. No submission → −0.1.
  Validation hill-climbing therefore no longer pays: only the submitted file counts, on unseen rows.
- Advantage: A(e) = R(e) − mean R(other experiments of the same phase of the same round) (leave-one-out; K ≥ 2).
  Every phase is trained, including phase 1. Batch centring off (SPOOL_LAB_ADV_CENTER=none).
- Optional frontier bonus (`SPOOL_LAB_FRONTIER_BONUS`, default 0, e.g. 0.1): + bonus if R(e) beats the best R in the
  task's record before this round.
- Novelty term: kept available (SPOOL_LAB_NOVELTY_LAMBDA) but default 0 for the first accum run (one change at a time
  relative to the new reward).
- Copy guard: a submission whose predictions equal (or whose score equals) an earlier record's → R = no-submission value.
- Training segments: unchanged (each experiment's calls, sharing its advantage).

## 4. Budget, model, evaluation
- First accum run: current CPU budget (60-min experiments, 200 calls, 10-min commands, 40 rounds in flight), 9B,
  lr 2e-6, 100 steps. 12 h / 3000-call / GPU-sandbox rounds are a later option.
- Lab-format evals (MLE-bench): empty record at start (new tasks), P phases, final = best submitted record by
  validation score; scorer unchanged otherwise.

## 5. What to measure
- Same-task within-mode trend (track.py), validations per experiment, no-submission rate, field quality (length,
  trivial share), tag diversity per task over time, record growth, R by phase index within a task's history
  (does later = better?), held-out full-suite + Lite evals at checkpoints.
- Later (pinned): retention eval on early training tasks; within-task weight-update experiment.

## Implementation notes (port/accum, 2026-12-12) — where the implementation deviates from or pins down the above
- `experiments submit` refuses (without using up the single submit) a file that does not validate, a file outside the
  experiment's own folder, missing/short fields, a missing --entry, and --keep over the cap. A successful submit writes
  `<exp>/.submitted`; the runner's watcher pauses that conversation within ~2 s (the CLI output also tells the agent to
  stop). `validate` / `experiments validate` = feedback only, logged per experiment in `<exp>/.validations.jsonl`
  (count + last score for the no-submission summary; `LAB_VALIDATE_CAP`, default 0 = off).
- Archive delivery: the dispatcher makes a hard-link snapshot (cp -al, no data copied) of `runs/<run>/records/<task>/`
  per round in `runs/<run>/record_snapshots/<trial>/` and bind-mounts it read-only at /var/lib/msl-lab/.archive-mount
  (harbor `--mounts`; hpc_sandbox_env binds user mounts also on fleet hosts, from port/fullsuite-eval). Lustre refuses
  the pod's non-root users on that mount whatever the file modes (smoke 2026-12-12: the first smoke's second rounds
  saw an empty record), so the agent install copies it as root into /var/lib/msl-lab/archive (root-owned, a+rX,
  read-only to agents). Archive files
  are never rewritten in place, so a snapshot stays fixed while concurrent rounds merge. Merge = after the round, on the
  client, under flock (src/rollout/lab_record.py); seq is assigned at merge in the round's publish order. Test-split
  scores of archived records live in `records/<task>/private.json` (never in a snapshot); the trainer reads them for the
  frontier bonus and the copy guard.
- Copy guard: "score equals" is pinned to "validation score AND test score both equal an earlier record's" (exact), or
  equal sha256 of the submitted file. A single equal validation score is common for discrete metrics (accuracy on a
  few hundred rows), so it alone would punish honest experiments. Earlier = the round's snapshot + this round's records
  with a lower publish seq.
- Frontier bonus: only when the record has at least one earlier valid test score (an empty record gives no bonus).
- Novelty: the term stays available for SPOOL_REWARD=lab only; SPOOL_REWARD=lab_accum does not apply it (default 0).
- Round's final predictions (/workspace/predictions.csv, graded by the task's own verifier as before): this round's
  submitted record with the best validation score. The accum task copies (scripts/port/make_accum_tasks.py ->
  data/mle-dojo-harbor-tasks-v2-nokaggle-accum) run the original verifier as tests/test_final.sh, then
  tests/grade_experiments.py, which adds `experiments: {tag: {score, valid, error}}` to grade.json (also
  experiments.json); verifier timeout 3600 s.
- Prompt: the {workflow} body is the user-approved text (2026-12-12) in src/rollout/prompts/lab_workflow.md; the
  `experiments` CLI documents every command and flag with examples in `--help` and its errors say what to fix.
- Lab-format MLE-bench eval (follow-up on port/fullsuite-eval): run with DISPATCH_LAB_RECORD=0 (empty record, no
  merge), LAB_PHASES/LAB_K as in training, the same runner/CLI/prompt; final = best submitted record by validation
  score (choose_final). The eval tasks' validate runs on the host (validate_host.py) and prints the same signed line,
  so `experiments submit` works unchanged; the eval scorer reads grade.json's final score as now.
