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
