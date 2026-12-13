# labsel: the accumulating lab with a selector — design

Status: user-approved design (2026-12-13), branch port/labsel (base: port/lite-accum 9abdee4 = accum2 trainer advantage +
continuous GPU lab eval + not-submitted nudge). Run type "labsel" = lab + selection. Internally the trainer still runs
`SPOOL_REWARD=lab_accum`; the selector is switched on by flags (`LAB_SELECTOR=1` for dispatcher/runner,
`SPOOL_LAB_SELECTOR=1` for the trainer). Everything not described here is docs/accum/DESIGN.md (records, snapshots,
validate cap, copy guard, peers/frontier advantage).

## Why
- accum trains experiments on the VALIDATION score of the file they submit (`SPOOL_LAB_REWARD_SPLIT=val`); evals then
  submit the best record by validation score. With many experiments per task, the best validation score is a biased
  pick (winner's curse, validation-tuned variants), and nothing in training rewards choosing what generalises.
- The selector is a separate, short episode whose only job is that choice, rewarded on the held-out TEST split relative
  to the best-validation pick. Experiments' own reward and advantage stay exactly accum2's.

## 1. The lab (unchanged from accum2)
One trial = one experiment (one OpenHands conversation) on one task, starting from a snapshot of the task's persistent
record (runs/<run>/records/<task>/); `validate` (cap `LAB_VALIDATE_CAP`=5) is feedback; `experiments submit` once ends
the experiment and creates its record. Scheduler (`LabScheduler`): `LAB_INFLIGHT` experiments in flight,
`LAB_PER_TASK` per active task started `LAB_TASK_GAP` apart, a task leaves the active set after `LAB_TASK_QUOTA`
experiments in a visit. Reward R(e) = option-3 percentile of the submitted file's validation score; advantage
A = (1 − α)·peer/1.1 + α·frontier (topk K=5, normalised, window = max staleness 6). Test scores are graded host-side
by every trial's verifier, stored in private.json (mode 600), never shown to agents.

Prompt fix (E2): lab_workflow.md has a `{judged_note}` placeholder (`lab_runner.JUDGED_NOTE`):
- training: "**Your experiment is judged on the validation score of the file you submit** (the score `validate`
  reports)." — true for `SPOOL_LAB_REWARD_SPLIT=val` (the labsel default);
- eval (`LAB_CONTINUOUS=1`): "**The lab's final answer is chosen from the submitted experiments and graded on held-out
  test rows no one sees** — submit the version you expect to generalize best."
`experiments submit --help` says the same per mode (config.json `continuous`). The old text ("judged only on the file
you submit, on test rows you never see") was false in training.

## 2. The selector
- A selector is a short separate episode on one task: it reads the task's record and does NOT train models. It runs in
  a normal task sandbox with the trial's own model session, on a snapshot of the record (like an experiment).
- `experiments candidates`: the top M (`LAB_SEL_TOP_M`, default 5) SUBMITTED records with a score, by validation score
  (self-reported score when LAB_VALIDATE=off), best first, ties by seq; each with id, score, tags, hypothesis, summary,
  details, conclusion and the paths of entry point / code / kept files / submission. `experiments show/list/tags` work
  as for experiments.
- `experiments nominate ID --reason TEXT`: ID must be a candidate, reason ≥ `LAB_MIN_FIELD_CHARS`; writes
  `<selector dir>/.nominated` ({id, reason, t}); the runner's watcher ends the conversation (as `.submitted` does for
  experiments). A second nomination is refused; every error says what to fix (no nomination is used up).
  In the selector's terminal (`LAB_SEL_DIR` set, no LAB_EXP/LAB_STAGE) `submit` and `validate` are refused with a
  pointer to candidates/nominate; in an experiment's terminal `nominate` is refused and candidates/nominate are not in
  `--help`.
- Prompt: src/rollout/prompts/lab_selector.md (the task's Task / Metric direction / other sections, not its Workflow or
  Rules): you choose which experiment the lab submits as its final answer, graded on held-out test rows no one has
  seen; weigh signs of generalisation — validation scheme (k-fold CV vs a single split, CV agreeing with validate),
  overfitting signals (many tuned variants, CV–validate gap, leakage), agreement with other experiments' conclusions;
  small score differences are noise. Without a nomination the lab falls back to the best validation score.
- Limits: `LAB_SEL_MAX_ITER` (25) steps, `LAB_SEL_MAX_SECONDS` (900). Fewer than 2 candidates: no selector.
- Never visible to the selector: test scores (records, snapshots and the in-sandbox archive copy carry none; private.json
  is never snapshotted; `candidates` prints only the PUBLIC record fields — unit-tested).
- Output: `<agent logs>/selection.json` = {candidates [{id, score, seq}] best first, best_val, nominee (or null),
  reason, calls, seconds, ended_by, skipped, status}.

## 3. Selector trials in training (dispatcher, src/rollout/dispatch.py)
- When a task leaves the active set after its quota of experiments in a visit (`LabScheduler.retired`, with the trial
  ids of that visit), the dispatcher queues ONE selector for it (`SelectorQueue`) and launches it as soon as all of that
  visit's experiments have finished (so they are merged into the record) and a slot is free; queued selectors go before
  new experiments. Pinned: waiting for the visit's own trials (not for "no trial of the task in flight") because a
  retired task may re-enter the active set at once (small task lists) and would otherwise never be idle.
- Skipped (logged) if the task's record holds fewer than 2 submitted, scored experiments.
- Trial id `<task>__<MMDDhhmmss>sel<n>`; `--ae LAB_MODE=selector`; the record snapshot is taken and mounted exactly as
  for experiments; its index goes to runs/<run>/sel_index/<trial>.json (NOT lab_index: it is not an experiment).
  It occupies a sandbox slot (counts against `LAB_INFLIGHT`) but not against its task's `LAB_PER_TASK`.
- When it ends, `merge_selection` stores the selection host-side in runs/<run>/selections/<trial>.json (+ task, t). It
  is not an experiment record: never merged into the record, no stub.
- The selector trial's verifier runs as usual (nothing to grade: no predictions.csv).

## 4. Selector reward (trainer, src/trainer/spool_rollout.py, `SPOOL_LAB_SELECTOR=1`)
- R_test(x) = the option-3 mapping of record x's TEST score (private.json; leaderboard percentile, or for saturated
  tasks the percentile among this run's test-split scores, as the overfitting monitor); invalid → SPOOL_LAB_NOVAL_R.
- A_sel = `SPOOL_SEL_WEIGHT` (1) × [R_test(nominee) − R_test(best-validation candidate)]; nominee = best-val → 0;
  no nomination → `SPOOL_SEL_NONOM_A` (−0.1). (`sel_advantage`, pure.)
- Trainable as soon as the selection is stored (the candidates' test scores already exist); same batches as
  experiments; staleness bounds every segment; the advantage is frozen at first training (accum_fixed.json).
  Experiments' advantages are untouched (the selector code only appends to the eligible list).
- One log line per selector: `accum sel <trial> task <task> t=<t> candidates: <id> val=… R_val=… R_test=…; … |
  nominee=… best-val=… case=agree|differ|no-nomination A=…`.
- W&B: batch/sel_count, batch/sel_A_mean, batch/sel_agree_frac (nominee == best-val, over nominating selectors),
  batch/sel_gain_mean (R_test(nominee) − R_test(best-val), over nominating selectors), batch/sel_nominated_frac. The
  accum batch metrics (R_val/R_test means, fallback, frontier) are computed over experiments only.

## 5. Eval (MLE-bench Lite, `LAB_CONTINUOUS=1`, scripts/port/eval_lite_lab.sh, `LAB_SELECTOR=1` default)
- Naming (user, 2026-12-13): the eval format formerly called "accum format" is the **lab format**:
  scripts/port/eval_lite_lab.sh (was eval_lite_accum.sh), job `evlb-<name>`, pool `msl-pool-litelab-<name>`, fleet
  `sbh-litelab-<name>`, run names e.g. `litelab-9b-base`, `litelab-q36-base`; `make_lite_tasks.py --lab-format`
  (`--accum` still accepted; variant dirs keep their `accum-` prefix so existing variants and prepared images stay
  valid). The old lab3 phase format (K then M) is LEGACY: scripts/port/eval_lite_lab_phase.sh (was eval_lite_lab.sh),
  job `evlp-<name>`, pool `msl-pool-litelabphase-<name>`, fleet `sbh-litelabphase-<name>`, `--lab-phase` (`--lab`).
- The continuous run reserves `LAB_SEL_MAX_SECONDS` and `LAB_SEL_MAX_ITER` from `LAB_TOTAL_SECONDS` /
  `LAB_TOTAL_STEPS` for experiments (`continuous_cfg`); at the end ONE selector runs over the run's own record.
- `/workspace/predictions.csv` = the nominee's submitted file; `/workspace/predictions_bestval.csv` = the
  best-validation pick (the selection's best_val). No nomination (or < 2 candidates) → both are the best-val pick.
- Task variant `make_lite_tasks.py --lab-format --selector` (name suffix `-sel`): tests/test.sh grades
  predictions_bestval.csv with the original verifier (tests/test_final.sh, unchanged; the file is swapped in as
  predictions.csv for that run and put back), then predictions.csv; grade.json gets `"bestval"` with the same fields
  (score, valid_submission, medal, above_median, thresholds, val_score). Identical files are graded once.
- scripts/port/litescore.py (= ~/wbq/lab/litescore.py): a labsel run gives two rows, `<run>` (selector's final answer)
  and `<run> [bestval]`; `--which final|bestval|both`. Never the max of the two.

## 6. Configuration (scripts/port/run_labsel.sh)
NAME=labsel1, 9B, lr 2e-6, 100 steps, batch 128, 160 in flight (fleet 10 rt_HC × 16, configs/sandboxhost/
msl-fleet-labsel1.json), pool 3 rt_HF nodes (configs/pool/msl-pool-labsel1.json), LAB_TASK_QUOTA 8, LAB_TASK_GAP 120,
LAB_VALIDATE_CAP 5, reward split val, α 0.5, topk K 5, normalised, window = max staleness 6; selector LAB_SEL_TOP_M 5,
25 steps, 900 s, SPOOL_SEL_WEIGHT 1, SPOOL_SEL_NONOM_A −0.1. W&B `9b-labsel1-lr2e-6-valreward-cap5-win6-a0.5-topk5-sel5`.
Smoke: scripts/port/run_labsel_smoke.sh (1 pool node, 1 fleet host, 2 tasks, quota 3, 2 steps).

## 7. What to measure
- sel_agree_frac (does the selector just copy the best-val pick?), sel_gain_mean over training, nomination rate.
- Eval: selector row vs [bestval] row of litescore on the same runs (paired by task/run), plus the accum metrics.
