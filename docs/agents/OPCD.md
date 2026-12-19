# OPCD track: estimator, lessons, O1 gate (CPU prep)

Status: CPU prep on `port/opcd` (from `port/external-agent`). Companion to `EXPERIENCE_AND_CREDIT.md` §5 (design) and
`OPCD_TASKS.md` (the tbs-harder-1 Harbor check). No GPU used.

| Piece | Where | Tests |
|---|---|---|
| `ContextDistill` platoon estimator (`credit: opcd`, or `src.lab_credit.opcd:ContextDistill`) | `src/lab_credit/opcd.py` | `tests/opcd/test_opcd.py` |
| Lesson builder (extractive prototype) | `scripts/opcd/build_lessons.py` | `tests/opcd/test_build_lessons.py` |

Path note: §5 of the design says `src/credit/opcd.py`; the module is in `src/lab_credit/` (MSL's credit package, no
platoon import at module level), registered by name `opcd` when platoon is importable.

## 1. Estimator

`A_t = -kl_coef (log p_student(y_t) - log p_teacher(y_t | c, x, y_<t)) [+ reward_coef (r - baseline)]` on action
tokens: platoon's `reverse_kl`, which `ContextDistill` subclasses (alignment and baselines as there), plus:

- **Splice.** `c` (separator + lessons text) is inserted at `insert`: `system_end` (before the first `<|im_end|>`;
  the row must open with `<|im_start|>system`) or `user_start` (after the first `<|im_start|>user\n`). Teacher
  sequence = spliced prompt + the row's last target. `unsplice` drops the |c| scores that predict c's tokens, so
  teacher score k lines up with target k. A row that cannot be spliced is zeroed (`credit/opcd/unspliceable_rows`).
- **Lessons.** `lessons_dir` (builder layout: `tasks/`, `domains/`, `shared.json`, `manifest.json`) or `lessons_url`
  (the experience service). `lessons_scope`: `task | domain | task_or_domain | shared`. The id is the text's content
  hash; a file whose id is not its hash, or that differs from the manifest, is refused (`lessons_id` pins one id).
  No lessons: rows zeroed, `credit/opcd/no_context`.
- **Provenance.** Every credited row gets `sample.opcd_lessons_id`; `credit_log` writes one JSON line per row at
  `settle` (task, lessons id, scope, |c|, insert point, action tokens, reverse/forward KL). The datum itself is not
  stamped by default: `loss_fn_inputs` goes to the Trainer, and our loss patch whitelists its keys; `stamp_datum`
  adds `opcd_lessons` (32 bits of the hash) for when the patch drops it.
- **Failures.** Teacher exception, HTTP error, timeout, a response of the wrong length, a token id that is not the
  one sent, a missing logprob, or a spliced row over `teacher_context_len`: `ScoringFailed` (the group alone fails
  and trains nothing). No advantage is written before all checks pass.

### 1.1 Teacher transport: SGLang direct (recommended), not `PolicyView.score`

Both send token ids, so both score the student's exact tokens: no re-rendering, no re-tokenization. They differ in
what computes the numbers:

| | `teacher: sglang` | `teacher: policy:<id>` (`PolicyView.score`) |
|---|---|---|
| Numerics | same engine kind and kernels as the student's sampler (SGLang) | whatever serves `compute_logprobs`: miles-tinker computes them with the training backend |
| `c = ∅` on base weights | reproduces the sampler's logprobs up to prefill-vs-decode numerics: a zero test (KL ≈ 0) | differs by the train/inference mismatch, a bias added to every token's advantage |
| Frozen weights | a separate base engine (not lent, `on_restart: base`) | miles-tinker serves only the latest weights: it cannot be the frozen teacher; needs a second frozen Tinker service, which does not exist here |
| Context | engine `context_length` ≥ longest student call + |c| (`teacher_context_len` refuses rows over it) | the service's limit |
| Extras | `top_logprobs_num` → the top-k cover guard; RadixCache shares `[system; c]` across a task's rows | none |

Exactness caveats, both transports:
- `c` is tokenized alone (separator + text), not jointly with the system text, so the boundary may be tokenized
  differently from a fresh render of "system + c". The teacher scores a valid but possibly non-canonical sequence;
  the effect is limited to the |c| boundary tokens, which are not targets. The student's tokens are untouched
  (`tests/opcd/test_opcd.py::test_real_template_byte_exact`, Qwen3.6 template).
- The sampler's logprobs must be temperature-1 (the teacher's are). The zero test catches a mismatch.
- Run the zero test first in O2: teacher on base weights with `c = ∅` against a step-0 student; expect mean |Δ| per
  token ≈ the sampler's run-to-run noise.

### 1.2 Guards (Inkling lessons)

The Inkling collapse came from a **top-k** reverse-KL loss (mass moved off the scored set, optimum at c = 1/e). The
sampled-token advantage here is an unbiased estimate of the full-vocabulary reverse KL, so that loophole does not
exist; its variance does, and Inkling's guard watched the trained quantity. So guards watch quantities that are not
trained:

| Guard | Option | Kind |
|---|---|---|
| forward KL, sampled estimate `E_s[r log r]`, r = p_T/p_s (log r clipped at ±20) | `max_fwd_kl`; `fwd_kl_factor` × trailing mean (default 2, Inkling's) | per group; trailing |
| student mean sampled-token logprob (Inkling: −0.55 → −1.09 before collapse) | `min_student_logprob`; `student_logprob_drop` below trailing mean (default 0.3) | per group; trailing |
| share of action tokens in the teacher's top-k | `teacher_topk`, `min_topk_cover` (SGLang only) | per group |
| too little signal per group | `min_action_tokens` (group zeroed) | per group |
| minimum batch | `min_batch_groups` ≤ `train.batch_size` | load (`check`) |
| grad clipping | `require_grad_clip`: `train.optimizer.grad_clip_norm` set | load (`check`) |
| per-token cap | `adv_clip` | always |

Trailing guards read the history of the last `guard_window` **settled** groups and change it only in `settle`
(platoon's rule), saved with `state()` / `load_state()`. A trip: `guard_action: stop` (default; the run stops before
training the group, the Trainer's last checkpoint is the rollback), `fail_group` (`ScoringFailed`), or `log`.
The student's own top-k mass (Inkling's best collapse signal) needs the sampler's `top_logprobs` from the forwarder:
not in the datum; an O2 option.

### 1.3 Config sketch

```yaml
environments:
  - label: tbs
    credit: src.lab_credit.opcd:ContextDistill
    credit_options:
      teacher: sglang
      teacher_url: http://<frozen-base-router>:30000
      teacher_context_len: 262144
      lessons_dir: /groups/gai51740/aci18914wh/msl/opcd/lessons/<build>
      lessons_scope: task_or_domain
      domain_index: /groups/gai51740/aci18914wh/msl/data/science-rl/data/tbs-harder-1.jsonl
      kl_coef: 1.0
      reward_coef: 0.0
      adv_clip: 5.0
      teacher_topk: 20
      min_topk_cover: 0.5
      min_batch_groups: 32
      credit_log: <run>/opcd_credit.jsonl
train:
  optimizer: {grad_clip_norm: 1.0}
```

## 2. Lesson builder (prototype)

`scripts/opcd/build_lessons.py --runs <run dirs> --out <dir> [--holdout-runs r2] [--domain-map jsonl] --tokenizer <hf>`.
Extractive (no LLM): per task, the best submitted records by the agent's own validation score (deduped by submission
hash and by score + tags), the worst ones and the no-submission count, tags that lead in the top vs bottom quarter, and
the untested next steps the agent wrote. Per domain: tags leading across the domain's tasks and what topped each task.

Sources are the record fields the agent wrote or saw (hypothesis, summary, conclusion, tags, validation score,
status). Never read: grade.json scores, private.json, tests. Sentence filters drop test-score / grade / answer
mentions and lab mechanics the single-agent student never sees (forks, auto-submit, record ids). The one outside fact is
the metric direction (`is_lower_better`, that key only of grade.json).

Built on `litelab2-q36-deep` (the only finished lab-v2 run: 60 trials, 20 MLE-bench lite tasks × 3 runs, 1180
records; `litelab2-9b-deep` stopped after 46 minutes with no trials):
`/groups/gai51740/aci18914wh/msl/opcd/lessons/litelab2-q36-all` (all runs) and `.../litelab2-q36-r01` (r2 held out).
Qwen3.6 tokens (budget 1200): per task 909 / 1053 / 1197 (min / median / max), uncapped 1521 / 1904 / 2304; per domain
200-830. Domains for the lite tasks: `scripts/opcd/mlebench_lite_domains.jsonl` (vision 10, text 5, tabular 4, audio 1).

Known limits: the records are about MLE-bench lite tasks, not tbs-harder-1 (no lab run exists there yet); the
extractive text keeps the agent's own phrasing, including claims it never verified; a production builder should
distill with an LLM under the same source rules and be judged by the O1 gate.

## 3. O1: the in-context gate

Question: does `c` in the system message (exactly where the teacher will see it) raise the base model's pass rate on
runs whose experience is not in `c`? If not, OPCD has nothing to distill.

**Where.** tbs-harder-1 (the OPCD student's tasks; CPU sandboxes, see `OPCD_TASKS.md`). MLE-bench lite (where lessons
exist today) needs 1 GPU per sandbox for up to 12 h per trial: out of a ≤ 2 GPU budget.

**Tasks.** Calibration (`muse-glimmer-tbsp-s30`, 5 trials per task): 406 of 500 tasks 0/5, 52 at 1/5, 42 at 2/5
(mean 5.4%; per domain acm 7.7, edam 7.6, gcmd 2.7, mesh 8.5, msc2020 2.6, nasa-engineering 3.3, physh 6.5, uat 5.8%).
Use the 94 tasks with 1-2/5 (all 8 domains; about 29% pass): 0/5 tasks would dilute any effect.
Split by `source_id` within domain into A (47 tasks) and B (47).

**Phases.**
1. **L (lessons).** Lab v2 (Qwen3.6-35B-A3B base, `deep` preset, 4 h per run to match `agent_timeout_sec`) on the 94
   tasks, 2 runs each → records → `build_lessons.py` (task scope on all 94; domain scope from A only).
   "Validate" for these tasks (only a final verifier) is the open decision in `OPCD_TASKS.md`; the lessons need some
   agent-visible score per experiment to rank by.
2. **E (eval).** Single-agent OpenHands student, base weights, 4 seeds per (task, arm):
   - A0: no `c` (94 tasks);
   - A1: task `c` (94 tasks, same tasks, fresh runs);
   - A2: domain `c` built from A, on B (47 tasks: transfer to unseen tasks).
   940 trials. The agent needs one small addition: a `lessons` option that appends `separator + c` to the system
   message (the same text and place `ContextDistill` splices).

**Gate.** Paired by task, task-cluster bootstrap. Pass if A1 − A0 ≥ +3 points **and** its 95% CI lower bound > 0
(the design's "non-overlapping CIs" between arms is unreachable at this N). With p ≈ 0.29 and 4 seeds, the CI half-width
on the paired difference is about ±6 points, so the gate passes only on a real effect of about +6 points or more;
a CI of ±3 needs about 4× the trials. A2 is reported, not gated.

**Compute (estimates; replace the trial time with E's first 50 trials).**
- Inference: 2 GPUs (one node's slice): Qwen3.6-35B-A3B bf16 (~70 GB) on 2 × TP1 SGLang engines, ~32 agents each.
- E: 940 trials × ~1.5 h median (cap 4 h) / 64 concurrent ≈ 22 h wall.
- L: 188 lab runs × 4 h, 2 experiments each, at 64 concurrent agents ≈ 24 h wall.
- Sandboxes: 64 concurrent CPU sandboxes (rt_HC / hpc-sandbox; per-task CPU and memory in `OPCD_TASKS.md`).
- Cheaper pilot first (plumbing + gross effect): 32 tasks (4 per domain), 2 seeds, A0 vs A1, about 128 trials (~4 h on
  2 GPUs). It detects only effects of about +15 points.
