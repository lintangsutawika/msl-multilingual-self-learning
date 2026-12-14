# MSL lifelong PPO on MLE tasks: progress report

Last updated 2026-11-19. Covers the full runs (14–18) and the 30-step design studies.

## Setup

- **Policy:** Qwen3.5-9B. Full-parameter PPO in MILES, with a full 9B critic. The trainer job and the rollout job are separate, and the rollout job serves the policy (SGLang) to OpenHands agents in SAIL sandboxes.
- **Training tasks:** about 100 MLE-Dojo tasks (`lllearning/mle-dojo-harbor-tasks`, private; Kaggle-sanitized copy).
- **Eval:** the 8 `mlebench-low-split` tasks, 12 h cap per trial.
  - Each checkpoint gets 32 or 64 trials.
  - **Terminal rank score:** (N+1−rank)/N of the final submission on the held-out half of the test set; an invalid submission scores 0.
  - **Early-attempt reward:** the percentile reward of episodes 1–5 (validate scores).
- **Base model (Qwen3.5-9B, 64 trials):** terminal **0.347 ± 0.025**; early-attempt reward 0.318. Other sizes:

| Base | Terminal | Early-attempt reward |
|---|---|---|
| Qwen3.5-4B | 0.257 ± 0.032 | 0.277 |
| Qwen3.6-27B | 0.288 ± 0.042 | 0.556 |

  27B makes strong early attempts but ends lower, possibly because its slower model calls allow fewer attempts within the 12 h cap. Not investigated.

## Full runs (200 steps, all episodes, checkpoint every 10)

| Run | Change | Outcome |
|---|---|---|
| 14 | baseline | Tool-call format collapse at v10–39, then recovery to about base (0.29–0.44) |
| 15 | + malformed penalty | Plain-text stops; s69+ scores 0.11–0.20 |
| 16 | 15 on Kaggle-sanitized tasks | stopped at step 51 |
| 17 | + quit penalty | Stuck loops and invalid finishes; s39+ scores 0.15–0.27 |
| 18 | + invalid-submission penalty, KL 0.05 | **First run with no collapse**; 0.20–0.38, about base |

Every collapse came from drift, not from a reward bug. Each penalty closed one failure mode, and the next one appeared.

## 30-step design studies (train on episodes 1–K, evals at v10 / v20 / v30)

Terminal score, mean over seeds. Base is 0.347; seed-to-seed uncertainty is about ±0.02–0.04.

| Design | Seeds | v10 | v20 | v30 |
|---|---|---|---|---|
| 2-ep percentile | 2 | 0.307 | 0.334 | 0.284 |
| 2-ep sota | 2 | 0.355 | 0.341 | 0.298 |
| 5-ep percentile | 5 | 0.326 | 0.328 | 0.315 |
| **5-ep sota (reference)** | 5 | 0.341 | **0.372** | 0.343 |
| 8-ep sota | 3 | 0.321 | 0.343 | 0.341 |
| 16-ep sota | 3 | 0.325 | 0.331 | 0.302 |
| 5-ep sota + length-cap penalty | 5 | 0.325 | 0.367 | 0.321 |
| 5-ep sota + malformed penalty | 5 | 0.298 | 0.307 | 0.265 |
| 5-ep sota + budget charge | 5 | 0.295 | 0.288 | 0.273 |
| 5-ep sota + TIS | 5 | — | — | 0.00–0.22 (collapses) |
| 5-ep sota + staleness 4 | 3 | 0.288 | 0.282 | 0.339 |
| 5-ep sota + KL 0.05 | 3 | 0.368* | 0.300 | 0.289 |
| **5-ep sota + critic warm-up (9 steps)** | 3 | **0.370** | 0.350 | **0.358** |
| 4B, 5-ep sota (vs 4B base 0.257) | 3 | 0.294 | 0.249 | 0.194 |

\*2 of 3 seeds.

For warm-up, v10/v20/v30 mean actor steps 11/21/31.

### What we learned

1. **Nothing significantly beats base yet.** The best results are within about +0.03 of base.
2. **Sota is the better reward.** Sota gives 1 when a validate score beats the task's running record by at least one leaderboard entry.
   - It is the only reward that lifts the early-attempt reward (+0.04 to +0.06) while holding base on the final result.
   - Percentile ends below base.
3. **A moderate horizon is best:** 5–8 episodes. 2 episodes gives too little signal, and 16 drifts.
4. **Gains peak around step 20 and fade by step 30.** The training objective itself is flat. Judge sota runs with an absolute percentile, because the sota reward curve falls by construction as the record rises.
5. **Penalties hurt or do nothing.** Length cap is neutral, malformed is worse, and the budget charge is worst (0 of 5 seeds above base).
6. **TIS is harmful at our staleness** (up to 9 steps, mean TIS weight 0.5–0.6): it amplifies drift. Keep it off.
7. **Drift control, one change at a time:**
   - Staleness 4 didn't help.
   - KL 0.05 starts well but fades the most.
   - **Critic warm-up is the only change that never fades.** Its v30 (0.358) is the best v30 so far, but it isn't significant with 3 seeds.
8. **The smaller model drifts faster:** 4B falls well below its own base by v30.
9. **Noise is large.** A 64-trial eval varies by about ±0.035, so reliable conclusions need about 5 seeds.

## Running now: longer critic warm-up (started 2026-11-18)

- `rv5s-cw20` and `rv5s-cw40`: 20 or 40 critic-only steps, then 50 actor steps.
- 3 seeds each, 3 runs at a time.
- Evals at actor steps 10/20/30/40/50, 64 trials per checkpoint.
- Logs: `~/wbq/warmup.log` (scheduler) and `~/wbq/wpool.log` (evals).

Code changes made for this study:
- `src/trainer/miles_patches/train_async.py`, bound over MILES's file: skips the actor save during critic-only steps (fixes `KeyError master_param`).
- `SPOOL_CRITIC_ONLY_STEPS`: the spool counts staleness from the first actor step. Without it, the trainer waited forever from step 10.
- **Eval pool:** `scripts/serve/eval_multi.sh` + `~/wbq/eval_pool.sh`.
  - 4 checkpoints per node, 2 GPUs each, as each checkpoint lands.
  - Evals barely load the GPUs: median 1 running request per GPU, KV cache under 15%.

**Gap:** there is no 50-step no-warm-up control yet.

**Disk-full incident (2026-11-18).** The first warm-up 20 runs (seeds 1–2) hit the full `/groups` at step 29.
- Their actor saves and HF exports failed partway.
- Seed 1's rollout server hot-swapped the partial export (self-check |Δ logprob| = 1.03, about 10× normal) and served a half-updated model.
- Both runs were restarted from scratch on 2026-11-19 00:28. The old directories are `*-diskfull-corrupt`.
- Warm-up 40 seed 1 finished before the disk filled and is clean.
- **Suggested safeguard:** the weight watcher should refuse a swap whose self-check is far above normal.

## Infrastructure notes

- **27B doesn't fit on one node** with a full 27B critic.
  - bf16 gradients and a lower token cap fix GPU memory.
  - But host RAM runs out: 16 training processes × ~120 GB ≈ 2 TB.
  - It needs 2 nodes or a smaller critic. Skipped for now.
- **hnode416 is faulty** (SGLang hangs, NCCL timeouts). Avoid it.
- **Evals now fail loudly on a missing checkpoint.** Before this fix they silently evaluated the base model.
- **`/groups` (shared by all of ABCI) hit 100% on 2026-11-18.** A checkpoint export failed partway (0-byte tokenizer files), and the trainers saw "Disk quota exceeded".

## Storage cleanup (2026-11-18)

- **Deleted:** the resumable training state (`checkpoints/`, `checkpoints_critic/`) of the 73 finished runs, about 59 TB.
  - That covers runs 11–18, rv*, every seed, penalty, TIS, single-change and 4B run.
  - Also deleted: moved-aside failed attempts (0.5 TB), i.e. the staleness-stuck warm-up runs, the 27B attempts, crashed warm-up 10 seed 1, and the TIS evals that scored the base model.
- **Kept:** every `hf/step_*` export (all checkpoints can still be evaluated or served), all eval results and all logs.
- **Lost:** finished runs can no longer be *resumed* (for example, continuing run 18 past step 199).
- Manifest: `~/wbq/cleanup_2026-11-18.manifest`. Log: `~/wbq/cleanup_2026-11-18.log`.

## Next

1. Finish the warm-up 20/40 study and score it against 5-ep sota and base.
2. Add 2 more seeds of the best warm-up setting (to reach 5), and a 50-step no-warm-up control.
3. Candidate levers:
   - a higher critic learning rate (`CRITIC_LR`);
   - LoRA, to limit drift;
   - widening the malformed-call check (closing tags without a `<tool_call>` start).
