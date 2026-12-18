# Lab format v2

Status: branch port/lab-v2 (off main c032d1a). Fixes from the analysis of why the lab format helps the 9B model but
not the 35B (~/wbq/lab/labwhy/analyze.out, 2026-12-17). One runner (src/rollout/lab_runner.py) serves evals
(`LAB_CONTINUOUS=1`, scripts/port/eval_lite_lab.sh) and training (one experiment per trial, scripts/port/run_labsel.sh);
every change works in both and is configurable. Defaults below are the runner's; both launchers set them explicitly.

| # | Change | Setting (default) |
|---|--------|-------------------|
| 1 | auto-submit of the best validated file | `LAB_AUTO_SUBMIT` (1); trainer `SPOOL_LAB_AUTO_SUBMIT_R_FACTOR` (1.0) |
| 2 | time warning + per-command deadline caps | `LAB_TIME_WARN_SECONDS` (600) |
| 3 | presets (eval launcher) | `LAB_PRESET` wide (default) / deep |
| 4 | prompt: background training, keep a validated file ready | (text) |
| 5 | isolation: PID namespace per experiment | `LAB_ISOLATE` (1) |
| 6 | watchdog + run-level guard | `LAB_EXP_GRACE_SECONDS` (300), `LAB_SEL_GRACE_SECONDS` (60), `LAB_FORCE_JOIN_SECONDS` (30), `LAB_RUN_GUARD_SECONDS` (120) |
| 7 | wider selector pool | `LAB_SEL_TOP_M` (8), `LAB_SEL_MAX_ITER` (40), `LAB_SEL_TAGSETS` (0), `LAB_SEL_FIELD_CHARS` (400) |
| 8 | `experiments fork ID`, larger `--keep` | `LAB_KEEP_MAX_MB` (runner 200; eval launcher 2000), `LAB_LOG_KEEP_MAX_MB` (eval 200, training no limit) |

## 1. Auto-submit
- Why: 63% of 35B experiments hit the 60-min cap unsubmitted (81% of experiment time); in 19/55 35B runs the best
  validation score came from such an experiment.
- `experiments validate` (and `validate` through the wrapper) logs `{t, file, score, signed, sha256, snap}` to
  `<exp>/.validations.jsonl` and keeps the exact validated bytes in `<exp>/.validated/v<n>_<name>` (hidden: never in the
  code capture). At most LAB_VALIDATE_CAP copies.
- When an experiment ends without a submit (time cap, step cap, agent stop after nudges, crash, watchdog), the runner
  calls `experiments_cli.auto_submit_record`: the best signed validation (metric direction from the lab config; ties:
  latest) whose bytes are still there (snapshot, or the file if its sha256 is unchanged) becomes a record with status
  `submitted`, `auto_submitted: true`, `auto_reason`, the signed score of those bytes, entry = the most recently modified
  script (or none), code captured as for a submit, hypothesis/conclusion empty, summary "Auto-submitted by the lab at
  the <reason> … No write-up by the experiment. Its last notes: <the agent's last 2 thoughts/messages, ≤ 800 chars>",
  details = the validation history. No validated file → the no-submission record, as before.
- `list` shows `[auto-submitted]` and the summary; `show` and `candidates` show `auto_submitted: true`.
- Graded and merged like any submission (submissions/<tag>.csv; candidates; final answer).
- Trainer: `accum_raw` sets `auto`; R is unchanged unless `SPOOL_LAB_AUTO_SUBMIT_R_FACTOR` f ≠ 1, then
  R' = NOVAL_R + f·(R − NOVAL_R) (f = 0: rewarded as no submission). Log: `accum exp … R=… auto-submitted(xR f)` and
  `auto-submitted so far: N`; W&B `batch/accum_auto_frac`.

## 2. Time warning and command caps
Mechanism: the runner wraps `TerminalExecutor.__call__` (cap_terminal), the only place every terminal command passes
through. Each experiment/selector registers its deadline under its folder name; the wrapper finds it from the
terminal's own env (`LAB_EXP` / `LAB_SEL_DIR`). No cross-thread `send_message`.
- From `t_end − LAB_TIME_WARN_SECONDS` on, every terminal result gets a note appended: first
  "[lab] About N minute(s) left in this experiment (it is stopped at its time cap). Stop training now and submit your
  best validated file: `experiments submit …`." (+ "You have no validated file yet: validate one now …", or "If you do not
  submit, the lab submits your best validated file for you, without your write-up"), then a one-line reminder.
- Caps (`command_limits`, pure): timeout = min(requested, TERMINAL_MAX_TIMEOUT, deadline − 60 s − now, and, for a
  command started before the warning, the warning time + 5 s), floor 10 s. A command reaching the cap returns as
  OpenHands' hard timeout does (the process keeps running in the pane), so the agent sees the warning in time.
- Commands without a timeout keep OpenHands' no-change behaviour (they return after ~30 s without output); if output
  never stops they are interrupted (Ctrl-C) at the same limit. Cause of the 5 hung 9B trials (litelab-9b-base, e.g.
  denoising-dirty-documents r0): an experiment ran `find … | while f="$f"; do wc -l < "$f"; done` without a timeout —
  an endless loop printing errors, so the no-change timeout never fired and the tool call never returned; `pause()` only
  acts between steps, so the experiment (and its reserved steps, which kept the run from starting new ones) blocked the
  run until harbor's 12.5 h timeout and no final answer was written.

## 3. Presets (eval_lite_lab.sh)
- `LAB_PRESET=wide` (default, = v1): 4 parallel, 60 min, 200 steps, 5 threads.
- `LAB_PRESET=deep`: 2 parallel, 150 min, 500 steps, 10 threads; the task variant's Resources text says "up to 2 run at
  the same time … 1/2 of the GPU (~70 GB) … n_jobs=10" (make_lite_tasks `--parallel 2` → variant suffix `-par2`; the
  prepared image is the same).
- Explicit LAB_PARALLEL / LAB_EXP_MAX_SECONDS / LAB_EXP_MAX_ITER / LAB_THREADS override the preset. Training
  (run_labsel.sh) keeps its settings; all LAB_* v2 settings reach the sandbox through dispatch.py LAB_AE.

## 4. Prompt
lab_workflow.md step 3 adds: "For training that takes more than a few minutes, run it in the background with
checkpoints and a log (e.g. `nohup python train.py > train.log 2>&1 &`) and poll the log instead of blocking on one long
command; always keep a validated predictions file ready." The time line ends "Submit before time runs out. If you don't
submit in time, the lab submits your best validated file for you, without your write-up." (`{lost_note}`; the v1
sentence with LAB_AUTO_SUBMIT=0). Step 1 mentions `experiments fork ID`; `--keep` says what it is for.

## 5. Isolation
- Before: the runner and all experiments' shells ran as one user in one PID namespace (training: `agent`; Lite tasks:
  root). `kill -9 -1` or killing every python killed the runner and the siblings (3/60 35B trials crashed; broad kills
  in 38/60).
- Now: LabOpenHandsSDK runs the runner as the sandbox's root (`exec_as_agent` → user root; LAB_EXP_USER = harbor's
  default user). Per experiment (and selector) the runner starts a holder
  `unshare --fork --pid --mount-proc --kill-child -- sleep infinity` (falls back to no `--mount-proc` if refused);
  every terminal shell of that experiment is started as
  `nsenter --target <pid 1> --pid --mount -- [setpriv --reuid U --regid G --init-groups env HOME= USER= LOGNAME=] nice -n 10 /bin/bash`
  (the prefix is injected through OpenHands' `process_priority_prefix`, used by the tmux, pane-pool and subprocess
  backends). All panes of an experiment share its namespace (a nohup job in one pane is visible from another).
- Effect: kill -9 -1 / pkill reach only the experiment's own processes (PID 1 of the namespace ignores them; the
  calling shell survives); the runner (root, outside), the tmux server (root) and siblings (other namespaces) are not
  visible. Killing the holder ends the namespace: done at every experiment's end (no background job outlives its
  experiment) and by the watchdog.
- Permissions are unchanged for the experiment: same user as v1, same /workspace layout (the runner chowns the
  experiment's folder to that user), sudo bridge for validate, pip, HOME.
- Probe (pods on rt_HF with the GPU hide script, and rt_HC; dojo and Lite images; ~/wbq/lab/labv2/jail_probe.*.txt):
  inside the jail `kill -9 -1` + killing python left the shell, the sibling (same uid, outside) and the runner alive;
  Ctrl-C and job control work; `setsid -c` is refused in the pod (not used).
- `LAB_ISOLATE=0`: v1 behaviour (runner as the agent user, no jail).

## 6. Watchdog
- run_experiment runs the conversation in its own thread. At the deadline: pause (from a helper thread: `pause()` takes
  the state lock). At deadline + LAB_EXP_GRACE_SECONDS (continuous: no later than the run's end): kill the jail, pause
  again, wait LAB_FORCE_JOIN_SECONDS, then abandon the conversation. The record (submitted / auto-submitted /
  no-submission) is written either way. `results[tag].watchdog` = forced | abandoned.
- Selector: same, with LAB_SEL_GRACE_SECONDS (60).
- run_continuous: experiments are planned to end by the run's end; if any is still running LAB_RUN_GUARD_SECONDS after
  it, the loop goes straight to the final selection (the selector's reserved time is never consumed). The runner exits
  with os._exit when a conversation was abandoned, so a stuck thread cannot keep the trial alive.

## 7. Selector pool
- Top 8 by validation score (was 5); `LAB_SEL_MAX_ITER` 40 (was 25: v1 9B selectors used a median 24 calls with 5
  candidates; 900 s unchanged: median 27 s). `candidates` shortens each text field to LAB_SEL_FIELD_CHARS (400) with "…"
  (`experiments show ID` prints in full).
- `LAB_SEL_TAGSETS=1` (off by default): after the top M, the best experiment of each other distinct tag set (its own
  tags, else its system tags), up to M more, marked "[best of its tag set]".

## 8. fork and --keep
- `experiments fork ID` (experiments only): copies the record's captured code and kept files into
  `<exp>/fork_<ID>/` with their original relative paths (submission excluded), via `cp --reflink=auto` (copy-on-write
  clone where the filesystem supports it, else a copy; never a hard link, so rewriting a checkpoint in place cannot
  alter the record). Prints the entry point, the record's validation score and a note to fix absolute paths. Refused a
  second time for the same ID.
- `--keep` is documented as checkpoints / cached features / out-of-fold predictions; files that are captured code (code
  extensions within the per-file cap) or the submitted file (same path or same bytes) are skipped with a message and do
  not count toward LAB_KEEP_MAX_MB. Copies use reflink where possible.
- Disk: in continuous evals a record's kept files go to the trial logs only up to LAB_LOG_KEEP_MAX_MB (200), else a
  keep_manifest.json; the full copy stays in the sandbox store (what fork reads). Every publish logs the record size,
  kept MB and the running store total.

## Comparability with v1 results
Auto-submit changes what counts as a submission (more submitted records, more candidates, fewer no-submission records,
no lost best-validation runs); the time warning, background-training line and fork change agent behaviour; deep preset
changes budgets; the selector sees 8 (not 5) candidates with shortened fields and has 40 steps; the no-timeout
interrupt and the jail end stray background jobs at an experiment's end (v1 let them run on, sharing the GPU). With
`LAB_PRESET=wide LAB_AUTO_SUBMIT=0 LAB_TIME_WARN_SECONDS=0 LAB_ISOLATE=0 LAB_SEL_TOP_M=5 LAB_SEL_MAX_ITER=25
LAB_KEEP_MAX_MB=200` the runner is v1 apart from the prompt text, the watchdog and the command caps.
