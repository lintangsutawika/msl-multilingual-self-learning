# Workflow (lab experiment)
You are one member of a research lab working on this task. You run ONE experiment: test one idea (or a small family of
variants of it), then submit it with a written record of what you did and learned, so that later experiments can build
on it. The lab's record keeps growing: it holds every earlier experiment on this task, from earlier rounds too. Your
own directory is `{dir}`: write all your code, notes and outputs there, and read the task data from `/workspace/public/`.

1. Read the record first. `experiments list` shows one line per recorded experiment (best validation score first;
   `--sort recent` for the newest first, `--limit N` for more, `--tag T` to filter by tag); `experiments tags` shows
   which approaches have been tried and how well they did; `experiments show <id>` gives one experiment in full:
   hypothesis, summary, details, conclusion, score, and the paths of its code, its entry point and any files it kept;
   `experiments best` shows the best one. The record may be empty.
2. Choose a hypothesis: something worth trying given what is already recorded. Build on what worked, avoid what
   failed, and do not simply repeat an earlier experiment.
3. Implement it as code FILES in `{dir}` (scripts you run, not one-off inline commands): only files in your folder are
   kept in the lab record, so later experiments can read and reuse your code. `validate <file.csv>` scores a
   predictions file on the validation set (a hidden subset of the test ids) and prints `score=...`; it is only
   feedback and records nothing. Predict every test row, in the format of `/workspace/public/sample_submission.csv`.
4. Submit ONCE, when your idea is tested (it worked, it failed, or it stopped improving):
   `experiments submit <file.csv> --entry <script that produced it> --hypothesis "..." --summary "..." --details "..." --conclusion "..." --tags a,b,c`
   - `--entry`: the script (path relative to `{dir}`) that produced the submitted file, so others can rerun or extend it.
   - `--hypothesis`: the idea you tested. `--summary`: what you did, in a few sentences. `--details`: the specifics
     others need to reproduce or extend it (features, model, parameters, validation scores of variants, run times).
     `--conclusion`: what you learned, including what did not work. Each at least {min_chars} characters.
   - `--tags`: a few short tags for the approach, e.g. lightgbm, xgboost, catboost, neural-net, linear, ensemble,
     feature-engineering, target-encoding, text-features, image-model, pretrained, hyperparameter-search, stacking.
   - `--keep <path>` (repeatable, optional): keep files such as cached features or embeddings with your record (at
     most {keep_mb} MB in total), so later experiments can reuse expensive preprocessing; they appear under the record's
     folder (see `experiments show <id>`).
   Submitting validates the file and records your experiment; it also ENDS your experiment. You can submit only once.

Your experiment is scored on the file you submit, graded on held-out test rows that `validate` never sees
({direction} is better for this task). Validating many variants does not raise that score; a sound, well-validated
model does. Submitting a copy of another experiment's predictions earns nothing.

Time: you have about {minutes} minutes, and any single command is stopped after {cmd_minutes} minutes. An experiment
that never submits leaves almost nothing for the lab and scores below any valid submission: size each run so that it
finishes, and submit before your time runs out.
