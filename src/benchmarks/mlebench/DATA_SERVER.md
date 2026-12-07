# MLE-bench data from a data server

For when the data lives on one machine (the **data host**) and the evaluation jobs run on another cluster: jobs download
what they need over HTTP instead of reading a shared disk. Code: `src/benchmarks/mlebench/datasource.py` (standard
library only) and `run_babel.sh` (downloads into its node-local stage).

## On the data host

Download, split and build as usual, then pack and serve:

```bash
scripts/prepare_mlebench.sh lite --data DATA                         # or medium/high with --kaggle
OUT=TASKS scripts/mlebench_tasks.sh lite --data DATA --mount-data    # validation split, leak audit, tasks
python -m src.benchmarks.mlebench.datasource pack TASKS/mlebench-low-split/* --out ROOT
(umask 077; python -c "import secrets; print(secrets.token_urlsafe(32))" > TOKEN_FILE)
python -m src.benchmarks.mlebench.datasource serve --root ROOT --port 8765 --token-file TOKEN_FILE
```

`pack` writes per competition `ROOT/data/<comp>/public.tar` (what the agent sees), `ROOT/data/<comp>/private_val.tar`
(validation answers), `ROOT/tasks/<level>/<comp>.tar` (the Harbor task; its `task.toml` names the two archives instead
of local paths; the test answers are in its `tests/`) and `ROOT/manifest.json` (sha256 and sizes). Packing more
competitions later adds them to the manifest. `pack` copies the data into archives, so ROOT needs about as much space
as the data itself.

`serve` requires the token (`Authorization: Bearer <token>`) and supports resumed downloads. Any web server (nginx,
...) that checks the same header can serve ROOT instead. Use HTTPS (e.g. behind a reverse proxy) if the network between
the two clusters is not trusted: the archives hold answers.

## On the evaluation side

An env file, mode 600 (default `~/.config/msl/mledata.env`):

```
MLEDATA_URL=https://<data host>:<port>
MLEDATA_TOKEN=<token>
```

```bash
python -m src.benchmarks.mlebench.datasource fetch-tasks --out TASKS            # all competitions, or name some
DATA_ENV_FILE=~/.config/msl/mledata.env AGENT=oracle src/benchmarks/mlebench/run_babel.sh TASKS/mlebench-low-split/<comp>
# sweeps: the usual agent_babel(_remote).sbatch, with DATA_ENV_FILE exported
```

Per node, a task's public data is downloaded once into `/scratch/$USER/mlestage` (checked against the manifest's
sha256, under the same lock and oldest-first eviction as staged copies from a shared disk) and mounted read-only. Its
validation answers go into the same user-only stage, which is never mounted; the host-side grader reads them there. The
test answers come with the task and reach the sandbox only for the final grade, as before. The token is read from the
env file only: it is on no command line and in no job config.

Tested (Dec 2026) on three lite competitions served from one Babel node to a job on another: see the report.
