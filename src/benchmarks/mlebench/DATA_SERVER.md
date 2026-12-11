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
(validation answers), `ROOT/tasks/<level>/<comp>.tar` (the Harbor task; its `task.toml` names the two archives, with
their sha256 and unpacked size, instead of local paths; the test answers are in its `tests/`) and `ROOT/manifest.json`
(sha256 and sizes). Packing more competitions later adds them to the manifest; repacking unchanged data gives the same
archives. `pack` copies the data into archives, so ROOT needs about as much space as the data itself. ROOT is readable
by its owner only (the archives hold answers), so a web server serving it must run as that user.

`serve` requires the token (`Authorization: Bearer <token>`), serves only files under ROOT, and answers `Range`
requests (so e.g. `curl -C -` can resume; `fetch` itself simply restarts a failed download, up to three tries). Any web
server (nginx, ...) that checks the same header can serve ROOT instead. Use HTTPS (e.g. behind a reverse proxy) if the
network between the two clusters is not trusted.

## On the evaluation side

An env file, mode 600 (default `~/.config/msl/mledata.env`):

```
MLEDATA_URL=https://<data host>:<port>
MLEDATA_TOKEN=<token>
```

```bash
python -m src.benchmarks.mlebench.datasource fetch-tasks --out TASKS            # all competitions, or name some
python -m src.benchmarks.mlebench.datasource info data/<comp>/public.tar         # check: prints its sha256 and size
DATA_ENV_FILE=~/.config/msl/mledata.env AGENT=oracle src/benchmarks/mlebench/run_babel.sh TASKS/mlebench-low-split/<comp>
# sweeps: the usual agent_babel(_remote).sbatch, with DATA_ENV_FILE exported
```

`fetch-tasks` replaces a task only after the new copy has downloaded and unpacked (the old one is kept beside it as
`.<comp>.old-<time>`), so a failed fetch leaves the task as it was.

Per node, a task's public data is downloaded once into `/scratch/$USER/mlestage` (checked against the sha256 in its
`task.toml`, under the same lock and oldest-first eviction as staged copies from a shared disk) and mounted read-only. Its
validation answers go into the same user-only stage, which is never mounted; the host-side grader reads them there. The
test answers come with the task and reach the sandbox only for the final grade, as before. The token is read from the
env file only: it is on no command line and in no job config.

Each task is pinned to the archives it was packed with: if ROOT is repacked with different data, the download fails
its checksum and says to run `fetch-tasks` again, rather than evaluating against other data. A node that already holds
a task's archives runs it without contacting the server. Tasks fetched before the checksums were in `task.toml` still
work: their checksums are asked from the server.

## Testing it

`test_data_server.sh` checks every part on Babel, one PASS/FAIL line per check (about 15 min). Run it from the repo
root on a login or interactive node, with two or three small split tasks whose data is on the shared disk:

```bash
T=TASKS/mlebench-low-split
src/benchmarks/mlebench/test_data_server.sh /data/.../ds-test-1 $T/random-acts-of-pizza $T/spooky-author-identification
# SWEEP=1 also runs one short agent sweep through agent_babel_remote.sbatch (needs the remote model up)
```

It serves the tasks from that node and runs the jobs on another one, so it tests the real path between two machines:

- `pack`: ROOT owner-only; checksums in the manifest and pinned in each `task.toml`; repacking gives identical archives.
- `serve`: 401 without the right token (also for a malformed header); 404 for anything outside ROOT (`..`, encoded
  `..`, symlinks) and for partial files; Range, 416 past the end, `curl -C -` resume.
- the client: clear one-line errors (no env file, env file readable by others, wrong token, server down, unknown
  archive); a repacked archive is caught at once; a corrupted download is retried, then nothing is left behind; 8
  downloads at once; `fetch-tasks` keeps the old task if a download fails.
- the model proxy of the sweeps: adds the key, applies MAX_GEN_TOKENS, and agent_babel.sbatch moves to another port
  if another process holds its port.
- `run_babel.sh` with the oracle, on another node: scores (test and validation) identical to the same tasks read from
  the shared disk; a second run on the node downloads nothing; two concurrent runs download once; a task fetched
  before the checksums were in `task.toml` still runs; a staged task runs with the server down, an unstaged one is
  skipped; a pinned checksum the server no longer has is skipped at once; job configs mount only `public/` dirs and
  grader endpoints. The server's log confirms what was downloaded in each case.
- the token is in no file outside the test's `secrets/`.
