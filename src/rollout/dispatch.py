"""Rollout dispatcher: run real MLE-Bench trials against this rollout job's relay.

Each trial is one `harbor run` of the openhands-sdk agent (with a history condenser,
src/rollout/openhands_agent.py) in a SAIL sandbox,
with the agent's LLM pointed at the relay *session* URL for that trial:

    LLM_BASE_URL = <relay>/sessions/<trial>/v1

so the rollout job's forwarder files every call of the trial under spool/<trial>.jsonl.
The relay URL/secret come from the rollout job's endpoint.env (fresh per rollout job).

Runs the task list round-robin (--rounds passes, 0 = forever; --shuffle reorders each pass) with
bounded concurrency. New trials are held while the relay is down (its /health fails or reports no
bridge), and resume when it is back. A run of trials that all end within --fast-fail-secs of launch
(e.g. SAIL refusing sandboxes: on 2026-11-09 an exhausted credit balance failed 6065 trials in 7h
while the trainer kept stepping on the few long trials still alive) pauses new trials for
--fast-fail-pause seconds, then probes again. Later: take tasks from the
task_queue/ the trainer writes, and honor dispatch_ctl.json (pause / max in flight).

    python src/rollout/dispatch.py --run-dir <MSL_STORE>/rollout --tasks aerial-cactus-identification

Stopping: SIGTERM (scripts/rollout.sh's cleanup, qdel) starts no new trials, passes SIGTERM to every running trial
(`timeout` relays it to harbor, which stops the trial's sandbox) and exits once they are gone or after
DISPATCH_STOP_GRACE seconds (default 60). A file <run-dir>/STOP drains instead: no new trials, the running ones finish.

Env (service port, docs/port/README.md): MSL_VENV (python env whose bin/harbor runs the trials; default <repo>/.venv),
DISPATCH_HARBOR (the harbor executable itself, e.g. a fake one for load tests), MSL_DOTENV (the .env with the verifier
keys; default <repo>/.env), DISPATCH_LAUNCH_BATCH (at most this many launches per tick, 0 = no limit: a burst of
hundreds of harbor starts at once is CPU-bound on the client node), DISPATCH_TICK (seconds per loop, default 15),
DISPATCH_STATUS_SECS (a status line every this many seconds, default 300).
"""
import argparse
import hashlib
import json
import os
import random
import urllib.request
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # python < 3.11
    tomllib = None

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))  # src.rollout.lab_record
VENV = Path(os.environ.get("MSL_VENV") or REPO / ".venv")
HARBOR = os.environ.get("DISPATCH_HARBOR") or str(VENV / "bin" / "harbor")
DOTENV = Path(os.environ.get("MSL_DOTENV") or REPO / ".env")


def read_env(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def log(msg: str) -> None:
    print(f"[dispatch {datetime.now():%H:%M:%S}] {msg}", flush=True)


def relay_ok(ep: dict) -> bool:
    """True if the relay answers /health with the node's bridge connected. When Modal
    recycles the relay container and cannot reschedule it, every LLM call times out and
    a trial started then just burns a sandbox and fails."""
    try:
        with urllib.request.urlopen(f"{ep['RELAY_URL'].rstrip('/')}/health", timeout=20) as r:
            return bool(json.loads(r.read()).get("bridge_connected"))
    except Exception:
        return False


_VAL_STATE: dict[str, tuple[int, set, int]] = {}  # spool file -> (bytes read, raw scores seen, fresh results)


def fresh_validates(spool: Path) -> int:
    """Fresh validate results recorded for a trial so far (a score shown again is not a new result)."""
    offset, seen, n = _VAL_STATE.get(str(spool), (0, set(), 0))
    try:
        size = spool.stat().st_size
    except OSError:
        return n
    if size > offset:
        with open(spool, "rb") as fh:
            fh.seek(offset)
            chunk = fh.read()
        end = chunk.rfind(b"\n") + 1
        for line in chunk[:end].splitlines():
            if b"observed_validate_scores" not in line or b'"observed_validate_scores": []' in line:
                continue
            try:
                raw = json.loads(line).get("observed_validate_scores") or []
            except Exception:
                continue
            if raw and not all(x in seen for x in raw):
                seen.update(raw)
                n += 1
        _VAL_STATE[str(spool)] = (offset + end, seen, n)
    return n


LAB = os.environ.get("DISPATCH_LAB") == "1"  # one trial = one task's lab round (src/rollout/lab_runner.py)
# Asynchronous accumulating lab (docs/accum/DESIGN.md): one trial = one experiment. Each task keeps a persistent
# record, runs/<run>/records/<task>/ (src/rollout/lab_record.py); an experiment starts from a snapshot of it (its record
# index t = the snapshot's record count, kept in runs/<run>/lab_index/<trial>.json) and its record is merged back as
# soon as its trial ends. DISPATCH_LAB_RECORD=0 turns the record off (every experiment starts from an empty record,
# e.g. evals). Scheduling (LabScheduler): LAB_INFLIGHT (= --max-concurrent) experiments in flight, ~LAB_PER_TASK per
# active task, started at least LAB_TASK_GAP seconds apart per task; a task leaves the active set after LAB_TASK_QUOTA
# experiments and the next task of the shuffled list takes its place.
LAB_RECORD = LAB and os.environ.get("DISPATCH_LAB_RECORD", "1") == "1"
LAB_AE = ("LAB_EXP_MAX_ITER", "LAB_CPUS", "LAB_MEMORY_MB", "LAB_VALIDATE", "LAB_EXP_MAX_SECONDS", "LAB_DIR_CODE_LEN", "LAB_MIN_FIELD_CHARS",
          "LAB_VALIDATE_CAP", "LAB_KEEP_MAX_MB", "LAB_CODE_MAX_MB", "LAB_CODE_FILE_MAX_MB", "LAB_SUBMISSION_MAX_MB",
          "LAB_FINAL", "LAB_WORKFLOW", "LAB_CONTINUOUS", "LAB_PARALLEL", "LAB_TOTAL_SECONDS", "LAB_TOTAL_STEPS",
          "LAB_MIN_START_SECONDS", "LAB_MIN_START_STEPS", "LAB_THREADS", "LAB_START_STAGGER",
          "LAB_NUDGES", "LAB_NUDGE_MIN_SECONDS", "LAB_NUDGE_MIN_STEPS")
# DISPATCH_LAB_SCHED=0: plain task x rounds order (evals: one trial per task run) instead of the LabScheduler.
LAB_SCHED = LAB and os.environ.get("DISPATCH_LAB_SCHED", "1") == "1"


def lab_lower(task: str) -> bool:
    """Metric direction for the lab's `experiments` ranking, from LAB_DIRECTIONS (the trainer's METRIC_DIRECTIONS)."""
    try:
        return json.load(open(os.environ["LAB_DIRECTIONS"])).get(task) == "lower"
    except Exception:
        return False


HPCSB = os.environ.get("SANDBOX") == "hpcsb"  # trials in hpc-sandbox pods (this node, or a fleet) instead of SAIL
HPCSB_ENV = "src.sandbox.hpc_sandbox_env:HpcSandboxEnvironment"
MSL_IMAGES = "/groups/gai51740/aci18914wh/msl/hpc-sandbox-images"


# Mounted-data tasks (MLE-bench split suite, built with --mount-data; scripts/port/make_lab_tasks.py): task.toml
# [metadata] public_data is bind-mounted read-only at /workspace/public (on the shared /groups, so also on fleet hosts),
# and `validate` grades on THIS node: one validate_host.py per trial (the validation answers and the score key never
# enter the sandbox), behind a unix socket (src.sandbox.uds_forward) that the pod reaches as upstream http://val:8080;
# the pod's /etc/msl-validate/endpoint is copied in with the fleet route (HPCSB_UPLOAD_REWRITTEN). As in
# scripts/port/oracle_suite.sh. MSL_GRADER_PY / MSL_VALIDATE_HOST: the grader env (the image's MLE-bench revision).
GRADER_PY = os.environ.get("MSL_GRADER_PY") or str(Path.home() / "msl-mlebench/src/benchmarks/mlebench/prepare/.venv/bin/python")
VALIDATE_HOST = os.environ.get("MSL_VALIDATE_HOST") or str(Path.home() / "msl-mlebench/src/benchmarks/mlebench/validate_host.py")
HELPERS: dict[str, list[subprocess.Popen]] = {}  # trial -> its host grader + socket forwarder


def task_meta(tdir: Path) -> dict:
    if tomllib is None:
        return {}
    try:
        return tomllib.loads((tdir / "task.toml").read_text()).get("metadata") or {}
    except (OSError, ValueError):
        return {}


def mounted_data(tdir: Path) -> str | None:
    pub = task_meta(tdir).get("public_data")
    return pub if pub and Path(pub).is_dir() else None


def stop_helpers(trial: str) -> None:
    for h in HELPERS.pop(trial, []):
        if h.poll() is None:
            h.terminate()
            try:
                h.wait(5)
            except subprocess.TimeoutExpired:
                h.kill()


def host_grader(task: str, trial: str, tdir: Path, meta: dict, run_dir: Path, sock_dir: Path) -> tuple[str, str]:
    """Start the trial's validate grader on this node; return (HPCSB_UPSTREAMS entry, HPCSB_UPLOAD_REWRITTEN entry)."""
    comp = meta.get("competition_id") or task
    ep = run_dir / ".endpoints" / trial
    (ep / "host").mkdir(parents=True, exist_ok=True)
    (ep / "pod").mkdir(parents=True, exist_ok=True)
    for d in (run_dir / ".endpoints", ep, ep / "host", ep / "pod"):
        d.chmod(0o700)
    (ep / "host" / "endpoint").unlink(missing_ok=True)
    vdir = run_dir / "validate"
    vdir.mkdir(exist_ok=True)
    procs = HELPERS.setdefault(trial, [])
    procs.append(subprocess.Popen(
        [GRADER_PY, VALIDATE_HOST, "--competition", comp, "--answers", meta["val_answers"],
         "--key", str(tdir / "environment" / "score_key"), "--endpoint-dir", str(ep / "host"),
         "--log", str(vdir / f"{trial}.jsonl")],
        stdout=open(vdir / f"{trial}.server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True))
    deadline = time.time() + 180
    while not (ep / "host" / "endpoint").is_file():
        if procs[0].poll() is not None or time.time() > deadline:
            raise RuntimeError(f"host grader for {trial} did not start (see {vdir}/{trial}.server.log)")
        time.sleep(0.5)
    url, token = (ep / "host" / "endpoint").read_text().split()
    port = url.rsplit(":", 1)[1].split("/")[0]
    # short path: the fleet relay appends to it (AF_UNIX 108-byte limit)
    sock = sock_dir / f"v{hashlib.md5(trial.encode()).hexdigest()[:10]}.sock"
    sock.unlink(missing_ok=True)
    procs.append(subprocess.Popen([sys.executable, "-m", "src.sandbox.uds_forward", str(sock), f"127.0.0.1:{port}"],
                                  cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)},
                                  stdout=open(vdir / f"{trial}.fwd.log", "w"), stderr=subprocess.STDOUT,
                                  start_new_session=True))
    deadline = time.time() + 30
    while not sock.exists():
        if procs[1].poll() is not None or time.time() > deadline:
            raise RuntimeError(f"validate socket for {trial} did not come up (see {vdir}/{trial}.fwd.log)")
        time.sleep(0.2)
    old = os.umask(0o077)
    try:
        (ep / "pod" / "endpoint").write_text(f"http://val:8080/ {token}\n")
    finally:
        os.umask(old)
    return f"val={sock}@8080", f"{ep / 'pod' / 'endpoint'}:/etc/msl-validate/endpoint"


def launch(task: str, trial: str, ep: dict, a, logs: Path) -> subprocess.Popen:
    # SAIL: the agent calls the public Modal relay. hpc-sandbox: the pod reaches the local forwarder as the upstream
    # "llm" (HPCSB_UPSTREAMS = llm=<unix socket>@<port>), so AGENT_URL is http://llm:<port>.
    base = f"{(ep['AGENT_URL'] if HPCSB else ep['RELAY_URL']).rstrip('/')}/sessions/{trial}/v1"
    env = dict(os.environ)
    if HPCSB:
        env["HPCSB_UPSTREAMS"] = ep["HPCSB_UPSTREAMS"]
        env.setdefault("HPCSB_PREPARED_DIR", f"{MSL_IMAGES}/prepared")   # scripts/hpcsb/build_prepared.py
        env.setdefault("HPC_SANDBOX_IMAGE_CACHE", f"{MSL_IMAGES}/cache")
        # HPCSB_FLEET_SPEC (inherited): pods on a sandbox-host fleet (docs/port/sandbox-fleet.md); the start cap is then
        # this node's share of setup work only (each host caps its own pod starts), so allow more at once.
        env.setdefault("HPCSB_MAX_STARTING", "32" if env.get("HPCSB_FLEET_SPEC") else "8")
    # Task verifiers need KAGGLE_USERNAME/KAGGLE_KEY and SAIL_API_KEY; take them from the
    # repo .env (never printed). Values already in the environment win.
    for k, v in read_env(DOTENV).items():
        env.setdefault(k, v)
    env["SAIL_API_KEY"] = env.get("SAIL_API_KEY") or env.get("SAIL_KEY", "")
    env["PYTHONPATH"] = f"{REPO}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO)  # -a src.rollout...
    tdir = REPO / a.tasks_dir / task
    pub = mounted_data(tdir)
    mlist = []
    if pub:
        mlist.append({"type": "bind", "source": pub, "target": "/workspace/public", "read_only": True})
        meta = task_meta(tdir)
        if meta.get("val_answers"):
            up, upl = host_grader(task, trial, tdir, meta, a.run_dir, a.sock_dir)
            env["HPCSB_UPSTREAMS"] = ";".join(x for x in (env.get("HPCSB_UPSTREAMS"), up) if x)
            env["HPCSB_UPLOAD_REWRITTEN"] = ";".join(x for x in (env.get("HPCSB_UPLOAD_REWRITTEN"), upl) if x)
    if LAB_RECORD:
        from src.rollout.lab_record import snapshot
        snap = a.run_dir / "record_snapshots" / trial
        n = snapshot(a.run_dir / "records" / task, snap)
        mlist.append({"type": "bind", "source": str(snap), "target": "/var/lib/msl-lab/.archive-mount", "read_only": True})
        idx = a.run_dir / "lab_index"
        idx.mkdir(exist_ok=True)
        (idx / f"{trial}.json").write_text(json.dumps({"task": task, "t": n, "started": round(time.time(), 1),
                                                       "snapshot": sorted(p.name for p in snap.iterdir())}))
        log(f"{trial}: record snapshot t={n}")
    mounts = ["--mounts", json.dumps(mlist)] if mlist else []
    cmd = [
        HARBOR, "run",
        "-p", str(REPO / a.tasks_dir / task),
        "-a", ("src.rollout.openhands_agent:LabOpenHandsSDK" if LAB else a.agent), "-m", f"litellm_proxy/{a.model}",
        *([x for k in LAB_AE if os.environ.get(k) for x in ("--ae", f"{k}={os.environ[k]}")] if LAB else []),
        # One experiment per sandbox: LAB_MEMORY_MB (memory watchdog) and LAB_CPUS (reported CPU count; hpc-sandbox
        # applies no CPU limit, the runner caps thread pools to it instead).
        *(["--ae", f"LAB_LOWER_IS_BETTER={int(lab_lower(task))}",
           "--override-memory-mb", str(int(os.environ.get("LAB_MEMORY_MB", "16384")))] if LAB else []),
        *(["--override-cpus", os.environ["LAB_CPUS"]] if LAB and os.environ.get("LAB_CPUS") else []),
        "-e", HPCSB_ENV if HPCSB else "sail.harbor:SailboxEnvironment",
        "-n", "1",
        "--ae", f"LLM_API_KEY={ep['RELAY_SECRET']}",
        "--ae", f"LLM_BASE_URL={base}",
        "--ae", f"LLM_MODEL=litellm_proxy/{a.model}",
        "--ae", f"MAX_ITERATIONS={a.max_iterations}",
        # DISPATCH_AGENT_ENV=K1,K2: pass these dispatcher env vars to the in-sandbox agent (e.g. LITE_AUTO_CONTINUE)
        *[x for k in os.environ.get("DISPATCH_AGENT_ENV", "").split(",") if k and k in os.environ
          for x in ("--ae", f"{k}={os.environ[k]}")],
        *(["--ae", f"CONDENSER_MAX_EVENTS={a.condenser_max_events}"] if a.condenser_max_events else []),
        *(["--ae", f"TERMINAL_MAX_TIMEOUT={a.terminal_max_timeout}"] if a.terminal_max_timeout else []),
        *(["--ae", f"LLM_TIMEOUT={a.llm_timeout}"] if a.llm_timeout else []),
        *(["--agent-timeout-multiplier", str(a.agent_timeout_multiplier)] if a.agent_timeout_multiplier else []),
        # DISPATCH_ENV_BUILD_MULT: harbor waits this x the task's environment start timeout (600 s) for a sandbox, e.g.
        # while fleet hosts are still queued, instead of failing the trial (lost runs in lite-accum1-s80).
        *(["--environment-build-timeout-multiplier", os.environ["DISPATCH_ENV_BUILD_MULT"]]
          if os.environ.get("DISPATCH_ENV_BUILD_MULT") else []),
        *mounts,
        "--job-name", trial,
        "-o", str(a.jobs_dir), "-y",
    ]
    out = open(logs / f"{trial}.log", "w")
    log(f"start {trial} (task {task}) -> {base}")
    return subprocess.Popen(["timeout", str(a.trial_timeout), *cmd], cwd=REPO, env=env,
                            stdout=out, stderr=subprocess.STDOUT)


def merge_record(trial: str, a):
    """Merge a finished experiment's record into its task's archive at once (a stub no-submission record if it made
    model calls but left none); drop its snapshot (in the background; returns that Future)."""
    from src.rollout.lab_record import merge
    task = trial.split("__")[0]
    try:
        idx = json.loads((a.run_dir / "lab_index" / f"{trial}.json").read_text())
    except Exception:
        idx = {}
    spool = Path(read_env(a.run_dir / "endpoint.env").get("SPOOL_DIR") or a.run_dir / "spool") / f"{trial}.jsonl"
    made_calls = spool.is_file() and spool.stat().st_size > 0
    try:
        merge(a.run_dir / "records" / task, a.jobs_dir / trial, trial, log=log, t=idx.get("t"), stub=made_calls)
    except Exception as e:  # a failed merge loses one experiment's record, never the dispatcher
        log(f"record merge {trial} FAILED: {type(e).__name__}: {e}")
    return _CLEANUP.submit(shutil.rmtree, a.run_dir / "record_snapshots" / trial, ignore_errors=True)


# The main loop is serial, and with LAB_RECORD each launch hard-links the task's whole archive into a snapshot (cp -al)
# and each finished trial deletes its snapshot, both on Lustre and both growing with the archive. In accum1 (~150
# records per task after 12 h) that was ~2.7 s per launch + ~2.6 s per delete, ~75% of the loop: launches fell behind
# and experiments in flight dropped from ~155 to ~70-90 of 160. So the deletes run in the background (nothing waits
# for them) and the launches of one batch run concurrently (DISPATCH_LAUNCH_THREADS, default 8; 1 = one by one).
_CLEANUP = ThreadPoolExecutor(max_workers=2, thread_name_prefix="snapshot-rm")
LAUNCH_THREADS = max(1, int(os.environ.get("DISPATCH_LAUNCH_THREADS", "8") or 1))


class LabScheduler:
    """Which task the next experiment runs on. Keeps ceil(inflight / per_task) tasks active, each with up to per_task
    experiments in flight, started at least `gap` seconds apart (staggered: the experiments of a task never start
    together, so they see different records). A task leaves the active set once `quota` experiments were started in
    this visit; the next task of the (reshuffled each pass) task list takes its place, so every task is visited and
    revisits continue its archive."""

    def __init__(self, tasks, inflight, per_task, quota, gap, rng=random):
        self.tasks, self.per_task, self.quota, self.gap, self.rng = list(tasks), per_task, quota, gap, rng
        self.n_active = max(1, min(len(self.tasks), -(-inflight // max(1, per_task))))
        self.order: list[str] = []
        self.active: dict[str, dict] = {}

    def _next_task(self):
        for _ in range(2 * len(self.tasks) + 1):
            if not self.order:
                self.order = self.rng.sample(self.tasks, len(self.tasks))
            t = self.order.pop(0)
            if t not in self.active:
                return t
        return None

    def pick(self, inflight_by_task: dict, now: float):
        for t in [t for t, v in self.active.items() if v["started"] >= self.quota]:
            del self.active[t]
        while len(self.active) < self.n_active:
            t = self._next_task()
            if t is None:
                break
            self.active[t] = {"started": 0, "last": float("-inf")}
        cands = [t for t, v in self.active.items()
                 if inflight_by_task.get(t, 0) < self.per_task and now - v["last"] >= self.gap]
        if not cands:
            return None
        t = min(cands, key=lambda x: (inflight_by_task.get(x, 0), self.active[x]["last"]))
        self.active[t]["started"] += 1
        self.active[t]["last"] = now
        return t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="the rollout job run dir (has endpoint.env)")
    ap.add_argument("--tasks", required=True, help='comma-separated task dirs under --tasks-dir, or "all"')
    ap.add_argument("--tasks-dir", default="harbor_tasks/mlebench-low")
    ap.add_argument("--model", default="qwen3.5-9B")
    ap.add_argument("--agent", default="src.rollout.openhands_agent:CondensingOpenHandsSDK",
                    help="harbor agent name or import path (stock: openhands-sdk)")
    ap.add_argument("--condenser-max-events", type=int, default=120,
                    help="summarize history past this many events (0 = never; needs the condensing agent)")
    ap.add_argument("--terminal-max-timeout", type=int, default=1800,
                    help="cap on how long one terminal action may block, seconds (0 = no cap; needs the condensing agent)")
    ap.add_argument("--max-concurrent", type=int, default=2)
    ap.add_argument("--max-iterations", type=int, default=200)
    ap.add_argument("--trial-timeout", type=int, default=14400,
                    help="outer kill of the whole harbor run, seconds (keep above the agent timeout + setup + verifier)")
    ap.add_argument("--agent-timeout-multiplier", type=float, default=0,
                    help="harbor multiplier on the task's [agent] timeout_sec (0 = harbor default 1; 4h tasks x3 = 12h)")
    ap.add_argument("--llm-timeout", type=int, default=0,
                    help="agent-side timeout of one model call, seconds (0 = the agent default, 60)")
    ap.add_argument("--shuffle", action="store_true", help="shuffle the task order on every pass")
    ap.add_argument("--seed", type=int, default=None, help="seed the task shuffle (default: unseeded)")
    ap.add_argument("--fast-fail-secs", type=int, default=120,
                    help="a trial ending this soon after launch counts as a launch failure")
    ap.add_argument("--fast-fail-run", type=int, default=8,
                    help="pause after this many launch failures in a row (0 = never)")
    ap.add_argument("--fast-fail-pause", type=int, default=600, help="seconds to hold new trials after such a run")
    ap.add_argument("--rounds", type=int, default=1, help="passes over the task list (0 = forever)")
    ap.add_argument("--stop-after-validates", type=int, default=0,
                    help="K > 0: stop a trial (SIGTERM, which harbor turns into a clean shutdown of its sandbox) once "
                         "its spool shows K fresh validate results. For runs that train only on episodes 1..K "
                         "(SPOOL_MAX_EPISODE=K): the rest of the trial would never be trained on. Default 0 = off.")
    a = ap.parse_args()
    # harbor uploads the agent's run_agent.py with the local file's mode, and the agent runs as an
    # unprivileged user in the sandbox: under ABCI's default umask 027 it could not read it and every
    # trial exited at once (exit 2, Permission denied; the 2026-11-08 baseline). rollout.sh happened
    # to set umask 022 before starting the dispatcher; set it here for every launcher.
    os.umask(0o022)

    if HPCSB and os.environ.get("HPCSB_FLEET_SPEC"):
        log(f"sandboxes on fleet {os.environ['HPCSB_FLEET_SPEC']} (local slots: {os.environ.get('HPCSB_LOCAL_SLOTS', '0')})")
    run_dir = Path(a.run_dir)
    a.run_dir = run_dir
    a.sock_dir = Path(f"/dev/shm/msl-val-{os.getpid()}")
    ep = read_env(run_dir / "endpoint.env")
    if not ep.get("RELAY_URL") or not ep.get("RELAY_SECRET"):
        log(f"no endpoint in {run_dir}/endpoint.env")
        return 1
    a.jobs_dir = run_dir / "trials"
    logs = run_dir / "dispatch_logs"
    a.jobs_dir.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    if not HPCSB and not (read_env(DOTENV).get("SAIL_KEY") or os.environ.get("SAIL_API_KEY")):
        log("no SAIL key (SAIL_KEY in .env or SAIL_API_KEY)")
        return 1

    # Only tasks with data baked into the image work offline: without environment/public
    # the sandbox has no /workspace/public and the agent burns its run hunting for data.
    tasks = []
    names = ([d.name for d in sorted((REPO / a.tasks_dir).iterdir()) if (d / "task.toml").is_file()]
             if a.tasks == "all" else [x for x in a.tasks.split(",") if x])
    # DISPATCH_EXCLUDE=task1,task2: skip these tasks (e.g. time-series forecasting tasks whose validation split is not
    # comparable to their Kaggle leaderboard, so leaderboard percentiles saturate).
    _excl = {x for x in os.environ.get("DISPATCH_EXCLUDE", "").split(",") if x}
    names = [t for t in names if t not in _excl]
    for t in names:
        if (REPO / a.tasks_dir / t / "environment" / "public").is_dir():
            tasks.append(t)
        elif mounted_data(REPO / a.tasks_dir / t):
            if not HPCSB:
                log(f"skip {t}: mounted public data needs SANDBOX=hpcsb")
                continue
            tasks.append(t)
        else:
            log(f"skip {t}: no baked data at {a.tasks_dir}/{t}/environment/public and no task.toml public_data")
    if any(mounted_data(REPO / a.tasks_dir / t) for t in tasks):
        a.sock_dir.mkdir(parents=True, exist_ok=True)
        a.sock_dir.chmod(0o700)
    if not tasks:
        log("no runnable tasks")
        return 1

    def trials():
        # Round-robin over the tasks; trial ids start with the task (= competition) id,
        # which the forwarder uses to pick the score-signing key.
        # A task listed twice (e.g. re-running lost trials) can start twice in the same second:
        # a repeated id gets a "d<k>" suffix so the two trials do not share a run dir / spool file.
        r = 0
        used: set[str] = set()
        while a.rounds == 0 or r < a.rounds:
            for t in (random.sample(tasks, len(tasks)) if a.shuffle else tasks):
                base = f"{t}__{datetime.now().strftime('%m%d%H%M%S')}r{r}"
                tid, k = base, 1
                while tid in used:
                    k += 1
                    tid = f"{base}d{k}"
                used.add(tid)
                yield t, tid
            r += 1

    pending = trials()
    sched = None
    n_lab = [0]
    if LAB_SCHED:
        per = int(os.environ.get("LAB_PER_TASK", "4"))
        exp_s = float(os.environ.get("LAB_EXP_MAX_SECONDS", "3600"))
        sched = LabScheduler(tasks, a.max_concurrent, per, int(os.environ.get("LAB_TASK_QUOTA", str(2 * per))),
                             float(os.environ.get("LAB_TASK_GAP", str(exp_s / max(1, per)))))
        log(f"lab: {a.max_concurrent} experiments in flight, {sched.n_active} active tasks x {per}, quota "
            f"{sched.quota} per visit, {sched.gap:.0f}s between starts of a task")

    def inflight_by_task() -> dict:
        out: dict = {}
        for t in running:
            k = t.split("__")[0]
            out[k] = out.get(k, 0) + 1
        return out
    if a.seed is not None:
        random.seed(a.seed)
    spool_dir = Path(ep.get("SPOOL_DIR") or run_dir / "spool")
    stop_file = run_dir / "STOP"
    grace = float(os.environ.get("DISPATCH_STOP_GRACE", "60"))
    batch = int(os.environ.get("DISPATCH_LAUNCH_BATCH", "0") or 0)
    tick = float(os.environ.get("DISPATCH_TICK", "15"))
    status_secs = float(os.environ.get("DISPATCH_STATUS_SECS", "300"))
    stopping = {"sig": False}

    def on_term(signum, frame):
        stopping["sig"] = True
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    n_started = n_done = 0
    last_status = time.time()
    draining = False
    running: dict[str, subprocess.Popen] = {}
    early_stopped: set[str] = set()
    started: dict[str, float] = {}
    exhausted = False
    paused = False
    fast_fails, hold_until = 0, 0.0
    launcher = ThreadPoolExecutor(max_workers=LAUNCH_THREADS, thread_name_prefix="launch")
    while not exhausted or running:
        if stopping["sig"]:
            log(f"SIGTERM: stopping {len(running)} running trial(s) (grace {grace:.0f}s)")
            for p in running.values():
                if p.poll() is None:
                    p.send_signal(signal.SIGTERM)
            deadline = time.time() + grace
            while time.time() < deadline and any(p.poll() is None for p in running.values()):
                time.sleep(1)
            left = [t for t, p in running.items() if p.poll() is None]
            for t in left:
                running[t].kill()
            if LAB_RECORD:  # stopped experiments: merge what came back (or a stub), drop their snapshots
                for t in running:
                    merge_record(t, a)
            for t in list(HELPERS):
                stop_helpers(t)
            _CLEANUP.shutdown(wait=True)
            log(f"stopped; {len(left)} trial(s) killed after the grace period")
            return 143
        if not exhausted and stop_file.exists():
            exhausted = draining = True
            log(f"{stop_file} found: draining, no new trials; waiting for {len(running)} running")
        if time.time() - last_status >= status_secs:
            last_status = time.time()
            log(f"status: running {len(running)}/{a.max_concurrent}, started {n_started}, done {n_done}"
                f"{', draining' if draining else ''}{', paused' if paused else ''}{', held' if time.time() < hold_until else ''}")
        if not exhausted and len(running) < a.max_concurrent:
            up = relay_ok(ep)
            if up == paused:
                paused = not up
                log("relay down (no /health or no bridge); pausing new trials" if paused else "relay back; resuming")
        # After a run of launch failures, start one probe trial per pause instead of filling every slot.
        held = time.time() < hold_until
        picks: list[tuple[str, str]] = []  # this batch's (task, trial), launched together below
        while not paused and not held and not exhausted and len(running) + len(picks) < a.max_concurrent:
            if batch and len(picks) >= batch:
                break
            if sched is not None:
                ibt = inflight_by_task()
                for tk0, _ in picks:
                    ibt[tk0] = ibt.get(tk0, 0) + 1
                tk = sched.pick(ibt, time.time())
                if tk is None:
                    break
                n_lab[0] += 1
                nxt = (tk, f"{tk}__{datetime.now().strftime('%m%d%H%M%S')}x{n_lab[0]}")
            else:
                nxt = next(pending, None)
            if nxt is None:
                exhausted = True
                break
            picks.append(nxt)
            if a.fast_fail_run and fast_fails >= a.fast_fail_run:
                break

        def launch_one(nxt):
            try:
                p = launch(*nxt, ep, a, logs)
            except Exception as e:  # e.g. the record snapshot or the host grader failed: a failed trial, not a dead dispatcher
                log(f"LAUNCH ERROR {nxt[1]}: {type(e).__name__}: {e}")
                stop_helpers(nxt[1])
                p = subprocess.Popen(["false"])
            return p, time.time()
        if LAUNCH_THREADS > 1 and len(picks) > 1:
            launched = list(launcher.map(launch_one, picks))
        else:
            launched = [launch_one(nxt) for nxt in picks]
        for nxt, (p, t_start) in zip(picks, launched):
            running[nxt[1]] = p
            started[nxt[1]] = t_start
            n_started += 1
        for trial, p in list(running.items()):
            if (a.stop_after_validates > 0 and trial not in early_stopped and p.poll() is None
                    and fresh_validates(spool_dir / f"{trial}.jsonl") >= a.stop_after_validates):
                p.send_signal(signal.SIGTERM)  # `timeout` relays it to harbor, which stops the sandbox
                early_stopped.add(trial)
                log(f"early stop {trial}: {a.stop_after_validates} validate results recorded")
            if p.poll() is not None:
                secs = time.time() - started.pop(trial)
                infra = any((a.jobs_dir / trial).glob("*/infra_failure.json"))  # hpc_sandbox_env: sandbox lost
                log(f"done {trial} exit={p.returncode} after {secs:.0f}s" + (" INFRA FAILURE (sandbox lost; excluded)"
                                                                            if infra else ""))
                del running[trial]
                if LAB_RECORD:
                    merge_record(trial, a)
                stop_helpers(trial)
                n_done += 1
                if trial in early_stopped:
                    early_stopped.discard(trial)
                    continue  # stopped on purpose, not a launch failure
                if secs < a.fast_fail_secs:
                    fast_fails += 1
                    if a.fast_fail_run and fast_fails >= a.fast_fail_run:
                        hold_until = time.time() + a.fast_fail_pause
                        log(f"LAUNCH FAILURES: {fast_fails} trials in a row ended within {a.fast_fail_secs}s "
                            f"(see {logs}/{trial}.log); holding new trials for {a.fast_fail_pause}s, then probing")
                else:
                    if fast_fails >= a.fast_fail_run > 0:
                        log("launch failures cleared; resuming")
                    fast_fails = 0
        # Sleep in small steps so a SIGTERM is handled within a second.
        t_end = time.time() + tick
        while time.time() < t_end and not stopping["sig"]:
            time.sleep(min(1.0, tick))
    for t in list(HELPERS):
        stop_helpers(t)
    _CLEANUP.shutdown(wait=True)
    log("drained: all running trials finished" if draining else "all trials finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
