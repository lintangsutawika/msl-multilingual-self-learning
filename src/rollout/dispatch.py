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
DISPATCH_STATUS_SECS (a status line every this many seconds, default 300), DISPATCH_EXCLUDE (tasks never dispatched),
DISPATCH_EXCLUDE_SATURATED=1 (training: never dispatch the tasks of DISPATCH_SATURATED / SATURATED, the saturated list).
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
          "LAB_NUDGES", "LAB_NUDGE_MIN_SECONDS", "LAB_NUDGE_MIN_STEPS",
          "LAB_SELECTOR", "LAB_SEL_MAX_ITER", "LAB_SEL_MAX_SECONDS", "LAB_SEL_TOP_M", "LAB_SEL_NUDGES",
          "LAB_SEL_NUDGE_MIN_SECONDS", "LAB_SEL_NUDGE_MIN_STEPS",
          # lab format v2 (docs/labsel/LAB_V2.md)
          "LAB_AUTO_SUBMIT", "LAB_TIME_WARN_SECONDS", "LAB_EXP_GRACE_SECONDS", "LAB_SEL_GRACE_SECONDS",
          "LAB_FORCE_JOIN_SECONDS", "LAB_RUN_GUARD_SECONDS", "LAB_ISOLATE", "LAB_TEST_KILLALL", "LAB_LOG_KEEP_MAX_MB",
          "LAB_SEL_TAGSETS", "LAB_SEL_FIELD_CHARS")
# DISPATCH_LAB_SCHED=0: plain task x rounds order (evals: one trial per task run) instead of the LabScheduler.
LAB_SCHED = LAB and os.environ.get("DISPATCH_LAB_SCHED", "1") == "1"
# LAB_SELECTOR=1 with the record and the scheduler (training, docs/labsel/DESIGN.md): when a task leaves the active set
# after its quota of experiments in a visit, and once that visit's experiments have all finished (so the record holds
# them), ONE selector trial runs on a snapshot of the task's record (LAB_MODE=selector in the sandbox; trial id
# <task>__<time>sel<n>; runs/<run>/sel_index/<trial>.json instead of lab_index). It nominates one of the top
# LAB_SEL_TOP_M submitted experiments; merge_selection stores the result host-side in runs/<run>/selections/<trial>.json
# (not an experiment record). Skipped when the record holds fewer than 2 submitted, scored experiments.
LAB_SEL = LAB_RECORD and LAB_SCHED and os.environ.get("LAB_SELECTOR") == "1"
# DISPATCH_AGENT_KIND=external (docs/agents/EXTERNAL_LAB_AGENT.md): lab trials run the EXTERNAL lab agent. The launchers
# choose it by default (scripts/port/launch_lab.sh, run_labsel*.sh, eval_lite_lab.sh, eval_full.sh: docs/port/README.md
# "Defaults and opt-outs") and always pass DISPATCH_AGENT_KIND explicitly; the dispatcher's own fallback for a bare
# invocation stays installed (the legacy launchers eval_lab.sh / eval_lite_lab_phase.sh and direct rollout.sh use).
# (src.agents.lab_openhands_agent:LabAgent: the loop on this node, the sandbox driven through Harbor's environment)
# with the harbor of MSL_EXT_VENV (default ~/msl-ext-venv: harbor 0.22.0 + openhands-sdk/tools 1.62.0 + litellm 1.104+).
# The LAB_* configuration goes as --ak (lower case, no prefix), the model key as MSL_LLM_API_KEY in harbor's
# environment, the forwarder's host URL (endpoint.env RELAY_URL) as --ak base_url. With the record (training) the
# agent keeps it itself (--ak record_store=runs/<run>/records: no snapshot, no mount, no merge here); lab_index /
# sel_index get the record index t from the trial's trajectory when it ends. DISPATCH_EXT_TOKENS=on|off overrides
# the agent's default (on for experiment / selector, off for the continuous lab).
EXTERNAL = LAB and os.environ.get("DISPATCH_AGENT_KIND", "installed") == "external"
EXT_VENV = Path(os.environ.get("MSL_EXT_VENV") or Path.home() / "msl-ext-venv")
EXT_AGENT = "src.agents.lab_openhands_agent:LabAgent"
SEL_MARK = "sel"
# Task groups (docs/agents/EXPERIENCE_AND_CREDIT.md §3.11, src/rollout/task_groups.py): DISPATCH_GROUP_SIZE=G > 1 (the
# launcher sets it from the run config's dispatch.group_size) replaces the LabScheduler with the GroupScheduler: each
# active task runs G slots (ceil(G / K) lab visits of K = LAB_PARALLEL experiments, the preset's), each slot starting
# experiments back to back while its visit's lab budget (LAB_TOTAL_SECONDS / LAB_TOTAL_STEPS, as the lab) allows;
# group n = the n-th experiment of every slot (a wave), registered with the experience service, which closes it (m of
# G) and names its stragglers; the dispatcher cancels those and retracts their records. Once a task's visits have
# ended, the next task takes its place. G = 1 (or unset): today's scheduling, no groups.
GROUP_SIZE = max(1, int(os.environ.get("DISPATCH_GROUP_SIZE") or 1))
GROUPS = LAB_SCHED and GROUP_SIZE > 1


def is_selector(trial: str) -> bool:
    import re as _re
    return bool(_re.search(rf"__\d{{10}}{SEL_MARK}\d+$", trial))


# Mixed GPU/CPU sandboxes (docs/labsel/DESIGN.md §8). HPCSB_FLEET_SPEC_GPU names a second fleet whose sandboxes share
# GPUs (LAB_GPU_SHARE experiments per GPU, harnessforge gpu_pinning sandboxes_per_gpu); the tasks in LAB_GPU_TASKS (JSON
# {task: reason}, base/gpu_tasks_dojo.json) run there, from their variant tree DISPATCH_TASKS_DIR_GPU (CUDA PyTorch
# image, shared-GPU hardware text: scripts/port/make_gpu_tasks.py), with the GPU sandbox's resources (LAB_GPU_CPUS,
# LAB_GPU_MEMORY_MB, LAB_GPU_THREADS) instead of LAB_CPUS / LAB_MEMORY_MB. Every other task, and every selector trial,
# runs on HPCSB_FLEET_SPEC as before. LAB_INFLIGHT_GPU / LAB_INFLIGHT_CPU cap each pool's trials in flight (0 = only
# the overall LAB_INFLIGHT), so GPU tasks never queue beyond the GPU slots: the scheduler then picks a CPU task.
class Pools:
    """Which sandbox pool ("gpu" | "cpu") a trial runs in, its task dir and env overrides, and per-pool caps."""

    def __init__(self, env, tasks_dir, gpu_tasks=()):
        self.gpu_fleet = env.get("HPCSB_FLEET_SPEC_GPU") or None
        self.gpu_tasks = set(gpu_tasks) if self.gpu_fleet else set()
        self.tasks_dir = str(tasks_dir)
        self.gpu_dir = env.get("DISPATCH_TASKS_DIR_GPU") or self.tasks_dir
        self.cap = {"gpu": int(env.get("LAB_INFLIGHT_GPU") or 0), "cpu": int(env.get("LAB_INFLIGHT_CPU") or 0)}
        cpus = env.get("LAB_GPU_CPUS") or "5"
        self.gpu_env = {"HPCSB_FLEET_SPEC": self.gpu_fleet, "LAB_CPUS": cpus,
                        "LAB_MEMORY_MB": env.get("LAB_GPU_MEMORY_MB") or "56320",
                        "LAB_THREADS": env.get("LAB_GPU_THREADS") or cpus}

    @staticmethod
    def load_tasks(path) -> dict:
        """LAB_GPU_TASKS file: {task: reason} (keys starting with "_" are comments)."""
        d = json.loads(Path(path).read_text())
        return {k: v for k, v in d.items() if not k.startswith("_")}

    def pool(self, task: str, selector: bool = False) -> str:
        return "gpu" if not selector and task in self.gpu_tasks else "cpu"  # selectors train nothing: CPU

    def task_dir(self, task: str, selector: bool = False) -> Path:
        return REPO / (self.gpu_dir if self.pool(task, selector) == "gpu" else self.tasks_dir) / task

    def overrides(self, pool: str) -> dict:
        return dict(self.gpu_env) if pool == "gpu" else {}

    def room(self, pool: str, running_in: dict) -> bool:
        """running_in: {pool: trials in flight}. False when the pool's own cap is reached."""
        c = self.cap.get(pool, 0)
        return not c or running_in.get(pool, 0) < c


def sel_candidates(archive: Path) -> int:
    """Submitted, scored experiments in a task's record (the selector needs at least 2)."""
    n = 0
    for f in archive.glob("*/record.json"):
        try:
            r = json.loads(f.read_text())
        except Exception:
            continue
        if r.get("status") == "submitted" and (r.get("score") is not None or r.get("self_score") is not None):
            n += 1
    return n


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


SATURATED_DEFAULT = "/groups/gai51740/aci18914wh/msl/base/saturated_tasks_dojo_accum.json"


def saturated_tasks(env=os.environ) -> set[str] | None:
    """DISPATCH_EXCLUDE_SATURATED=1 (training): the tasks of the saturated list (DISPATCH_SATURATED, else SATURATED,
    else SATURATED_DEFAULT; a JSON list or {task: why}), which are never dispatched: agents' scores beat the
    leaderboard's #1 there, so the verifier's leaderboard-percentile reward pins at 1 and gives no advantage. None when
    the flag is off. A missing or unreadable list is an error (training would silently include them)."""
    if env.get("DISPATCH_EXCLUDE_SATURATED", "0") != "1":
        return None
    path = env.get("DISPATCH_SATURATED") or env.get("SATURATED") or SATURATED_DEFAULT
    raw = json.loads(Path(path.lstrip("@")).read_text())
    return {t for t in (raw if isinstance(raw, list) else raw) if not str(t).startswith("_")}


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


def launch(task: str, trial: str, ep: dict, a, logs: Path, selector: bool = False,
           member: dict | None = None) -> subprocess.Popen:
    # SAIL: the agent calls the public Modal relay. hpc-sandbox: the pod reaches the local forwarder as the upstream
    # "llm" (HPCSB_UPSTREAMS = llm=<unix socket>@<port>), so AGENT_URL is http://llm:<port>.
    base = f"{(ep['AGENT_URL'] if HPCSB else ep['RELAY_URL']).rstrip('/')}/sessions/{trial}/v1"
    pools = getattr(a, "pools", None)
    pool = pools.pool(task, selector) if pools else "cpu"
    ov = pools.overrides(pool) if pools else {}  # the GPU pool's fleet and sandbox resources
    penv = {**os.environ, **ov}
    env = dict(penv)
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
    tdir = pools.task_dir(task, selector) if pools else REPO / a.tasks_dir / task
    pub = mounted_data(tdir)
    mlist = []
    if pub:
        mlist.append({"type": "bind", "source": pub, "target": "/workspace/public", "read_only": True})
        meta = task_meta(tdir)
        if meta.get("val_answers"):
            up, upl = host_grader(task, trial, tdir, meta, a.run_dir, a.sock_dir)
            env["HPCSB_UPSTREAMS"] = ";".join(x for x in (env.get("HPCSB_UPSTREAMS"), up) if x)
            env["HPCSB_UPLOAD_REWRITTEN"] = ";".join(x for x in (env.get("HPCSB_UPLOAD_REWRITTEN"), upl) if x)
    if LAB_RECORD and not EXTERNAL:
        from src.rollout.lab_record import snapshot
        snap = a.run_dir / "record_snapshots" / trial
        n = snapshot(a.run_dir / "records" / task, snap)
        mlist.append({"type": "bind", "source": str(snap), "target": "/var/lib/msl-lab/.archive-mount", "read_only": True})
        idx = a.run_dir / ("sel_index" if selector else "lab_index")  # selectors are not experiments (spool)
        idx.mkdir(exist_ok=True)
        (idx / f"{trial}.json").write_text(json.dumps({"task": task, "t": n, "started": round(time.time(), 1),
                                                       "snapshot": sorted(p.name for p in snap.iterdir())}))
        log(f"{trial}: record snapshot t={n}" + (" (selector)" if selector else ""))
    mounts = ["--mounts", json.dumps(mlist)] if mlist else []
    if EXTERNAL:
        return launch_external(task, trial, ep, a, logs, selector, tdir, penv, env, mounts, base, member)
    cmd = [
        HARBOR, "run",
        "-p", str(tdir),
        "-a", ("src.rollout.openhands_agent:LabOpenHandsSDK" if LAB else a.agent), "-m", f"litellm_proxy/{a.model}",
        *([x for k in LAB_AE if penv.get(k) for x in ("--ae", f"{k}={penv[k]}")] if LAB else []),
        # One experiment per sandbox: LAB_MEMORY_MB (memory watchdog) and LAB_CPUS (reported CPU count; hpc-sandbox
        # applies no CPU limit, the runner caps thread pools to it instead).
        *(["--ae", "LAB_MODE=selector"] if selector else []),
        *(["--ae", f"LAB_LOWER_IS_BETTER={int(lab_lower(task))}",
           "--override-memory-mb", str(int(penv.get("LAB_MEMORY_MB", "16384")))] if LAB else []),
        *(["--override-cpus", penv["LAB_CPUS"]] if LAB and penv.get("LAB_CPUS") else []),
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
    log(f"start {trial} (task {task}{', pool ' + pool if pools and pools.gpu_tasks else ''}) -> {base}")
    return subprocess.Popen(["timeout", str(a.trial_timeout), *cmd], cwd=REPO, env=env,
                            stdout=out, stderr=subprocess.STDOUT)


def experience_args() -> list[str]:
    """DISPATCH_EXPERIENCE_URL (opt-in; docs/agents/EXPERIENCE_AND_CREDIT.md): the external agent streams its calls to
    the experience service (run DISPATCH_EXPERIENCE_RUN, token file DISPATCH_EXPERIENCE_TOKEN_FILE) and the Harbor
    job plugin posts each trial's outcome there (lab mode; DISPATCH_EXPERIENCE_LAB_ENV: the credit layer's settings).
    Nothing changes without it."""
    url = os.environ.get("DISPATCH_EXPERIENCE_URL")
    if not url:
        return []
    run, tok = os.environ["DISPATCH_EXPERIENCE_RUN"], os.environ["DISPATCH_EXPERIENCE_TOKEN_FILE"]
    lab_env = os.environ.get("DISPATCH_EXPERIENCE_LAB_ENV")
    return ["--ak", f"experience_url={url}", "--ak", f"experience_run={run}", "--ak", f"experience_token_file={tok}",
            "--plugin", "src.experience.harbor_plugin:ExperiencePlugin", "--pk", f"url={url}", "--pk", f"run={run}",
            "--pk", f"token_file={tok}", "--pk", "mode=lab", *(["--pk", f"lab_env={lab_env}"] if lab_env else [])]


def external_cmd(task: str, trial: str, ep: dict, a, selector: bool, tdir: Path, penv: dict, mounts: list,
                 member: dict | None = None) -> list[str]:
    """The `harbor run` of one external-agent lab trial (DISPATCH_AGENT_KIND=external). Pure (tests). member: a task
    group member's {group, wave, slot, visit} (recorded in its experience stream and trajectories)."""
    cont = penv.get("LAB_CONTINUOUS") == "1"
    mode = "selector" if selector else ("lab" if cont else "experiment")
    # a task group member's experience budget is its visit's (cut to what the visit has left): it replaces the preset's
    own = {"LAB_EXP_MAX_ITER", "LAB_EXP_MAX_SECONDS"} if (member or {}).get("exp_max_iter") is not None else set()
    ak = [x for k in LAB_AE if penv.get(k) and k not in ("LAB_CONTINUOUS",) and k not in own
          for x in ("--ak", f"{k[4:].lower()}={penv[k]}")]
    tok = os.environ.get("DISPATCH_EXT_TOKENS")
    return [
        str(EXT_VENV / "bin" / "harbor"), "run", "-p", str(tdir), "-a", EXT_AGENT, "-m", f"litellm_proxy/{a.model}",
        *ak,
        "--ak", f"mode={mode}", "--ak", f"session={trial}", "--ak", f"task={task}",
        "--ak", f"base_url={ep['RELAY_URL'].rstrip('/')}",
        "--ak", f"lower_is_better={int(lab_lower(task))}",
        *(["--ak", f"tokens={tok}"] if tok else []),
        # LAB_TITO=1: token-in-token-out (src/agents/tito.py) with the served model's tokenizer + chat template
        # (LAB_TITO_TOKENIZER, else the POOL_SPEC policy's HF dir); LAB_PRESERVE_THINKING=1: chat_template_kwargs
        *(["--ak", "tito=on", "--ak", f"tito_tokenizer={tito_tokenizer()}"] if os.environ.get("LAB_TITO") == "1" else []),
        *(["--ak", "preserve_thinking=on"] if os.environ.get("LAB_PRESERVE_THINKING") == "1" else []),
        *(["--ak", f"tito_stitch={os.environ['LAB_TITO_STITCH']}"]
          if os.environ.get("LAB_TITO") == "1" and os.environ.get("LAB_TITO_STITCH") else []),
        *(["--ak", f"record_store={a.run_dir / 'records'}"] if LAB_RECORD else []),
        *(["--ak", f"condenser_max_events={a.condenser_max_events}"] if a.condenser_max_events else []),
        *(["--ak", f"terminal_max_timeout={a.terminal_max_timeout}"] if a.terminal_max_timeout else []),
        *(["--ak", f"llm_timeout={a.llm_timeout}"] if a.llm_timeout else []),
        *experience_args(),
        *[x for k in ("group", "wave", "slot", "visit", "exp_max_iter", "exp_max_seconds")
          if (member or {}).get(k) is not None for x in ("--ak", f"{k}={member[k]}")],
        "--override-memory-mb", str(int(penv.get("LAB_MEMORY_MB", "16384"))),
        *(["--override-cpus", penv["LAB_CPUS"]] if penv.get("LAB_CPUS") else []),
        "-e", HPCSB_ENV if HPCSB else "sail.harbor:SailboxEnvironment",
        "-n", "1",
        *(["--agent-timeout-multiplier", str(a.agent_timeout_multiplier)] if a.agent_timeout_multiplier else []),
        *(["--environment-build-timeout-multiplier", os.environ["DISPATCH_ENV_BUILD_MULT"]]
          if os.environ.get("DISPATCH_ENV_BUILD_MULT") else []),
        *mounts,
        "--job-name", trial,
        "-o", str(a.jobs_dir), "-y",
    ]


def tito_tokenizer() -> str:
    if os.environ.get("LAB_TITO_TOKENIZER"):
        return os.environ["LAB_TITO_TOKENIZER"]
    try:
        return json.load(open(os.environ["POOL_SPEC"]))["policy"]["path"]
    except Exception:
        raise SystemExit("LAB_TITO=1 needs LAB_TITO_TOKENIZER (or a POOL_SPEC with policy.path)")


def launch_external(task, trial, ep, a, logs, selector, tdir, penv, env, mounts, base, member=None) -> subprocess.Popen:
    cmd = external_cmd(task, trial, ep, a, selector, tdir, penv, mounts, member)
    env = dict(env)
    env["MSL_LLM_API_KEY"] = ep["RELAY_SECRET"]  # never on the command line
    env["VIRTUAL_ENV"] = str(EXT_VENV)
    env["PATH"] = f"{EXT_VENV / 'bin'}:{env.get('PATH', '')}"
    out = open(logs / f"{trial}.log", "w")
    log(f"start {trial} (task {task}, external agent, {'selector' if selector else 'lab'}) -> "
        f"{ep['RELAY_URL'].rstrip('/')}/sessions/{trial}...")
    return subprocess.Popen(["timeout", str(a.trial_timeout), *cmd], cwd=REPO, env=env,
                            stdout=out, stderr=subprocess.STDOUT)


def index_external(trial: str, a, selector: bool = False) -> None:
    """External agent + record: lab_index / sel_index of a finished trial, from its root trajectory (extra.lab: t and
    the snapshot it saw), for the trainer (src/lab_credit). The selection, if any, as merge_selection stores it."""
    task = trial.split("__")[0]
    lab = None
    for f in sorted(a.jobs_dir.glob(f"{trial}/*/agent/trajectory.json")):
        try:
            lab = (json.loads(f.read_text()).get("extra") or {}).get("lab")
        except Exception as e:
            log(f"{trial}: unreadable {f}: {e}")
    if not lab:
        log(f"{trial}: no trajectory came back (external agent); no index")
        return
    idx = a.run_dir / ("sel_index" if selector else "lab_index")
    idx.mkdir(exist_ok=True)
    (idx / f"{trial}.json").write_text(json.dumps({"task": task, "t": lab.get("t"), "external": True,
                                                   "snapshot": lab.get("snapshot") or []}))
    if selector:
        merge_selection(trial, a)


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


class SelectorQueue:
    """Tasks whose visit ended (LabScheduler.retired), each waiting for that visit's experiments to finish; then ONE
    selector trial is due for it. Pure bookkeeping (no I/O)."""

    def __init__(self):
        self.wait: list[tuple[str, set]] = []

    def add(self, retired) -> None:
        for task, trials in retired:
            self.wait.append((task, set(trials)))

    def ready(self, running) -> str | None:
        """Pop and return the first waiting task none of whose visit's trials is still running, else None."""
        run = set(running)
        for i, (task, trials) in enumerate(self.wait):
            if not trials & run:
                self.wait.pop(i)
                return task
        return None


def merge_selection(trial: str, a) -> dict | None:
    """Store a finished selector trial's selection (its <trial dir>/*/agent/selection.json) host-side in
    runs/<run>/selections/<trial>.json with the task and the snapshot's record index t; drop its snapshot. Never an
    experiment record (no stub either)."""
    task = trial.split("__")[0]
    out = None
    try:
        idx = json.loads((a.run_dir / "sel_index" / f"{trial}.json").read_text())
    except Exception:
        idx = {}
    sel = None
    for f in sorted([*a.jobs_dir.glob(f"{trial}/*/agent/selection.json"),
                     *a.jobs_dir.glob(f"{trial}/*/agent/lab/selection.json")]):  # installed / external agent
        try:
            sel = json.loads(f.read_text())
        except Exception as e:
            log(f"selection {trial}: unreadable {f}: {e}")
    if sel is not None:
        try:
            out = {**sel, "trial": trial, "task": task, "t": idx.get("t"), "merged_at": round(time.time(), 1)}
            d = a.run_dir / "selections"
            d.mkdir(exist_ok=True)
            tmp = d / f".{trial}.tmp"
            tmp.write_text(json.dumps(out, indent=1))
            os.replace(tmp, d / f"{trial}.json")
            log(f"selection {trial}: nominee {sel.get('nominee')} best-val {sel.get('best_val')} of "
                f"{[c.get('id') for c in sel.get('candidates') or []]}" + (f" (skipped: {sel['skipped']})" if sel.get("skipped") else ""))
        except Exception as e:
            log(f"selection {trial}: store FAILED: {type(e).__name__}: {e}")
    else:
        log(f"selection {trial}: no selection.json came back")
    shutil.rmtree(a.run_dir / "record_snapshots" / trial, ignore_errors=True)
    return out


class LabScheduler:
    """Which task the next experiment runs on. Keeps ceil(inflight / per_task) tasks active, each with up to per_task
    experiments in flight, started at least `gap` seconds apart (staggered: the experiments of a task never start
    together, so they see different records). A task leaves the active set once `quota` experiments were started in
    this visit; the next task of the (reshuffled each pass) task list takes its place, so every task is visited and
    revisits continue its archive."""

    def __init__(self, tasks, inflight, per_task, quota, gap, rng=random, gpu_tasks=(), gpu_frac=None):
        self.tasks, self.per_task, self.quota, self.gap, self.rng = list(tasks), per_task, quota, gap, rng
        self.n_active = max(1, min(len(self.tasks), -(-inflight // max(1, per_task))))
        self.order: list[str] = []
        self.active: dict[str, dict] = {}
        self.retired: list[tuple[str, list[str]]] = []  # (task, trial ids of its finished visit), for selectors
        # Oversampling (mixed pools): GPU-pool tasks hold gpu_frac of the active set (LAB_GPU_TASK_FRAC) while any is
        # left to rotate in, instead of their natural share; each kind is drawn from its own reshuffled order.
        self.gpu_tasks = {t for t in gpu_tasks if t in set(self.tasks)} if gpu_frac is not None else set()
        self.gpu_target = round(gpu_frac * self.n_active) if self.gpu_tasks else 0
        self.orders: dict[bool, list[str]] = {True: [], False: []}
        self.visits = {True: 0, False: 0}  # visits started per kind (gpu: True)

    def note(self, task: str, trial: str) -> None:
        """Record the trial just started for task (pick's answer) as part of its current visit."""
        if task in self.active:
            self.active[task].setdefault("trials", []).append(trial)

    def pop_retired(self) -> list[tuple[str, list[str]]]:
        out, self.retired = self.retired, []
        return out

    def _next_task(self):
        for _ in range(2 * len(self.tasks) + 1):
            if not self.order:
                self.order = self.rng.sample(self.tasks, len(self.tasks))
            t = self.order.pop(0)
            if t not in self.active:
                return t
        return None

    def _next_of(self, gpu: bool):
        kind = [t for t in self.tasks if (t in self.gpu_tasks) == gpu]
        for _ in range(2 * len(kind) + 1):
            if not self.orders[gpu]:
                self.orders[gpu] = self.rng.sample(kind, len(kind))
                if not kind:
                    return None
            t = self.orders[gpu].pop(0)
            if t not in self.active:
                return t
        return None

    def share(self) -> tuple[int, int]:
        """(GPU-pool tasks in the active set, active tasks)."""
        return sum(t in self.gpu_tasks for t in self.active), len(self.active)

    def pick(self, inflight_by_task: dict, now: float, ok=None):
        """The task of the next experiment, or None. ok(task) -> False excludes a task for now (its pool is full)."""
        for t in [t for t, v in self.active.items() if v["started"] >= self.quota]:
            self.retired.append((t, list(self.active[t].get("trials") or [])))
            del self.active[t]
        while len(self.active) < self.n_active:
            if self.gpu_tasks:
                want = self.share()[0] < self.gpu_target
                t = self._next_of(want)
                t = t if t is not None else self._next_of(not want)
            else:
                t = self._next_task()
            if t is None:
                break
            self.active[t] = {"started": 0, "last": float("-inf")}
            self.visits[t in self.gpu_tasks] += 1
        cands = [t for t, v in self.active.items()
                 if inflight_by_task.get(t, 0) < self.per_task and now - v["last"] >= self.gap and (ok is None or ok(t))]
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
    # DISPATCH_EXCLUDE_SATURATED=1 (training launchers): skip the saturated tasks (saturated_tasks()).
    _sat = saturated_tasks()
    if _sat is not None:
        log(f"saturated tasks excluded (DISPATCH_EXCLUDE_SATURATED=1): {sorted(set(names) & _sat)}")
        names = [t for t in names if t not in _sat]
    gpu_tasks = Pools.load_tasks(os.environ["LAB_GPU_TASKS"]) if os.environ.get("LAB_GPU_TASKS") else {}
    pools = a.pools = Pools(os.environ, a.tasks_dir, gpu_tasks)
    if pools.gpu_fleet:
        for t in sorted(pools.gpu_tasks & set(names)):
            if not (pools.task_dir(t) / "task.toml").is_file():
                log(f"WARNING {t}: listed in LAB_GPU_TASKS but not in {pools.gpu_dir}; it runs on the CPU pool")
                pools.gpu_tasks.discard(t)
        log(f"pools: gpu fleet {pools.gpu_fleet} (tasks {pools.gpu_dir}, {pools.gpu_env['LAB_CPUS']} CPUs, "
            f"{int(pools.gpu_env['LAB_MEMORY_MB']) // 1024} GB, {pools.gpu_env['LAB_THREADS']} threads; cap "
            f"{pools.cap['gpu'] or '-'}) for {len(pools.gpu_tasks & set(names))} task(s); cpu fleet "
            f"{os.environ.get('HPCSB_FLEET_SPEC')} (cap {pools.cap['cpu'] or '-'}) for the rest and all selectors")
    elif gpu_tasks:
        log("LAB_GPU_TASKS set but no HPCSB_FLEET_SPEC_GPU: every task runs on the CPU pool")
    for t in names:
        if (pools.task_dir(t) / "environment" / "public").is_dir():
            tasks.append(t)
        elif mounted_data(pools.task_dir(t)):
            if not HPCSB:
                log(f"skip {t}: mounted public data needs SANDBOX=hpcsb")
                continue
            tasks.append(t)
        else:
            log(f"skip {t}: no baked data at {a.tasks_dir}/{t}/environment/public and no task.toml public_data")
    if any(mounted_data(pools.task_dir(t)) for t in tasks):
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
        frac = float(os.environ.get("LAB_GPU_TASK_FRAC", "0.4"))
        sched = LabScheduler(tasks, a.max_concurrent, per, int(os.environ.get("LAB_TASK_QUOTA", str(2 * per))),
                             float(os.environ.get("LAB_TASK_GAP", str(exp_s / max(1, per)))),
                             gpu_tasks=pools.gpu_tasks, gpu_frac=frac if pools.gpu_tasks and frac > 0 else None)
        if sched.gpu_tasks:
            log(f"lab: GPU-pool tasks: {len(sched.gpu_tasks)} of {len(tasks)} ({len(sched.gpu_tasks) / len(tasks):.0%}); "
                f"target {sched.gpu_target} of {sched.n_active} active tasks (LAB_GPU_TASK_FRAC {frac:g})")
        log(f"lab: {a.max_concurrent} experiments in flight, {sched.n_active} active tasks x {per}, quota "
            f"{sched.quota} per visit, {sched.gap:.0f}s between starts of a task"
            + (f"; a selector per visit (top {os.environ.get('LAB_SEL_TOP_M') or 8}, "
               f"{os.environ.get('LAB_SEL_MAX_ITER') or 40} steps, {os.environ.get('LAB_SEL_MAX_SECONDS') or 900}s)" if LAB_SEL else ""))

    gsched = link = None
    registered: set[str] = set()          # task groups registered with the service
    closed_groups: set[str] = set()       # groups registered before a poll that the poll no longer lists as open
    member_of: dict[str, dict] = {}       # trial -> its {group, wave, slot, visit}
    cancelling: dict[str, float] = {}     # straggler trial -> when it was sent SIGTERM
    stragglers: set[str] = set()
    if GROUPS:
        if not EXTERNAL or not os.environ.get("DISPATCH_EXPERIENCE_URL"):
            log("DISPATCH_GROUP_SIZE > 1 needs the external agent (DISPATCH_AGENT_KIND=external) and the experience "
                "service (DISPATCH_EXPERIENCE_URL): the service closes the groups and names their stragglers")
            return 1
        from src.agents.lab_presets import preset_env
        from src.rollout.task_groups import GroupScheduler, ServiceLink, lab_budget, retract_records
        lab_env = preset_env(os.environ, None if os.environ.get("LAB_PRESET") else "deep")
        k_par = int(lab_env["LAB_PARALLEL"])
        budget = lab_budget(dict(os.environ))
        frac = float(os.environ.get("LAB_GPU_TASK_FRAC", "0.4"))
        gsched = GroupScheduler(tasks, a.max_concurrent, GROUP_SIZE, k_par, budget, gpu_tasks=pools.gpu_tasks,
                                gpu_frac=frac if pools.gpu_tasks and frac > 0 else None)
        link = ServiceLink(os.environ["DISPATCH_EXPERIENCE_URL"], os.environ["DISPATCH_EXPERIENCE_RUN"],
                           os.environ["DISPATCH_EXPERIENCE_TOKEN_FILE"])
        sched = None
        log(f"task groups: G={GROUP_SIZE} slots per active task = {gsched.V} visit(s) x {k_par} parallel (preset "
            f"{lab_env.get('LAB_PRESET')}); {gsched.n_active} active tasks ({a.max_concurrent} in flight); a visit's lab "
            f"budget {budget['total_seconds']:.0f}s / {budget['total_steps']} steps, experiments up to "
            f"{budget['exp_seconds']:.0f}s / {budget['exp_iter']} steps; group n = the n-th experiment of each slot"
            + ("; a selector per visit" if LAB_SEL else ""))
    selq = SelectorQueue()  # tasks whose visit ended -> one selector trial once the visit's experiments finished
    n_sel = [0]

    pool_of: dict[str, str] = {}  # trial -> its pool
    n_pool = {"gpu": 0, "cpu": 0}  # trials started per pool

    def running_in() -> dict:
        out = {"gpu": 0, "cpu": 0}
        for t in running:
            out[pool_of.get(t, "cpu")] += 1
        return out

    def inflight_by_task() -> dict:
        out: dict = {}
        for t in running:
            if is_selector(t):
                continue  # a selector is not one of the task's experiments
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
            if LAB_RECORD and EXTERNAL:
                for t in list(running):
                    index_external(t, a, is_selector(t))
            elif LAB_RECORD:  # stopped experiments: merge what came back (or a stub), drop their snapshots
                for t in running:
                    merge_selection(t, a) if is_selector(t) else merge_record(t, a)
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
            if pools.gpu_tasks:
                ri = running_in()
                g, n = sched.share() if sched is not None else (0, 0)
                tot = n_pool["gpu"] + n_pool["cpu"]
                log(f"pools: running gpu {ri['gpu']}/{pools.cap['gpu'] or '-'} cpu {ri['cpu']}/{pools.cap['cpu'] or '-'}; "
                    f"started gpu {n_pool['gpu']} cpu {n_pool['cpu']} (gpu share {n_pool['gpu'] / max(1, tot):.2f})"
                    + (f"; active GPU tasks {g}/{n} (share {g / max(1, n):.2f}, target {sched.gpu_target}), visits gpu "
                       f"{sched.visits[True]} cpu {sched.visits[False]}" if sched is not None else ""))
        if not exhausted and len(running) < a.max_concurrent:
            up = relay_ok(ep)
            if up == paused:
                paused = not up
                log("relay down (no /health or no bridge); pausing new trials" if paused else "relay back; resuming")
        # After a run of launch failures, start one probe trial per pause instead of filling every slot.
        held = time.time() < hold_until
        # Pick this batch first (accum-perf: the launches then run concurrently, DISPATCH_LAUNCH_THREADS); picks of the
        # batch count toward each pool's cap and each task's in-flight count. Selectors (labsel) go first when due.
        if link is not None:   # task groups: the service's open groups and the stragglers to cancel
            try:
                known = set(registered)           # registered before this poll: a group registered later is open
                act = link.group_actions()
                closed_groups |= known - set(act.get("open") or [])
                for x in act.get("cancel") or []:
                    if x in running and x not in cancelling:
                        if running[x].poll() is None:
                            running[x].send_signal(signal.SIGTERM)  # `timeout` relays it: harbor stops the sandbox
                        cancelling[x] = time.time()
                        stragglers.add(x)
                        log(f"straggler {x} (group {(member_of.get(x) or {}).get('group')}): cancelling its trial")
                    elif x not in running and x not in stragglers:   # it had exited already: acknowledge
                        stragglers.add(x)
                        retract_records(a.run_dir / "records", x.split("__")[0], x, log)
                        link.member_cancelled(x, time.time())
            except Exception as e:  # noqa: BLE001 - the next tick polls again
                log(f"group actions: {type(e).__name__}: {e}")
            for x, t0 in list(cancelling.items()):
                if x in running and running[x].poll() is None and time.time() - t0 > grace + 240:
                    log(f"straggler {x}: still running {time.time() - t0:.0f}s after SIGTERM: kill")
                    running[x].kill()
        picks: list[tuple[str, str, bool, dict | None]] = []  # (task, trial, selector, group member)
        while not paused and not held and not exhausted and len(running) + len(picks) < a.max_concurrent:
            if batch and len(picks) >= batch:
                break
            sel, member = False, None
            if sched is not None or gsched is not None:
                ri = running_in()
                for tk0, _tr0, s0, *_ in picks:
                    ri[pools.pool(tk0, s0)] += 1
                if LAB_SEL:
                    ret = (sched or gsched).pop_retired()
                    for tk, trs in ret:
                        log(f"selector for {tk}: waiting for its visit's {len(trs)} experiment(s) to finish")
                    selq.add(ret)
                tk = selq.ready(running) if LAB_SEL and pools.room("cpu", ri) else None
                if tk is not None:  # the visit's experiments are all merged: its selector goes first
                    nc = sel_candidates(a.run_dir / "records" / tk)
                    if nc < 2:
                        log(f"selector for {tk}: skipped ({nc} submitted experiment(s) in its record; needs 2)")
                        continue
                    n_sel[0] += 1
                    nxt, sel = (tk, f"{tk}__{datetime.now().strftime('%m%d%H%M%S')}{SEL_MARK}{n_sel[0]}"), True
                elif gsched is not None:   # task groups: the next free slot's wave
                    slot = plan = None
                    for s0, p0 in gsched.free_slots(time.time(), ok=lambda t: pools.room(pools.pool(t), ri)):
                        gid = gsched.group_id(s0)
                        if gid in closed_groups:
                            gsched.skip(s0)   # its wave's group closed before this slot got there
                            try:
                                link.add_member(gid, f"{gid}.skip{s0.index}", s0.wave - 1, s0.index, s0.visit,
                                                time.time(), state="skipped")
                            except Exception as e:  # noqa: BLE001
                                log(f"group {gid}: skip of slot {s0.index} not registered: {e}")
                            log(f"slot {s0.task}/{s0.index} skips wave {s0.wave - 1} (group {gid} closed)")
                            continue
                        slot, plan = s0, p0
                        break
                    if slot is None:
                        break
                    tk = slot.task
                    n_lab[0] += 1
                    nxt = (tk, f"{tk}__{datetime.now().strftime('%m%d%H%M%S')}x{n_lab[0]}")
                    member = gsched.start(slot, nxt[1], plan)
                    t_reg = time.time()
                    try:
                        if member["group"] not in registered:
                            link.register_group(member["group"], tk, GROUP_SIZE, t_reg,
                                                {"visits": gsched.V, "lab_parallel": gsched.K, "wave": member["wave"]})
                            registered.add(member["group"])
                        link.add_member(member["group"], nxt[1], member["wave"], member["slot"], member["visit"], t_reg)
                    except Exception as e:  # noqa: BLE001 - the trial still runs; the service sees it ungrouped
                        log(f"GROUP REGISTRATION FAILED {nxt[1]} -> {member['group']}: {type(e).__name__}: {e}")
                    member_of[nxt[1]] = member
                else:
                    ibt = inflight_by_task()
                    for tk0, _tr0, s0, *_ in picks:
                        if not s0:
                            ibt[tk0] = ibt.get(tk0, 0) + 1
                    tk = sched.pick(ibt, time.time(), ok=lambda t: pools.room(pools.pool(t), ri))
                    if tk is None:
                        break
                    n_lab[0] += 1
                    nxt = (tk, f"{tk}__{datetime.now().strftime('%m%d%H%M%S')}x{n_lab[0]}")
                    sched.note(tk, nxt[1])
            else:
                nxt = next(pending, None)
            if nxt is None:
                exhausted = True
                break
            picks.append((nxt[0], nxt[1], sel, member))
            if a.fast_fail_run and fast_fails >= a.fast_fail_run:
                break
        if gsched is not None:   # slots whose visit's budget ended skip the later waves (a group never waits for them)
            for gid, s0, w in gsched.pop_skips():
                try:
                    link.add_member(gid, f"{gid}.skip{s0.index}", w, s0.index, s0.visit, time.time(), state="skipped")
                except Exception as e:  # noqa: BLE001
                    log(f"group {gid}: skip of slot {s0.index} not registered: {e}")

        def launch_one(pick):
            task, trial, selector, member = pick
            try:
                p = launch(task, trial, ep, a, logs, selector=selector, member=member)
            except Exception as e:  # e.g. the record snapshot or the host grader failed: a failed trial, not a dead dispatcher
                log(f"LAUNCH ERROR {trial}: {type(e).__name__}: {e}")
                stop_helpers(trial)
                p = subprocess.Popen(["false"])
            return p, time.time()
        if LAUNCH_THREADS > 1 and len(picks) > 1:
            launched = list(launcher.map(launch_one, picks))
        else:
            launched = [launch_one(x) for x in picks]
        for (task, trial, selector, _member), (p, t_start) in zip(picks, launched):
            pool_of[trial] = pools.pool(task, selector)
            n_pool[pool_of[trial]] += 1
            running[trial] = p
            started[trial] = t_start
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
                pool_of.pop(trial, None)
                straggler = trial in stragglers
                if member_of.pop(trial, None) is not None:   # a task group member: its slot moves on
                    try:
                        link.member_ended(trial, time.time(), p.returncode)
                        if straggler:   # cancelled: out of the record, acknowledged; never trained, never a peer
                            cancelling.pop(trial, None)
                            retract_records(a.run_dir / "records", trial.split("__")[0], trial, log)
                            link.member_cancelled(trial, time.time())
                    except Exception as e:  # noqa: BLE001
                        log(f"group member {trial}: end not reported: {type(e).__name__}: {e}")
                    calls = 0
                    try:
                        calls = link.n_steps(trial)
                    except Exception:  # noqa: BLE001 - counted as the lab counts an experiment without calls
                        pass
                    gsched.ended(trial, calls)
                if straggler:
                    n_done += 1
                    stop_helpers(trial)
                    continue   # cancelled on purpose: no index, not a launch failure
                if LAB_RECORD and EXTERNAL:
                    index_external(trial, a, is_selector(trial))
                elif LAB_RECORD and is_selector(trial):
                    merge_selection(trial, a)
                elif LAB_RECORD:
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
