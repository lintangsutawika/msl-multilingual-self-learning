"""The five stages of a lab run in production order, each health-gated before the next, and their teardown in reverse
(docs/port/README.md "Production sequence"):

  1 inference   pool (single key) + sandbox fleet(s) + harness prerequisites   ready: engines routed, fleet hosts ready,
                                                                             agent venv imports; nothing lent
  2 experience  experience service (own durable job) + the run + run config   ready: /v1/health, run created
  3 trainer     lend pool nodes -> trainer engine (miles-tinker, own job,     ready: nodes lent + forward, engine
                attached to the lent engines) -> trainer algorithm (platoon)  gateway ready, launch push (every lent
                                                                             engine reports a version), algorithm
                                                                             connected
  4 train       GO: the algorithm registers (ready policy / config handshake   ready: registered; it then waits for
                + policy version) and waits for min_ready experiences        trainer.min_ready ready experiences
  5 dispatch    the dispatcher (simulated users: external LabAgent trials      ready: client job known to PBS
                streaming into the service); restartable; several users        (--wait: running + endpoint.env)

Every `up` is idempotent: a stage whose component is healthy is left alone. `down` runs dispatch -> algorithm ->
trainer engine (+ unlend) -> experience (metrics; the service only with --services) -> inference (only with --services),
and also deletes leftover jobs of this run found by name. TRAINER_KIND=miles: stage 3 is the MILES trainer job and
stages 2 and 4 are no-ops (it trains from the spool as data arrives).
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Callable

from src.serve import config as C
from src.serve.state import State, StateFile

ORDER = ("inference", "experience", "trainer", "train", "dispatch")
DOWN_ORDER = ("dispatch", "algorithm", "trainer", "experience", "inference")
LIVE = ("connected", "registered", "waiting", "training")
ENDED_STATES = (None, "F")


class StageError(RuntimeError):
    pass


class Ctx:
    def __init__(self, L: C.Launch, ops, log: Callable = print):
        self.L, self.ops, self.log = L, ops, log
        self.sf = StateFile(L.rollout_dir)
        self.st = self.sf.load() if self.sf.exists() else State()
        self.poll = float(L.get("LAUNCH_POLL", "15"))

    # the launch's identity comes from its state once stage 1 recorded it
    def adopt(self) -> None:
        st, L = self.st, self.L
        if not st.stages and not st.trainer_job and not st.clients:
            return
        for attr, lattr, key in (("trainer_kind", "trainer_kind", "TRAINER_KIND"),
                                 ("agent_kind", "agent_kind", "DISPATCH_AGENT_KIND")):
            have, want = getattr(st, attr), getattr(L, lattr)
            if have and have != want:
                if L.origin.get(key) == "set":
                    raise StageError(f"{L.rollout_run} was launched with {key}={have}; this call says {want} "
                                     "(down all first, or use another NAME)")
                setattr(L, lattr, have)
        if st.stages:
            L.experience, L.capture = st.experience, st.capture
            L.run_config = st.run_config or L.run_config
            L.pool_spec = st.pool_spec or L.pool_spec
            L.fleet_spec, L.fleet_spec_gpu = st.fleet_spec or L.fleet_spec, st.fleet_spec_gpu or L.fleet_spec_gpu
            L.backend_run_id = st.backend_run_id or L.backend_run_id
            L.exp_store = st.exp_store or L.exp_store

    def alive(self, job: str) -> bool:
        return self.ops.job_state(job) not in ENDED_STATES

    def wait(self, what: str, check: Callable[[], tuple[bool, str]], timeout: float) -> str:
        """Poll `check` (-> (ok, detail); raise StageError for a fatal state) until ok or `timeout` seconds."""
        t0, last = self.ops.now(), ""
        while True:
            ok, detail = check()
            if ok:
                self.log(f"ready: {what}{(' (' + detail + ')') if detail else ''}")
                return detail
            if detail != last:
                self.log(f"waiting: {what}: {detail}")
                last = detail
            if self.ops.now() - t0 >= timeout:
                raise StageError(f"not ready after {timeout:.0f}s: {what} ({detail})")
            self.ops.sleep(self.poll)

    def need(self, *stages: str) -> None:
        missing = [s for s in stages if s not in self.st.stages]
        if missing:
            raise StageError(f"run `up {missing[0]}` first (stages passed: {sorted(self.st.stages) or 'none'})")

    def qsub(self, name: str, script: str, rtype: str, walltime: str, env: dict | None, export_all: bool = True,
             vlist: str = "") -> str:
        L = self.L
        args = ["-N", name, "-j", "oe", "-o", "logs/", "-P", L.project, "-q", L.queue, *(["-V"] if export_all else []),
                "-v", f"RTYPE={rtype}{(',' + vlist) if vlist else ''}", "-l", "select=1", "-l", f"walltime={walltime}",
                script]
        (C.REPO / "logs").mkdir(exist_ok=True)
        job = self.ops.qsub(args, env)
        self.log(f"qsub {script} -> job {job} ({name})")
        return job


def _d(L, k, default):
    return L.get(k, default)


# --- 1 inference ------------------------------------------------------------------------------------------------------
def up_inference(x: Ctx) -> None:
    L, st, ops = x.L, x.st, x.ops
    C.check(L)
    if not L.env.get("PBS_JOBID") and C.local_launcher(L):
        raise StageError(f"POOL_SPEC {L.pool_spec} uses the local launcher (engines on this node); outside a job use a "
                         "PBS pool spec")
    for j in (st.client_job, st.trainer_job):
        if j and x.alive(j) and st.trainer_kind != L.trainer_kind:
            raise StageError(f"{L.name} is running (job {j}) as TRAINER_KIND={st.trainer_kind}; down all first")
    st.name, st.trainer_kind, st.agent_kind = L.name, L.trainer_kind, L.agent_kind
    st.experience, st.capture, st.run_config = L.experience, L.capture, L.run_config
    st.pool_spec, st.fleet_spec, st.fleet_spec_gpu = L.pool_spec, L.fleet_spec, L.fleet_spec_gpu
    st.backend_run_id, st.exp_store = L.backend_run_id, L.exp_store
    st.started = st.started or time.strftime("%Y-%m-%dT%H:%M:%S")
    x.sf.save(st)
    for spec in (L.fleet_spec, L.fleet_spec_gpu):
        if spec:
            p = ops.fleet(spec, "start", "--no-wait")
            x.log(f"fleet start {spec}: rc {p.returncode} (idempotent)")
    if not L.fleet_spec:
        x.log("no HPCSB_FLEET_SPEC: sandboxes run on the client node only")
    args = ["start", "--no-wait"]
    latest = L.trainer_dir / "LATEST"
    if L.trainer_kind == "miles" and latest.is_file() and latest.read_text().strip():
        args += ["--from-latest", str(latest)]  # a resumed MILES run serves its latest weights, not the base
    p = ops.pool(L.pool_spec, *args)
    x.log("pool start: " + ("submitted" if p.returncode == 0 else "refused (already running?): waiting for it"))
    if not ops.pool_wait(L.pool_spec, L.wait_s("POOL_WAIT", 2400)):
        raise StageError(f"pool not serving after {L.wait_s('POOL_WAIT', 2400):.0f}s; see: POOL_SPEC={L.pool_spec} "
                         "scripts/port/pool.sh status")
    x.log("ready: pool engines routed and serving")
    for spec, key in ((L.fleet_spec, "FLEET_MIN_HOSTS"), (L.fleet_spec_gpu, "FLEET_MIN_HOSTS_GPU")):
        if spec:
            need = int(L.get(key, "1"))
            x.wait(f"fleet {Path(spec).name} >= {need} hosts ready",
                   lambda s=spec, n=need: ((h := ops.fleet_ready_hosts(s)) >= n, f"{h} ready"),
                   L.wait_s("FLEET_WAIT", 1800))
    # harness prerequisites: the agent's venv and the lab tools the agent copies into sandboxes
    for p in (C.REPO / "src/rollout/lab_runner.py", C.REPO / "src/agents/sandbox"):
        if not p.exists():
            raise StageError(f"lab tools missing: {p}")
    if L.agent_kind == "external":
        err = ops.ext_imports(L.ext_venv)
        if err:
            raise StageError(f"external agent venv {L.ext_venv} not usable: {err} (scripts/port/mk_ext_venv.sh)")
        x.log(f"ready: external agent venv {L.ext_venv} (harbor, openhands-sdk, litellm)")
    lent = {n: v for n, v in (ops.pool_lent(L.pool_spec).get("lent") or {}).items() if v.get("to") == L.backend_run_id}
    x.log(f"lent to {L.backend_run_id}: {sorted(lent) or 'nothing'}")
    x.sf.mark(st, "inference")


# --- 2 experience -----------------------------------------------------------------------------------------------------
def up_experience(x: Ctx) -> None:
    L, st, ops = x.L, x.st, x.ops
    x.need("inference")
    if not L.experience:
        x.log("experience: EXPERIENCE=0 (old path): no service; the trainer reads the forwarder spool")
        x.sf.mark(st, "experience")
        return
    from src.experience import runconfig as RC

    rc = RC.load(L.run_config)
    store = rc["experience"]["store"] or L.exp_store
    Path(store).mkdir(parents=True, exist_ok=True)
    url = ops.exp_url(store, 5)
    if not url:
        if st.experience_job and x.alive(st.experience_job):
            x.log(f"experience service job {st.experience_job} not answering yet")
        else:
            st.experience_job = x.qsub(f"exp-{L.name}", "scripts/experience/service.pbs", "rt_HC",
                                       L.get("EXPERIENCE_WALLTIME", "72:00:00"), env=None, export_all=False,
                                       vlist=f"EXPERIENCE_STORE={store},MSL_REPO={C.REPO}")
            x.sf.save(st)
        url = ops.exp_url(store, L.wait_s("EXPERIENCE_WAIT", 1800))
        if not url:
            raise StageError(f"experience service at {store} not healthy after {L.wait_s('EXPERIENCE_WAIT', 1800):.0f}s"
                             f" (job {st.experience_job}; {store}/service.log)")
    x.log(f"ready: experience service {url} (/v1/health)")
    tok = ops.exp_create(store, L.rollout_run, RC.service_run_config(rc))
    for d in (L.rollout_dir, L.trainer_dir):
        d.mkdir(parents=True, exist_ok=True)
    resolved = L.trainer_dir / "run-config.yaml"
    RC.dump(RC.resolve(rc, url, L.rollout_run, tok, store), resolved)
    shutil.copy(resolved, L.rollout_dir / "run-config.yaml")
    labenv = RC.write_plugin_env(RC.load(resolved), L.rollout_dir, L.exclude, L.rollout_dir / "experience-lab-env.json")
    st.exp_store, st.exp_url, st.exp_token_file = store, url, tok
    st.resolved_config, st.exp_lab_env = str(resolved), str(labenv)
    x.log(f"ready: run {L.rollout_run} in the service (ready policy lab_peers {RC.service_run_config(rc)['ready_options']});"
          f" config {L.run_config} -> {resolved}")
    x.sf.mark(st, "experience")


# --- 3 trainer --------------------------------------------------------------------------------------------------------
def _common_trainer_env(L: C.Launch) -> dict:
    g = lambda k, d: L.get(k, d)  # noqa: E731
    return {"SPOOL_EXCLUDE_TASKS": L.exclude,
            "SPOOL_SATURATED": "@" + g("SATURATED", "/groups/gai51740/aci18914wh/msl/base/saturated_tasks_dojo.json"),
            "RUN_NAME": L.trainer_run, "SPOOL_DIR": str(L.rollout_dir / "spool"), "SPOOL_TASKS_DIR": L.tasks,
            "SCORE_KEYS_DIR": L.tasks, "METRIC_DIRECTIONS": L.directions, "NUM_ROLLOUT": g("NUM_ROLLOUT", "40"),
            "ROLLOUT_BATCH_SIZE": g("ROLLOUT_BATCH_SIZE", "64"), "GLOBAL_BATCH_SIZE": g("GLOBAL_BATCH_SIZE", "64"),
            "LR": g("LR", "2e-6"), "SPOOL_MAX_STALENESS": g("SPOOL_MAX_STALENESS", "4"),
            "SPOOL_REWARD": g("SPOOL_REWARD", "lab"), "SPOOL_TRUNC_REWARD": "none", "SPOOL_EPISODE_BUDGET": "0",
            "SPOOL_MAX_TOKENS": g("SPOOL_MAX_TOKENS", C.SPOOL_MAX_TOKENS_DEFAULT),
            **({"SEED": L.get("SEED")} if L.get("SEED") else {})}


def miles_env(L: C.Launch) -> dict:
    g = lambda k, d: L.get(k, d)  # noqa: E731
    return {**L.env, **_common_trainer_env(L), "CRITIC_FREE": g("CRITIC_FREE", "1"),
            "OBSERVE_ENTROPY": g("OBSERVE_ENTROPY", "1"),
            "MILES_SIF": g("MILES_SIF", "/home/aci18914wh/mho-model-harness-optimization/miles.sif"),
            "ATTEMPTS": g("ATTEMPTS", "3"), "SAVE_INTERVAL": g("SAVE_INTERVAL", "2"), "KEEP_CKPT": g("KEEP_CKPT", "3"),
            "KEEP_HF_EVERY": g("KEEP_HF_EVERY", "10")}


def engine_env(L: C.Launch, st: State) -> dict:
    """The Trainer job's environment (scripts/port/backend.pbs). Experience path: settings from the resolved run
    config, no SPOOL_LAB_* (the trainer algorithm refuses them), the start gates on (ALGORITHM_GATE=1)."""
    base = {k: v for k, v in L.env.items() if not (L.experience and k.startswith("SPOOL_LAB_"))}
    env = {**base, **_common_trainer_env(L), "ROLLOUT_JSON": str(L.trainer_dir / "rollout.json"),
           "BACKEND_RUN_ID": L.backend_run_id, "TRAINER_DIR": str(L.trainer_dir), "POOL_SPEC": L.pool_spec,
           "MSL_REPO": str(C.REPO), "KL_COEF": L.get("KL_COEF", "0.01"), "WALLTIME": L.walltime,
           "SPOOL_LOSS_NORM": L.get("SPOOL_LOSS_NORM", "experiment"),
           "SPOOL_VERSION_SHIFT": L.get("SPOOL_VERSION_SHIFT", "-1")}
    if C.lora_pool(L)["lora"]:
        # a LoRA pool (the 35B, docs/port/lora-lending.md): the engine trains an adapter (disk-lora push); the old 35B
        # recipe's defaults: lr 1e-5, no KL (the engine refuses KL_COEF != 0 under LoRA)
        env.update(LR=L.get("LR", "1e-5"), KL_COEF=L.get("KL_COEF", "0"))
    if L.experience:
        from src.experience import runconfig as RC

        rc = RC.load(st.resolved_config)
        t = rc["trainer"]
        env.update(KL_COEF=str(t["kl_coef"]), LR=str(t["lr"]), NUM_ROLLOUT=str(t["steps"]),
                   GLOBAL_BATCH_SIZE=str(t["batch_groups"]), ROLLOUT_BATCH_SIZE=str(t["batch_groups"]), ALGORITHM_GATE="1",
                   FRONTEND_CMD=f"{L.trainer_py} -m src.experience.frontend --run-dir $TRAINER_DIR/backend "
                                f"--config {st.resolved_config}")
    return env


def _lent_mine(x: Ctx) -> dict:
    return {n: v for n, v in (x.ops.pool_lent(x.L.pool_spec).get("lent") or {}).items()
            if v.get("to") == x.L.backend_run_id}


def up_trainer(x: Ctx, restart: bool = False) -> None:
    L, st, ops = x.L, x.st, x.ops
    x.need("inference", "experience")
    L.trainer_dir.mkdir(parents=True, exist_ok=True)
    (L.trainer_dir / "BACKEND").write_text(L.trainer_kind + "\n")
    running = bool(st.trainer_job) and x.alive(st.trainer_job)
    if restart and running:
        raise StageError(f"trainer job {st.trainer_job} still running (down trainer first)")
    if L.trainer_kind == "miles":
        if not running:
            st.trainer_job = x.qsub(L.trainer_run, "scripts/trainer.sh", "rt_HF", L.walltime, miles_env(L))
            x.sf.save(st)
        x.wait(f"MILES trainer job {st.trainer_job}", lambda: (x.alive(st.trainer_job), "known to PBS"), 60)
        x.sf.mark(st, "trainer")
        return
    # lend: the trainer engine attaches to the lent engines' addresses at start (rollout.json), so lending precedes it
    nodes = L.get("LEND_NODES") or " ".join(str(i) for i in range(int(C._pool(L.pool_spec)["spec"]["nodes"])))
    mine = _lent_mine(x)
    if not (mine and all(v.get("forward") for v in mine.values())):
        args = ["lend", "--to", L.backend_run_id, *[a for n in nodes.split() for a in ("--node", n)],
                "--run-dir", str(L.trainer_dir), "--on-restart", "latest"]
        p = ops.pool(L.pool_spec, *args)
        if p.returncode != 0:
            raise StageError(f"lend failed: {p.stderr.strip()[-300:]} (see {L.trainer_dir}/rollout.json)")
    want = set(nodes.split())
    x.wait(f"pool nodes {sorted(want)} lent to {L.backend_run_id} (drained, checked, forward)",
           lambda: ((m := _lent_mine(x)) and set(m) >= want and all(v.get("forward") for v in m.values()),
                    f"lent {sorted(_lent_mine(x))}"), L.wait_s("LEND_WAIT", 1800))
    script = L.get("BACKEND_SCRIPT", "scripts/port/backend.pbs")
    if script == "none":
        x.log("BACKEND_SCRIPT=none: no trainer job; the lent engines serve the base")
        x.sf.mark(st, "trainer")
        return
    eng = L.engine_dir
    if not running:
        eng.mkdir(parents=True, exist_ok=True)   # a previous job's files must not pass this job's gates
        ops.remove(eng / "gateway.json", eng / "algorithm.json", eng / "START_ALGORITHM", eng / "GO",
                   eng / "STOP_ALGORITHM")
        st.trainer_job = x.qsub(L.trainer_run, script, "rt_HF", L.walltime, engine_env(L, st))
        x.sf.save(st)

    def engine_ready():
        g = ops.read_json(eng / "gateway.json") or {}
        if g.get("status") == "stopped" or not x.alive(st.trainer_job):
            raise StageError(f"trainer engine ended before ready (job {st.trainer_job}, gateway {g.get('status')}; "
                             f"{L.trainer_dir}/backend.log)")
        return g.get("status") == "ready", f"job {st.trainer_job} {ops.job_state(st.trainer_job)}, gateway {g.get('status')}"
    x.wait("trainer engine (miles-tinker) attached to the lent engines", engine_ready, L.wait_s("ENGINE_WAIT", 7200))

    def pushed():
        mine = _lent_mine(x)
        vs = {u: v for n in mine.values() for u, v in (n.get("engines") or {}).items()}
        recs = {n.get("adapter_record") for n in mine.values() if n.get("adapter_record")}
        ok = bool(vs) and all(v is not None for v in vs.values())
        if recs:   # LoRA: the engines serve the base until the trainer algorithm's first sampler save pushes adapter v1
            cur = [ops.read_json(Path(r)) or {} for r in recs]
            return ok, (f"engine versions {sorted(set(map(str, vs.values())))}; adapter "
                        f"{[c.get('version') for c in cur] if any(cur) else 'not pushed yet (v1 comes with the first step)'}")
        return ok, f"engine versions {sorted(set(map(str, vs.values())))}"
    x.wait("lent engines answer with their weight version (full FT: the launch sync)", pushed, L.wait_s("PUSH_WAIT", 900))
    if L.experience:
        ops.touch(eng / "START_ALGORITHM")

        def connected():
            a = ops.read_json(eng / "algorithm.json") or {}
            if a.get("status") in ("failed", "ended") or not x.alive(st.trainer_job):
                raise StageError(f"trainer algorithm {a.get('status') or 'gone'}: {a.get('error', '')} "
                                 f"({L.trainer_dir}/frontend.log)")
            return a.get("status") in LIVE, f"algorithm {a.get('status') or 'starting'}"
        x.wait("trainer algorithm (platoon) connected to the engine and the service", connected,
               L.wait_s("ALGO_WAIT", 1800))
    else:
        x.log("EXPERIENCE=0: the spool trainer algorithm starts with the engine (no gates)")
    x.sf.mark(st, "trainer")


# --- 4 train ----------------------------------------------------------------------------------------------------------
def up_train(x: Ctx, wait_ready: bool = False) -> None:
    L, st, ops = x.L, x.st, x.ops
    x.need("inference", "experience", "trainer")
    if not (L.experience and L.trainer_kind == "platoon"):
        x.log("train: the old path trains from the spool as data arrives (no registration gate)")
        x.sf.mark(st, "train")
        return
    eng = L.engine_dir
    a = ops.read_json(eng / "algorithm.json") or {}
    if a.get("status") not in LIVE:
        raise StageError(f"trainer algorithm not connected ({a.get('status')}); run `up trainer`")
    ops.touch(eng / "GO")

    def registered():
        a = ops.read_json(eng / "algorithm.json") or {}
        if a.get("status") in ("failed", "ended"):
            raise StageError(f"trainer algorithm {a['status']}: {a.get('error', '')}")
        return a.get("status") in ("registered", "waiting", "training"), f"algorithm {a.get('status')}"
    x.wait("trainer algorithm registered with the service (ready policy + policy version)", registered,
           L.wait_s("REGISTER_WAIT", 900))
    a = ops.read_json(eng / "algorithm.json") or {}
    x.log(f"train: {a.get('ready', 0)}/{a.get('threshold', '?')} ready experiences; no step before the threshold "
          "(the dispatcher fills the service)")
    x.sf.mark(st, "train")
    if wait_ready:
        x.wait("enough ready experiences: training", lambda: (
            (ops.read_json(eng / "algorithm.json") or {}).get("status") == "training",
            f"{(ops.read_json(eng / 'algorithm.json') or {}).get('ready', 0)} ready"), L.wait_s("TRAIN_WAIT", 86400))
        recs = {n.get("adapter_record") for n in _lent_mine(x).values() if n.get("adapter_record")}
        if recs:   # LoRA: the launch adapter push, done by the algorithm's first sampler save
            def adapter_v1():
                cur = [ops.read_json(Path(r)) or {} for r in recs]
                n_eng = len({u for v in _lent_mine(x).values() for u in (v.get("engines") or {})})
                loaded = {e for c in cur for e in (c.get("engines") or [])}
                return (all(int(c.get("version") or 0) >= 1 for c in cur) and len(loaded) >= n_eng > 0,
                        f"adapter {[c.get('name') for c in cur]} v{[c.get('version') for c in cur]} on {len(loaded)} engines")
            x.wait("launch adapter push: adapter v1 loaded on every lent engine", adapter_v1, L.wait_s("PUSH_WAIT", 900))


# --- 5 dispatch -------------------------------------------------------------------------------------------------------
def client_env(L: C.Launch, st: State, run: str, exp: dict) -> dict:
    g = lambda k, d: L.get(k, d)  # noqa: E731
    env = {**L.env,
           "DISPATCH_AGENT_KIND": L.agent_kind, "CAPTURE": str(L.capture), "DISPATCH_EXCLUDE": L.exclude,
           "SANDBOX": "hpcsb", "DISPATCH_LAB": "1", "LAB_K": g("LAB_K", "4"), "LAB_M": g("LAB_M", "4"),
           "LAB_MEMORY_MB": g("LAB_MEMORY_MB", "65536"), "LAB_DIRECTIONS": L.directions, "RUN_NAME": run,
           "DISPATCH_STOP_AFTER_VALIDATES": "0", "DISPATCH_TASKS": g("DISPATCH_TASKS", "all"),
           "DISPATCH_TASKS_DIR": L.tasks, "SCORE_KEYS_DIR": L.tasks, "DISPATCH_SHUFFLE": "1",
           "AGENT_TIMEOUT_MULTIPLIER": g("AGENT_TIMEOUT_MULTIPLIER", "2"),
           "TRIAL_MAX_SECONDS": g("TRIAL_MAX_SECONDS", "18000"), "EPISODE_BUDGET": "0", "MAX_ITERATIONS": "500",
           "TRIAL_MAX_STEPS": "500", "DISPATCH_TRIAL_TIMEOUT": g("DISPATCH_TRIAL_TIMEOUT", "21600"),
           "DISPATCH_ROUNDS": "0", "DISPATCH_MAX_CONCURRENT": g("ROUNDS_IN_FLIGHT", "8"),
           "DISPATCH_LAUNCH_BATCH": g("DISPATCH_LAUNCH_BATCH", "16"), "CONDENSER_MAX_EVENTS": "120",
           "MAX_GEN_TOKENS": "16384", "TERMINAL_MAX_TIMEOUT": g("TERMINAL_MAX_TIMEOUT", "600"), "POOL_SPEC": L.pool_spec}
    # The training lab: lab format v2 deep by default (LAB_PRESET; docs/labsel/LAB_V2.md §3): its parallel experiments
    # (a visit's K), experiment budget (150 min / 500 steps) unless set; threads default to the sandbox's CPUs (the
    # preset's 20 / K is the Lite GPU sandbox's).
    from src.experience import runconfig as RC

    env.update(RC.lab_settings({**L.env, "LAB_THREADS": g("LAB_THREADS", g("LAB_CPUS", ""))}))
    for k, v in (("HPCSB_FLEET_SPEC", L.fleet_spec), ("HPCSB_FLEET_SPEC_GPU", L.fleet_spec_gpu)):
        if v:
            env[k] = v
        else:
            env.pop(k, None)
    if L.trainer_kind == "platoon":   # route to the lent engines; the trainer engine pushes weights (no watcher)
        env["FWD_INCLUDE_LENT_TO"] = L.backend_run_id
        env.pop("LATEST_FILE", None)
    else:
        env["LATEST_FILE"] = str(L.trainer_dir / "LATEST")
    if exp:
        env.update(DISPATCH_EXPERIENCE_URL=exp["url"], DISPATCH_EXPERIENCE_RUN=exp["run"],
                   DISPATCH_EXPERIENCE_TOKEN_FILE=exp["token_file"], DISPATCH_EXPERIENCE_LAB_ENV=exp["lab_env"])
        if st.resolved_config:   # task groups (dispatch.group_size) from the config
            env.update(RC.dispatch_env(RC.load(st.resolved_config), L.env))
    return env


def _user_run(L: C.Launch, user: str) -> str:
    return L.rollout_run if user == "main" else f"{L.rollout_run}-{user}"


def up_dispatch(x: Ctx, user: str = "main", restart: bool = False, wait: bool = False) -> None:
    """The dispatcher of one "user" (a client job: forwarder + dispatcher + harbor trials) streaming into the run's
    experience run; user != main gets its own rollout dir and its own experience run (own token) in the same service."""
    L, st, ops = x.L, x.st, x.ops
    x.need("inference", "experience", "trainer", "train")
    run = _user_run(L, user)
    job = st.clients.get(user, "")
    if job and x.alive(job):
        if not restart:
            x.log(f"dispatcher {user} already running (job {job}): no-op (--restart to replace it)")
            return
        down_dispatch(x, user=user)
    exp = {}
    if L.experience:
        from src.experience import runconfig as RC

        rdir = L.store / run
        rdir.mkdir(parents=True, exist_ok=True)
        if user == "main":
            exp = {"url": st.exp_url, "run": run, "token_file": st.exp_token_file, "lab_env": st.exp_lab_env}
        else:
            rc = RC.load(st.resolved_config)
            tok = ops.exp_create(st.exp_store, run, RC.service_run_config(rc))
            lab = RC.write_plugin_env(rc, rdir, L.exclude, rdir / "experience-lab-env.json")
            exp = {"url": st.exp_url, "run": run, "token_file": tok, "lab_env": str(lab)}
            x.log(f"user {user}: experience run {run} (own token file) in the same service; the trainer consumes "
                  f"{L.rollout_run} only")
    ops.remove(L.store / run / "STOP")
    st.clients[user] = x.qsub(run, "scripts/port/rollout_client.sh", "rt_HC", L.walltime, client_env(L, st, run, exp))
    st.client_runs[user] = run
    x.sf.save(st)
    x.wait(f"dispatcher {user} job {st.clients[user]}", lambda: (x.alive(st.clients[user]), "known to PBS"), 60)
    if wait:
        x.wait(f"dispatcher {user} serving (endpoint.env)", lambda: (
            ops.job_state(st.clients[user]) == "R" and (L.store / run / "endpoint.env").exists(),
            f"job {ops.job_state(st.clients[user])}"), L.wait_s("DISPATCH_WAIT", 3600))
    x.sf.mark(st, "dispatch")


# --- down -------------------------------------------------------------------------------------------------------------
def _leftovers(x: Ctx, names: Callable[[str], bool], known: set) -> None:
    for job, name in x.ops.user_jobs().items():
        if names(name) and job not in known:
            x.log(f"leftover job {job} ({name}): qdel")
            x.ops.qdel(job)


def _gone(x: Ctx, job: str, timeout: float) -> None:
    t0 = x.ops.now()
    while job and x.alive(job) and x.ops.now() - t0 < timeout:
        x.ops.sleep(x.poll)


def down_dispatch(x: Ctx, user: str | None = None, drain: bool = False) -> None:
    L, st, ops = x.L, x.st, x.ops
    users = [user] if user else list(st.clients)
    stopped = set()
    for u in users:
        job, run = st.clients.get(u, ""), st.client_runs.get(u, _user_run(L, u))
        if drain and job and x.alive(job):
            ops.touch(L.store / run / "STOP")
            x.log(f"drain: {L.store / run / 'STOP'}; waiting for dispatcher {u} (job {job}) to finish its rounds")
            _gone(x, job, L.wait_s("DRAIN_WAIT", 86400))
        elif job:
            x.log(f"dispatcher {u}: qdel {job}" + ("" if ops.qdel(job) else " (not running)"))
        stopped.add(job)
        st.clients.pop(u, None)
    if user is None:   # jobs of this run's dispatchers the state does not know (an earlier launch's, a lost state)
        pre = L.rollout_run
        _leftovers(x, lambda n: n == pre or n.startswith(pre + "-"), stopped)
    st.stages.pop("dispatch", None)
    x.sf.save(st)


def down_algorithm(x: Ctx) -> None:
    L, st, ops = x.L, x.st, x.ops
    if not (L.trainer_kind == "platoon" and L.experience and st.trainer_job):
        return
    eng = L.engine_dir
    ops.touch(eng / "STOP_ALGORITHM")
    t0 = ops.now()
    while x.alive(st.trainer_job) and (ops.read_json(eng / "algorithm.json") or {}).get("status") in LIVE:
        if ops.now() - t0 > L.wait_s("ALGO_STOP_WAIT", 300):
            x.log("trainer algorithm did not stop in time: the engine teardown stops it")
            break
        ops.sleep(x.poll)
    x.log("trainer algorithm stopped")
    st.stages.pop("train", None)
    x.sf.save(st)


def down_trainer(x: Ctx) -> None:
    L, st, ops = x.L, x.st, x.ops
    if st.trainer_job:
        x.log(f"trainer job {st.trainer_job}: qdel" + ("" if ops.qdel(st.trainer_job) else " (not running)"))
        _gone(x, st.trainer_job, L.wait_s("TRAINER_STOP_WAIT", 600))
    stopped_job = st.trainer_job
    _leftovers(x, lambda n: n == L.trainer_run, {st.trainer_job})
    if stopped_job:
        # the run has no trainer job now: an auto-stop watcher of that job exits instead of tearing the run down
        st.trainer_job = ""
        x.sf.save(st)
    if L.trainer_kind == "platoon" and L.pool_spec:
        p = ops.pool(L.pool_spec, "unlend", "--to", L.backend_run_id, "--run-dir", str(L.trainer_dir))
        x.log("unlend: nodes back to the pool (full FT: base reloaded + verified; LoRA: adapters unloaded; a no-op "
              "if the Trainer job already returned them)" if p.returncode == 0 else
              f"unlend failed: retry POOL_SPEC={L.pool_spec} scripts/port/pool.sh unlend --to {L.backend_run_id}")
    st.stages.pop("trainer", None)
    st.stages.pop("train", None)
    x.sf.save(st)


def down_experience(x: Ctx, services: bool = False) -> None:
    L, st, ops = x.L, x.st, x.ops
    if L.experience and st.exp_store:
        out = L.rollout_dir / "experience-metrics.json"
        try:
            if ops.exp_metrics(st.exp_store, L.rollout_run, out):
                x.log(f"experience metrics: {out}")
        except Exception as e:  # noqa: BLE001 - a service already gone must not stop the teardown
            x.log(f"experience metrics not written (service unreachable: {type(e).__name__}); continuing the teardown")
    if services:
        if st.experience_job:
            x.log(f"experience service job {st.experience_job}: qdel" + ("" if ops.qdel(st.experience_job) else
                                                                           " (not running)"))
        _leftovers(x, lambda n: n == f"exp-{L.name}", {st.experience_job})
        st.stages.pop("experience", None)
    else:
        x.log("experience service left running (durable, may serve other runs); --services to stop it")
    x.sf.save(st)


def down_inference(x: Ctx, services: bool = False) -> None:
    L, st, ops = x.L, x.st, x.ops
    if not services:
        x.log("pool and fleet left running (shared services); --services to stop them")
        return
    if L.pool_spec:
        ops.pool(L.pool_spec, "stop")
        x.log("pool stopped")
    for spec in (L.fleet_spec, L.fleet_spec_gpu):
        if spec:
            ops.fleet(spec, "stop")
            x.log(f"fleet {Path(spec).name} stopped")
    st.stages.pop("inference", None)
    x.sf.save(st)


def down_all(x: Ctx, services: bool = False, drain: bool = False) -> None:
    down_dispatch(x, drain=drain)
    down_algorithm(x)
    down_trainer(x)
    down_experience(x, services=services)
    down_inference(x, services=services)


def up_all(x: Ctx) -> None:
    up_inference(x)
    up_experience(x)
    up_trainer(x)
    up_train(x)
    up_dispatch(x)
    L = x.L
    if L.get("AUTO_STOP", "1") == "1" and x.st.trainer_job:
        x.ops.spawn_autostop({**L.env, "NAME": L.name}, L.rollout_dir / "autostop.log")
        x.log(f"auto-stop: everything is torn down (down all --services) when trainer job {x.st.trainer_job} ends")


def autostop(x: Ctx) -> None:
    """Wait until PBS says the trainer job ended (an unreachable PBS is not an ending), then down all --services.
    Only for the trainer job it was started for: if the run's state names another trainer job (the trainer was taken
    down and started again: `down trainer` + `up`, which spawns a watcher of its own) this watcher exits without
    touching anything, so it never tears down the run that replaced its trainer."""
    watched = x.st.trainer_job
    while True:
        current = x.sf.load().trainer_job if x.sf.exists() else watched
        if current != watched:
            x.log(f"trainer job {watched} replaced by {current or 'none'}: this auto-stop watcher exits (no teardown)")
            return
        s = x.ops.job_state(watched)
        if s in ENDED_STATES:
            break
        if s == "?":
            x.log("qstat failed: PBS unreachable? not treating it as the trainer ending")
        x.ops.sleep(float(x.L.get("AUTOSTOP_POLL", "300")))
    x.log(f"trainer {watched} ended: down all --services")
    down_all(x, services=True)


# --- status -----------------------------------------------------------------------------------------------------------
def status(x: Ctx) -> dict:
    L, st, ops = x.L, x.st, x.ops
    eng = L.engine_dir
    out = {"name": L.name, "trainer_kind": L.trainer_kind, "agent_kind": L.agent_kind, "experience": L.experience,
           "stages": st.stages}
    lent = ops.pool_lent(L.pool_spec) if L.pool_spec else {}
    out["inference"] = {"pool_spec": L.pool_spec, "router_workers": len(lent.get("router_workers") or []),
                        "lent_to_run": sorted(n for n, v in (lent.get("lent") or {}).items()
                                              if v.get("to") == L.backend_run_id),
                        "fleet_ready_hosts": {Path(s).name: ops.fleet_ready_hosts(s)
                                              for s in (L.fleet_spec, L.fleet_spec_gpu) if s}}
    if L.experience:
        url = ops.exp_url(st.exp_store, 5) if st.exp_store else None
        out["experience"] = {"healthy": bool(url), "url": url, "job": st.experience_job,
                             "job_state": ops.job_state(st.experience_job)}
    g = ops.read_json(eng / "gateway.json") or {}
    out["trainer_engine"] = {"job": st.trainer_job, "job_state": ops.job_state(st.trainer_job),
                             "gateway": g.get("status")}
    out["trainer_algorithm"] = ops.read_json(eng / "algorithm.json") or {}
    out["dispatch"] = {u: {"job": j, "job_state": ops.job_state(j), "run": st.client_runs.get(u)}
                       for u, j in st.clients.items()}
    out["rounds_finished"] = len(list(L.rollout_dir.glob("trials/*/*/result.json")))
    return out


# --- plan (dry-run) ---------------------------------------------------------------------------------------------------
READINESS = {
    "inference": "pool: every engine routed and serving (pool.sh wait); fleet: >= FLEET_MIN_HOSTS hosts ready; "
                 "harness: the agent venv imports harbor + openhands-sdk + litellm, lab tools present; nothing lent",
    "experience": "service /v1/health answers; the run exists with the run config's ready policy; resolved config "
                  "written",
    "trainer": "pool nodes lent to the run (drained, checked, forward; LoRA pools: adapter checks); trainer engine "
               "gateway ready (attached to the lent engines; LoRA: disk-lora mode); lent engines answer with their "
               "weight version (full FT: the launch sync; LoRA: the base until the first step); trainer algorithm "
               "connected (algorithm.json)",
    "train": "GO -> the algorithm's handshake (ready policy / config + policy version) passed (registered); it then "
             "waits for trainer.min_ready ready experiences (default one batch) before its first step (--wait-ready: "
             "until training; LoRA: then the launch adapter push, adapter v1 loaded on every lent engine)",
    "dispatch": "client job known to PBS (--wait: running and endpoint.env written); restartable on its own; "
                "`--user U` adds another user with its own experience run and token",
}


def plan_lines(L: C.Launch) -> list[str]:
    lines = ["staged plan (production sequence; python -m src.serve up all):"]
    what = {
        "inference": f"pool {L.pool_spec}; fleet {L.fleet_spec or '(client node)'}"
                     f"{'; GPU fleet ' + L.fleet_spec_gpu if L.fleet_spec_gpu else ''}; agent {L.agent_kind}",
        "experience": (f"experience service (store {L.exp_store}) + run {L.rollout_run}" if L.experience
                       else "skipped (EXPERIENCE=0: the forwarder spool)"),
        "trainer": ("lend -> scripts/port/backend.pbs (trainer engine miles-tinker + trainer algorithm platoon) -> "
                    f"run {L.backend_run_id}" if L.trainer_kind == "platoon" else "scripts/trainer.sh (MILES)"),
        "train": ("GO: register + wait for ready experiences" if L.experience and L.trainer_kind == "platoon"
                  else "no gate (the spool trainer trains as data arrives)"),
        "dispatch": f"scripts/port/rollout_client.sh as {L.rollout_run} (DISPATCH_AGENT_KIND={L.agent_kind}, "
                    f"CAPTURE={L.capture})",
    }
    for i, s in enumerate(ORDER, 1):
        lines.append(f"  {i}. up {s}: {what[s]}")
        lines.append(f"     ready when: {READINESS[s]}")
    lines.append("  down: " + " -> ".join(DOWN_ORDER) + " (service, pool, fleet only with --services)")
    return lines
