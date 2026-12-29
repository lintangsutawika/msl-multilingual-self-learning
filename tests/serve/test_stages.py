"""The production launch sequence (src/serve) against fakes: stage order, health gates, idempotent `up`, the state file,
reverse-order teardown with leftover cleanup by run name, a restartable dispatcher and a second user."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
pytest.importorskip("yaml")

from src.serve import config as C  # noqa: E402
from src.serve import stages as S  # noqa: E402
from src.serve.state import State, StateFile  # noqa: E402
from src.experience import gate as G  # noqa: E402


class FakeOps:
    """PBS, pool, fleet and service in memory. engine: ok | never (gateway never ready) | dies."""

    def __init__(self, fleet_hosts=1, engine="ok", pool_ok=True, ready_after=0, lora=False, adapter="ok"):
        self.lora, self.adapter = lora, adapter
        self.calls, self.jobs, self.n, self.t = [], {}, 100, 0.0
        self.fleet_hosts, self.engine, self.pool_ok = fleet_hosts, engine, pool_ok
        self.lent, self.service_up, self.created = {}, False, {}

    def ev(self, *a):
        self.calls.append(a)

    # time
    def sleep(self, s):
        self.t += max(s, 0.5)

    def now(self):
        return self.t

    # PBS
    def qsub(self, args, env=None):
        self.n += 1
        job = str(self.n)
        name, script = args[args.index("-N") + 1], args[-1]
        self.jobs[job] = {"name": name, "state": "R", "script": script, "env": dict(env or {})}
        self.ev("qsub", name, script)
        if script.endswith("service.pbs"):
            self.service_up = True
        if script.endswith("backend.pbs"):
            eng = Path(env["TRAINER_DIR"]) / "backend"
            eng.mkdir(parents=True, exist_ok=True)
            if self.engine == "ok":
                (eng / "gateway.json").write_text(json.dumps({"status": "ready", "url": "http://e:1"}))

            elif self.engine == "dies":
                self.jobs[job]["state"] = "F"
        return job

    def job_state(self, job):
        return self.jobs[job]["state"] if job in self.jobs else None

    def qdel(self, job):
        self.ev("qdel", self.jobs.get(job, {}).get("name", job))
        if job in self.jobs and self.jobs[job]["state"] != "F":
            self.jobs[job]["state"] = "F"
            return True
        return False

    def user_jobs(self):
        return {j: v["name"] for j, v in self.jobs.items() if v["state"] != "F"}

    # pool / fleet
    class P:
        def __init__(self, rc=0, out=""):
            self.returncode, self.stdout, self.stderr = rc, out, ""

    def pool(self, spec, *args, timeout=None):
        self.ev("pool", args[0])
        if args[0] == "lend":
            run = args[args.index("--to") + 1]
            nodes = [args[i + 1] for i, a in enumerate(args) if a == "--node"]
            rd = Path(args[args.index("--run-dir") + 1])
            extra = {"adapter_record": str(rd / "adapters" / "current.json")} if self.lora else {}
            self.lent = {n: {"to": run, "forward": True, "engines": {}, **extra} for n in nodes}
        elif args[0] == "unlend":
            self.lent = {}
        return self.P()

    def pool_wait(self, spec, timeout):
        self.ev("pool", "wait")
        return self.pool_ok

    def pool_lent(self, spec):
        lent = json.loads(json.dumps(self.lent))
        engine_up = any(v["state"] == "R" and v["script"].endswith("backend.pbs") for v in self.jobs.values())
        for v in lent.values():   # the launch push: versions once the engine is attached
            v["engines"] = {f"http://n:{i}": ("0" if engine_up else None) for i in range(2)}
        return {"router_workers": ["w"], "lent": lent}

    def fleet(self, spec, *args):
        self.ev("fleet", args[0])
        return self.P()

    def fleet_ready_hosts(self, spec):
        return self.fleet_hosts

    # experience service
    def exp_url(self, store, timeout):
        return "http://svc:8740" if self.service_up else None

    def exp_create(self, store, run, cfg):
        self.ev("exp_create", run)
        self.created[run] = cfg
        return str(Path(store) / "runs" / run / "token")

    def exp_metrics(self, store, run, out):
        self.ev("exp_metrics", run)
        return True

    def ext_imports(self, venv):
        return ""

    # files (the trainer algorithm simulated on its marker files)
    def read_json(self, path):
        try:
            return json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return None

    def touch(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        self.ev("touch", path.name)
        if path.name == "START_ALGORITHM":
            G.write_status(path.parent, "connected")
        elif path.name == "GO":
            if self.lora:   # threshold met at once; the first step's sampler save pushes adapter v1
                G.write_status(path.parent, "training", ready=8, threshold=8, policy_version=0)
                if self.adapter == "ok":
                    ad = path.parent.parent / "adapters"
                    ad.mkdir(parents=True, exist_ok=True)
                    (ad / "current.json").write_text(json.dumps({"name": "m@1", "version": 1, "engines": [
                        f"http://n:{i}" for i in range(2)]}))
            else:
                G.write_status(path.parent, "waiting", ready=0, threshold=8, policy_version=0)
        elif path.name == "STOP_ALGORITHM":
            G.write_status(path.parent, "ended", rc=0)

    def remove(self, *paths):
        for p in paths:
            Path(p).unlink(missing_ok=True)

    def spawn_autostop(self, env, logfile):
        self.ev("autostop")


@pytest.fixture
def env(tmp_path):
    ext = tmp_path / "ext" / "bin"
    ext.mkdir(parents=True)
    (ext / "harbor").write_text("#!/bin/sh\n")
    (ext / "harbor").chmod(0o755)
    return {"NAME": "t1", "MSL_STORE": str(tmp_path / "runs"), "EXPERIENCE_STORE": str(tmp_path / "exp"),
            "POOL_SPEC": str(REPO / "configs/pool/msl-pool-labsel-smoke-plat.json"),
            "HPCSB_FLEET_SPEC": str(REPO / "configs/sandboxhost/msl-fleet-labsel-smoke.json"),
            "RUN_CONFIG": str(REPO / "configs/runs/labsel-smoke.yaml"), "MSL_EXT_VENV": str(tmp_path / "ext"),
            "LAUNCH_POLL": "1", "ENGINE_WAIT": "20", "FLEET_WAIT": "20", "ALGO_WAIT": "20", "LEND_WAIT": "20",
            "PUSH_WAIT": "20", "REGISTER_WAIT": "20", "AUTO_STOP": "0", "SPOOL_LAB_ALPHA": "0.5", "HOME": str(tmp_path)}


def ctx(env, ops, **over):
    L = C.resolve({**env, **over})
    x = S.Ctx(L, ops, log=lambda m: None)
    return x


def seq(ops, keys):
    """Indices of the first call matching each key (a tuple prefix)."""
    out = []
    for k in keys:
        out.append(next(i for i, c in enumerate(ops.calls) if c[:len(k)] == k))
    return out


def test_up_all_runs_the_stages_in_order(env):
    ops = FakeOps()
    x = ctx(env, ops)
    S.up_all(x)
    idx = seq(ops, [("fleet", "start"), ("pool", "start"), ("pool", "wait"), ("qsub", "exp-t1"),
                    ("exp_create", "rollout-t1"), ("pool", "lend"), ("qsub", "trainer-t1"), ("touch", "START_ALGORITHM"),
                    ("touch", "GO"), ("qsub", "rollout-t1")])
    assert idx == sorted(idx), ops.calls
    assert [c for c in ops.calls if c[0] == "qsub"][-1][1] == "rollout-t1"    # the dispatcher is last
    st = StateFile(x.L.rollout_dir).load()
    assert set(st.stages) == set(S.ORDER) and st.exp_url == "http://svc:8740"
    assert st.exp_token_file.endswith("/runs/rollout-t1/token")
    # what each job gets
    eng = next(v for v in ops.jobs.values() if v["script"].endswith("backend.pbs"))["env"]
    assert eng["ALGORITHM_GATE"] == "1" and "src.experience.frontend" in eng["FRONTEND_CMD"]
    assert not any(k.startswith("SPOOL_LAB_") for k in eng) and eng["NUM_ROLLOUT"] == "3"
    cl = next(v for v in ops.jobs.values() if v["script"].endswith("rollout_client.sh"))["env"]
    assert (cl["DISPATCH_AGENT_KIND"], cl["CAPTURE"], cl["FWD_INCLUDE_LENT_TO"]) == ("external", "0", "msl-backend-t1")
    assert cl["DISPATCH_EXPERIENCE_TOKEN_FILE"] == st.exp_token_file and "LATEST_FILE" not in cl
    assert ops.created["rollout-t1"]["ready_policy"] == "lab_peers"


def test_nothing_is_lent_before_the_experience_stage(env):
    ops = FakeOps()
    x = ctx(env, ops)
    S.up_inference(x)
    assert not ops.lent and ("pool", "lend") not in ops.calls


@pytest.mark.parametrize("fail,over,stage", [
    ("fleet", {}, "inference"), ("pool", {}, "inference"), ("engine-never", {}, "trainer"),
    ("engine-dies", {}, "trainer")])
def test_health_gates_stop_the_sequence(env, fail, over, stage):
    ops = FakeOps(fleet_hosts=0 if fail == "fleet" else 1, pool_ok=fail != "pool",
                  engine={"engine-never": "never", "engine-dies": "dies"}.get(fail, "ok"))
    x = ctx(env, ops, **over)
    with pytest.raises(S.StageError):
        S.up_all(x)
    st = StateFile(x.L.rollout_dir).load()
    assert stage not in st.stages
    qsubs = [c[1] for c in ops.calls if c[0] == "qsub"]
    assert "rollout-t1" not in qsubs                     # never a dispatcher behind a failed gate
    if stage == "inference":
        assert qsubs == []                               # nor a service / trainer


def test_up_is_idempotent(env):
    ops = FakeOps()
    S.up_all(ctx(env, ops))
    n = len([c for c in ops.calls if c[0] == "qsub"])
    x = ctx(env, ops)
    x.adopt()
    S.up_all(x)
    assert len([c for c in ops.calls if c[0] == "qsub"]) == n     # service, trainer, client all healthy: no new jobs
    assert [c for c in ops.calls if c[:2] == ("pool", "lend")].__len__() == 1


def test_stage_order_is_enforced(env):
    x = ctx(env, FakeOps())
    with pytest.raises(S.StageError, match="up inference"):
        S.up_dispatch(x)
    with pytest.raises(S.StageError, match="up inference"):
        S.up_trainer(x)


def test_down_all_reverse_order_and_leftovers(env):
    ops = FakeOps()
    x = ctx(env, ops)
    S.up_all(x)
    ops.qsub(["-N", "rollout-t1-old", "x.sh"])    # leftovers of earlier launches, found by run name
    ops.qsub(["-N", "trainer-t1", "x.sh"])
    ops.qsub(["-N", "someone-else", "x.sh"])
    ops.calls.clear()
    x = ctx(env, ops)
    x.adopt()
    S.down_all(x, services=True)
    idx = seq(ops, [("qdel", "rollout-t1"), ("touch", "STOP_ALGORITHM"), ("qdel", "trainer-t1"), ("pool", "unlend"),
                    ("exp_metrics",), ("qdel", "exp-t1"), ("pool", "stop"), ("fleet", "stop")])
    assert idx == sorted(idx), ops.calls
    assert ("qdel", "rollout-t1-old") in ops.calls
    assert [c for c in ops.calls if c == ("qdel", "trainer-t1")].__len__() == 2
    assert ("qdel", "someone-else") not in ops.calls
    assert not ops.user_jobs().keys() - {j for j, v in ops.jobs.items() if v["name"] == "someone-else"}


def test_down_keeps_shared_services_by_default(env):
    ops = FakeOps()
    S.up_all(ctx(env, ops))
    x = ctx(env, ops)
    x.adopt()
    S.down_all(x)
    assert ("qdel", "exp-t1") not in ops.calls and ("pool", "stop") not in ops.calls
    assert ("pool", "unlend") in ops.calls


def test_dispatch_is_restartable_while_the_rest_runs(env):
    ops = FakeOps()
    x = ctx(env, ops)
    S.up_all(x)
    trainer = x.st.trainer_job
    S.down_dispatch(x, user="main")
    assert ops.job_state(trainer) == "R" and ops.service_up
    S.up_dispatch(x)
    second = x.st.clients["main"]
    assert ops.job_state(second) == "R" and [c[1] for c in ops.calls if c[0] == "qsub"].count("rollout-t1") == 2
    S.up_dispatch(x)                                  # live: no-op
    assert x.st.clients["main"] == second
    S.up_dispatch(x, restart=True)                    # replace the live one
    assert x.st.clients["main"] != second and ops.job_state(second) == "F"
    assert [c[1] for c in ops.calls if c[0] == "qsub"].count("trainer-t1") == 1


def test_second_user_streams_into_the_same_service(env):
    ops = FakeOps()
    x = ctx(env, ops)
    S.up_all(x)
    S.up_dispatch(x, user="u2")
    assert "rollout-t1-u2" in ops.created and ops.created["rollout-t1-u2"] == ops.created["rollout-t1"]
    cl = next(v for v in ops.jobs.values() if v["name"] == "rollout-t1-u2")["env"]
    assert cl["DISPATCH_EXPERIENCE_RUN"] == "rollout-t1-u2" and cl["DISPATCH_EXPERIENCE_URL"] == "http://svc:8740"
    assert cl["DISPATCH_EXPERIENCE_TOKEN_FILE"].endswith("/runs/rollout-t1-u2/token")
    assert set(x.st.clients) == {"main", "u2"}
    S.down_dispatch(x, user="u2")
    assert ops.job_state(x.st.clients["main"]) == "R"


def test_old_path_miles(env):
    ops = FakeOps()
    x = ctx(env, ops, TRAINER_KIND="miles", POOL_SPEC=str(REPO / "configs/pool/msl-pool-labsel-smoke.json"))
    S.up_all(x)
    qsubs = [(c[1], c[2]) for c in ops.calls if c[0] == "qsub"]
    assert qsubs == [("trainer-t1", "scripts/trainer.sh"), ("rollout-t1", "scripts/port/rollout_client.sh")]
    cl = ops.jobs[x.st.clients["main"]]["env"]
    assert cl["DISPATCH_AGENT_KIND"] == "installed" and cl["CAPTURE"] == "1" and cl["LATEST_FILE"].endswith("/LATEST")
    assert ("pool", "lend") not in ops.calls


def test_lora_without_lora_engines_refused_before_anything(env):
    ops = FakeOps()
    x = ctx(env, ops, LORA_RANK="16")          # a LoRA run on a pool without --enable-lora engines
    with pytest.raises(C.ConfigError, match="no LoRA engines"):
        S.up_all(x)
    assert ops.calls == []


LORA = {"POOL_SPEC": str(REPO / "configs/pool/msl-pool-q36-lend.json"),
        "RUN_CONFIG": str(REPO / "configs/runs/labsel-35b-smoke.yaml")}


def test_lora_trainer_stage_and_the_launch_adapter_push(env):
    """LoRA: the lent engines serve the base until the algorithm's first sampler save pushes adapter v1, so stage 3
    gates on the engines, and `up train --wait-ready` on training + adapter v1 on every lent engine."""
    ops = FakeOps(lora=True)
    x = ctx(env, ops, **LORA)
    S.up_inference(x); S.up_experience(x); S.up_trainer(x)
    eng = next(v for v in ops.jobs.values() if v["script"].endswith("backend.pbs"))["env"]
    assert (eng["LR"], eng["KL_COEF"], eng["ALGORITHM_GATE"]) == ("1e-05", "0.0", "1")
    S.up_train(x, wait_ready=True)
    S.up_dispatch(x)
    assert set(x.st.stages) == set(S.ORDER)


def test_lora_adapter_never_pushed_fails_the_train_gate(env):
    ops = FakeOps(lora=True, adapter="never")
    x = ctx(env, ops, **LORA)
    S.up_inference(x); S.up_experience(x); S.up_trainer(x)
    with pytest.raises(S.StageError, match="adapter v1"):
        S.up_train(x, wait_ready=True)


def test_launched_switches_win_over_a_later_shell(env):
    ops = FakeOps()
    S.up_all(ctx(env, ops))
    x = ctx(env, ops, TRAINER_KIND="miles")
    with pytest.raises(S.StageError, match="launched with TRAINER_KIND=platoon"):
        x.adopt()


def test_state_file_round_trip_and_legacy(tmp_path):
    sf = StateFile(tmp_path)
    st = State(name="n", trainer_kind="platoon", agent_kind="external", experience=True, capture=0,
               exp_token_file="/s/runs/r/token", trainer_job="12", clients={"main": "13", "u2": "14"},
               stages={"inference": 1.0})
    sf.save(st)
    assert sf.load() == st
    assert oct(sf.path.stat().st_mode & 0o777) == "0o600"
    legacy = sf.legacy.read_text()
    assert "CLIENT_JOB=13\n" in legacy and "TRAINER_BACKEND=platoon\n" in legacy
    sf.path.unlink()
    back = sf.load()   # older tools / launches: the KEY=VALUE file
    assert back.client_job == "13" and back.trainer_kind == "platoon" and back.experience is True
    old = State.from_legacy("CLIENT_JOB=1\nTRAINER_JOB=2\nPOOL_SPEC=/x\n")   # from before the new defaults
    assert (old.trainer_kind, old.experience, old.client_job) == ("miles", False, "1")
    with pytest.raises(AssertionError):
        State(pool_spec="api_key=abc").to_json()


def test_plan_lists_the_stages_with_their_readiness(env):
    lines = S.plan_lines(C.resolve(env))
    stages = [ln.split("up ", 1)[1].split(":")[0] for ln in lines if ln.strip()[:1].isdigit()]
    assert stages == list(S.ORDER)
    assert sum("ready when:" in ln for ln in lines) == 5 and "dispatch -> algorithm -> trainer" in lines[-1]


# --- the trainer algorithm's gates (src/experience/gate.py) -----------------------------------------------------------
class FakeClient:
    def __init__(self, cfg, pv=None, counts=(0,)):
        self.cfg, self.pv, self.counts, self.i = cfg, pv, list(counts), 0
        self.versions = []

    def run_info(self):
        return {"run": "r", "config": self.cfg, "policy_version": self.pv}

    def set_version(self, v):
        self.versions.append(v)

    def ready_count(self, consumer, pv):
        n = self.counts[min(self.i, len(self.counts) - 1)]
        self.i += 1
        return n


def _rc(name="e2-labsel-smoke.yaml"):
    """E2's smoke config (G = 1, B = 8 experiences); the task-groups smoke (labsel-smoke.yaml: G = 2, B = 4 groups)
    gates on 4 ready units and registers its group rule with the service run."""
    from src.experience import runconfig as RC
    return RC.load(REPO / "configs/runs" / name)


def test_gate_counts_units_of_a_group_run(tmp_path):
    from src.experience import runconfig as RC
    rc = _rc("labsel-smoke.yaml")
    assert RC.min_ready(rc) == 4 and RC.service_run_config(rc)["group_options"]["size"] == 2
    c = FakeClient(RC.service_run_config(rc), pv=None, counts=(1, 4))
    (tmp_path / "GO").touch()
    assert G.run_gates(c, rc, tmp_path, poll=0, log=lambda m: None, sleep=lambda s: None) == 4
    with pytest.raises(G.GateError, match="group_options"):   # a service run without the group rule is refused
        G.register(FakeClient({k: v for k, v in RC.service_run_config(rc).items() if k != "group_options"}), rc,
                   tmp_path, log=lambda m: None)


def test_gate_handshake_version_and_threshold(tmp_path):
    from src.experience import runconfig as RC
    rc = _rc()
    c = FakeClient(RC.service_run_config(rc), pv=None, counts=(0, 3, 3, 8))
    (tmp_path / "GO").touch()
    logs = []
    n = G.run_gates(c, rc, tmp_path, poll=0, log=logs.append, sleep=lambda s: None)
    assert n == 8 and c.versions == [0] and RC.min_ready(rc) == 8
    assert G.read_status(tmp_path)["status"] == "training"
    assert any("3/8 ready" in m for m in logs) and any("registered" in m for m in logs)
    c2 = FakeClient(RC.service_run_config(rc), pv=5, counts=(9,))
    assert G.register(c2, rc, tmp_path, log=lambda m: None) == 5 and c2.versions == [5]   # a resumed run keeps its


def test_gate_refuses_another_ready_policy(tmp_path):
    from src.experience import runconfig as RC
    rc = _rc()
    cfg = {**RC.service_run_config(rc), "max_staleness": 2}
    with pytest.raises(G.GateError, match="max_staleness"):
        G.register(FakeClient(cfg), rc, tmp_path, log=lambda m: None)


def test_gate_waits_for_go_and_times_out(tmp_path):
    rc = _rc()
    with pytest.raises(G.GateError):
        G.wait_go(tmp_path, poll=1, log=lambda m: None, sleep=lambda s: None, timeout=-1)
    from src.experience import runconfig as RC
    with pytest.raises(G.GateError, match="0/8"):
        G.wait_ready(FakeClient(RC.service_run_config(rc), counts=(0,)), tmp_path, "platoon", 0, 8, poll=0,
                     timeout=-1, log=lambda m: None, sleep=lambda s: None)


def test_autostop_tears_down_when_its_trainer_ends(env):
    ops = FakeOps()
    x = ctx(env, ops)
    S.up_all(x)
    job = x.st.trainer_job
    ops.jobs[job]["state"] = "F"
    calls = len(ops.calls)
    S.autostop(ctx(env, ops))
    assert ("qdel",) in [c[:1] for c in ops.calls[calls:]] or any(c[0] == "qdel" for c in ops.calls[calls:])


def test_autostop_of_a_replaced_trainer_exits_without_teardown(env):
    """`down trainer` + `up` replaced the watched trainer job: the old watcher must not tear the new run down."""
    ops = FakeOps()
    x = ctx(env, ops)
    S.up_all(x)
    old_watcher = ctx(env, ops)                 # started for the first trainer job
    first = old_watcher.st.trainer_job
    ops.jobs[first]["state"] = "F"              # the first trainer ended ...
    st = x.sf.load()
    st.trainer_job = "999"                      # ... and the run now has another one
    ops.jobs["999"] = {"name": "trainer-t1", "state": "R", "script": "backend.pbs", "env": {}}
    x.sf.save(st)
    calls = len(ops.calls)
    S.autostop(old_watcher)
    assert not any(c[0] == "qdel" for c in ops.calls[calls:])
    assert ops.jobs["999"]["state"] == "R"


def test_down_trainer_clears_the_job_so_its_watcher_exits(env):
    ops = FakeOps()
    x = ctx(env, ops)
    S.up_all(x)
    watcher = ctx(env, ops)
    S.down_trainer(ctx(env, ops))
    assert ctx(env, ops).st.trainer_job == ""
    calls = len(ops.calls)
    S.autostop(watcher)                         # its job ended, but the run no longer names it: no teardown
    assert not any(c[0] == "qdel" for c in ops.calls[calls:])


def test_down_all_survives_an_unreachable_experience_service(env):
    ops = FakeOps()
    x = ctx(env, ops)
    S.up_all(x)

    def gone(*a, **k):
        raise ConnectionRefusedError("service gone")
    ops.exp_metrics = gone
    S.down_all(ctx(env, ops), services=True)
    assert ("pool", "stop") in [c[:2] for c in ops.calls]     # the teardown went on to the pool
