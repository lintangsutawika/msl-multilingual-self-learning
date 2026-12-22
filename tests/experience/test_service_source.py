"""E2 prerequisite: the LabCreditEstimator over the experience service (ServicePeerSource: facts only) gives the
advantages it gives over the run's files (LabRunSource, E1's parity-checked source), on c3plat1 as E0 ingested it; the
service's lab_peers readiness (a count) coincides with the estimator's decided cases; and the service package holds
no credit logic (it never imports lab_credit.credit / estimator)."""
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
G = "/groups/gai51740/aci18914wh/msl"
E0 = Path(f"{G}/experience/e0-c3plat1")
RUN = Path(f"{G}/runs/rollout-c3plat1")
pytestmark = pytest.mark.skipif(not (E0 / "experience.sqlite").exists() or not RUN.is_dir(),
                                reason="needs the E0 c3plat1 store and run")


def env(tmp):
    return dict(SPOOL_DIR=str(RUN / "spool"), SPOOL_TRIALS_DIR=str(RUN / "trials"), SPOOL_RECORDS_DIR=str(RUN / "records"),
                SPOOL_LAB_INDEX_DIR=str(RUN / "lab_index"), SPOOL_SEL_DIR=str(RUN / "selections"),
                SPOOL_TASKS_DIR=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle/tasks",
                SCORE_KEYS_DIR=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle/tasks",
                METRIC_DIRECTIONS=f"{G}/base/metric_directions_dojo_v2.json", SPOOL_MAX_STALENESS="4",
                SPOOL_LAB_MIN_PEERS="2", SPOOL_LAB_PEER_TIMEOUT="10800", LAB_VALIDATE="on",
                SPOOL_LAB_REWARD_SPLIT="val", SPOOL_LAB_ALPHA="0.5", SPOOL_LAB_FRONTIER_REF="topk",
                SPOOL_LAB_FRONTIER_K="5", SPOOL_LAB_NORMALIZE="1", SPOOL_LAB_SELECTOR="1", SPOOL_SEL_WEIGHT="1",
                SPOOL_SEL_NONOM_A="-0.1", SPOOL_MAX_TOKENS="131072", SPOOL_VERSION_SHIFT="-1", SPOOL_SEG_INDEX="off",
                SPOOL_STATE=str(tmp / "c.json"), SPOOL_LAB_FIXED=str(tmp / "f.json"))


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    from src.experience.store import Store

    d = tmp_path_factory.mktemp("e0") / "store"
    shutil.copytree(E0, d, ignore=shutil.ignore_patterns("service.json", "*.log"))
    s = Store(d, fsync=False)
    yield s
    s.close()


def test_service_source_equals_run_source(store, tmp_path):
    from src.experience.client import LocalClient
    from src.lab_credit.estimator import LabCreditEstimator, options_from_env
    from src.lab_credit.peers import run_source, service_source

    e = env(tmp_path)
    opts = options_from_env(e)
    client = LocalClient(store, "e0-c3plat1")
    svc = service_source(opts.rule(), client=client)
    files = run_source(opts.rule(), env=e)
    exps = [v["exp"] for v in store.experiences("e0-c3plat1", status="scored")]
    mt = max(v["outcome"]["finished_at"] for v in store.experiences("e0-c3plat1", status="scored"))
    n = same = 0
    for clock in (mt - 1800, mt + 60, mt + 86400):
        svc.set_clock(clock)
        files.set_clock(clock)
        a = LabCreditEstimator(None, opts, source=svc)
        b = LabCreditEstimator(None, opts, source=files)
        for x in exps:
            fx = files.experiment(x)
            if fx is None or fx.get("status") != "scored":
                continue
            ra, rb = a.advantage(x), b.advantage(x)
            n += 1
            assert ra[:2] == rb[:2], (x, clock, ra[:2], rb[:2])
            same += 1
    assert n > 40 and same == n


def test_ready_is_decided(store):
    """lab_peers readiness at a clock = peer_term decided for the experiment at that clock (no fallback force)."""
    from src.lab_credit.credit import peer_term

    run = "e0-c3plat1"
    cfg = store.run(run)["config"]["ready_options"]
    rows = store.experiences(run, kind="experiment", status="scored")
    mt = max(v["outcome"]["finished_at"] for v in rows)
    for now in (mt - 3600, mt - 600, mt + 60):
        ready = {x for x in store.ready(run, "probe", now=now) if store.view(run, x)["kind"] == "experiment"}
        for v in rows:
            if v["outcome"]["finished_at"] > now or v["n_steps"] == 0 or (v["end"] or {}).get("capture_gap"):
                continue
            done = sorted(({"trial": p["exp"], "t": p["t"], "finished": p["outcome"]["finished_at"]} for p in rows
                           if p["task"] == v["task"] and p["outcome"]["finished_at"] <= now), key=lambda d: d["trial"])
            R = {d["trial"]: 0.0 for d in done}
            dec = peer_term({"trial": v["exp"], "t": v["t"], "finished": v["outcome"]["finished_at"]}, done, now, R,
                            cfg["window"], cfg["min_peers"], cfg["peer_timeout"], 8) is not None
            assert (v["exp"] in ready) == dec, (v["exp"], now)


def test_service_holds_no_credit_logic():
    import subprocess

    code = ("import sys; sys.path.insert(0, %r); "
            "import src.experience.store, src.experience.service, src.experience.client, src.experience.payload, "
            "src.experience.metrics, src.experience.admin; "
            "bad = [m for m in ('src.lab_credit.credit', 'src.lab_credit.estimator', 'src.lab_credit.engine') "
            "if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)") % str(REPO)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
