"""E0: the agent's stream and the Harbor plugin's outcomes (the rewards path), on synthetic and real (c3plat1) trials."""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.experience.client import LocalClient  # noqa: E402
from src.experience.store import Store  # noqa: E402
from src.experience.stream import ExperienceStream  # noqa: E402

G = "/groups/gai51740/aci18914wh/msl"


def calls(n=9):
    out, full = [], []
    for i in range(n):
        prompt = full + [i, i + 1] if i % 4 else [7, 7, i]
        resp = [100 + i, 200 + i]
        out.append({"id": f"c{i}", "ts": 10.0 + i, "prompt_token_ids": prompt, "response_token_ids": resp,
                    "response_logprobs": [-0.1, -0.2], "ids_logprobs_aligned": True, "weight_version": 2,
                    "finish_reason": "stop", "usage_id": "agent"})
        full = prompt + resp
    return out


@pytest.fixture
def client(tmp_path):
    s = Store(tmp_path / "s", fsync=False)
    s.create_run("r", {})
    yield LocalClient(s, "r")
    s.close()


def test_stream_roundtrip(client):
    st = ExperienceStream(client, "trialA", {"task": "T", "kind": "experiment", "t": 3}, batch=3, interval=0.05)
    cs = calls()
    for c in cs:
        st.on_call(c)
    got = st.close("submit")
    assert got["sent"] == len(cs) and got["end"]["capture_gap"] is False
    steps = client.store.read_steps("r", "trialA")
    assert [s["call_id"] for s in steps] == [c["id"] for c in cs]
    assert [s["prompt_token_ids"] for s in steps] == [c["prompt_token_ids"] for c in cs]


class Down:
    def __getattr__(self, name):
        def fail(*a, **k):
            raise ConnectionError("service down")
        return fail


def test_stream_service_down_never_blocks():
    st = ExperienceStream(Down(), "x", {"task": "T"}, interval=0.01)
    for c in calls(3):
        st.on_call(c)
    t0 = time.time()
    got = st.close("agent", timeout=10)
    assert "failed" in got and time.time() - t0 < 10


def fake_event(trials_dir: Path, trial_name: str, rewards=None, exc=None):
    from datetime import datetime, timezone
    vr = SimpleNamespace(rewards=rewards) if rewards is not None else None
    res = SimpleNamespace(verifier_result=vr, exception_info=exc, finished_at=datetime.now(timezone.utc))
    return SimpleNamespace(config=SimpleNamespace(trials_dir=trials_dir, trial_name=trial_name), result=res,
                           task_name="task-x")


def plugin(client, **kw):
    pytest.importorskip("harbor")
    from src.experience.harbor_plugin import ExperiencePlugin

    p = ExperiencePlugin.__new__(ExperiencePlugin)
    p.client, p.mode, p.lab_env, p.backfill_steps, p._lab = client, kw.get("mode", "plain"), kw.get("lab_env"), \
        kw.get("backfill_steps", True), None
    return p


def test_plugin_plain(client, tmp_path):
    p = plugin(client)
    p.post(fake_event(tmp_path / "job", "t1", rewards={"reward": 0.75}))
    p.post(fake_event(tmp_path / "job", "t2", exc=SimpleNamespace(exception_type="AgentTimeoutError")))
    p.post(fake_event(tmp_path / "job", "t3"), cancelled=True)
    o = {x: client.experience(x)["outcome"] for x in ("t1", "t2", "t3")}
    assert o["t1"]["status"] == "scored" and o["t1"]["reward"] == 0.75
    assert o["t2"]["status"] == "timeout" and o["t3"]["status"] == "cancelled"


def test_plugin_backfills_from_trial_dir(client, tmp_path):
    pytest.importorskip("harbor")
    from src.lab_credit.trials import to_trajectory
    from src.experience.harbor_plugin import backfill

    tdir = tmp_path / "trials" / "trialB" / "h1"
    (tdir / "agent" / "trajectories").mkdir(parents=True)
    cs = [dict(c, trial="trialB") for c in calls()]
    (tdir / "agent" / "trajectories" / "exp.json").write_text(json.dumps(to_trajectory(cs, "trialB", "exp")))
    st = ExperienceStream(client, "trialB", {"task": "T", "kind": "experiment", "t": 0}, interval=0.01)
    for c in cs[:4]:  # the stream died after 4 calls
        st.on_call(c)
    st._stop.set(); st._t.join()
    assert client.experience("trialB")["n_steps"] == 4
    assert backfill(client, tdir, "trialB") == len(cs) - 4
    steps = client.store.read_steps("r", "trialB")
    assert [s["call_id"] for s in steps] == [c["id"] for c in cs]
    assert client.experience("trialB")["end"]["capture_gap"] is False


@pytest.mark.skipif(not Path(f"{G}/runs/rollout-c3plat1").is_dir(), reason="needs the c3plat1 run")
def test_plugin_lab_outcomes_match_experiments(client, tmp_path):
    """On c3plat1's real trials: the plugin's statuses = LabCredit.experiments()' set (scored iff an experiment)."""
    from src.lab_credit import LabConfig, LabCredit
    from src.experience.outcomes import lab_outcome

    run = Path(f"{G}/runs/rollout-c3plat1")
    env = dict(SPOOL_DIR=str(run / "spool"), SPOOL_TRIALS_DIR=str(run / "trials"), SPOOL_RECORDS_DIR=str(run / "records"),
               SPOOL_LAB_INDEX_DIR=str(run / "lab_index"), SPOOL_SEL_DIR=str(run / "selections"),
               SPOOL_TASKS_DIR=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle/tasks",
               SCORE_KEYS_DIR=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle/tasks",
               METRIC_DIRECTIONS=f"{G}/base/metric_directions_dojo_v2.json", LAB_VALIDATE="on",
               SPOOL_LAB_REWARD_SPLIT="val", SPOOL_LAB_SELECTOR="1", SPOOL_SEG_INDEX="off",
               SPOOL_STATE=str(tmp_path / "c.json"), SPOOL_LAB_FIXED=str(tmp_path / "f.json"))
    lab = LabCredit(LabConfig.from_env(env), log=lambda m: None)
    want = {e["trial"] for e in lab.experiments()}
    lab2 = LabCredit(LabConfig.from_env(env), log=lambda m: None)
    got = {}
    for f in sorted((run / "lab_index").glob("*.json")):
        r = lab_outcome(lab2, f.stem, index_file=f)
        if r is not None:
            got[f.stem] = r[1]["status"]
    assert {t for t, s in got.items() if s == "scored"} == want
    sel = {f.stem: lab_outcome(lab2, f.stem)[1]["status"] for f in sorted((run / "selections").glob("*.json"))}
    lab.cfg.sel_on = True
    lab.selector_eligible(set(), 0)
    assert {t for t, s in sel.items() if s == "scored"} == {t for t, r in lab.sel_raw.items() if "skip" not in r}
