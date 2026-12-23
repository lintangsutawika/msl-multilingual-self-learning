"""Stage 0: ATIF writing (per-conversation trajectories with exact tokens + the root's subagent refs, validated by
Harbor's own models), the record store (concurrent appends from N processes: ids unique, seq dense, snapshots never
see a half-written record), the LabAgent config resolution and the dispatcher's external command line (no key)."""
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def fake_calls():
    return [{"id": "c1", "ts": 100.0, "t0": 99.0, "usage_id": "default", "weight_version": 3,
             "weight_version_source": "engine", "prompt_token_ids": [1, 2], "response_token_ids": [3, 4],
             "response_logprobs": [-0.1, -0.2], "ids_logprobs_aligned": True, "finish_reason": "tool_calls",
             "usage": {"prompt_tokens": 2, "completion_tokens": 2, "cached_tokens": 0}, "assistant_content": "",
             "reasoning_content": "hmm", "tool_calls": [{"id": "t1", "function": {"name": "terminal",
                                                                                  "arguments": '{"command": "ls"}'}}]},
            {"id": "c2", "ts": 102.0, "t0": 101.0, "usage_id": "condenser", "weight_version": 3,
             "prompt_token_ids": [9], "response_token_ids": [8], "response_logprobs": [-0.3],
             "ids_logprobs_aligned": True, "finish_reason": "stop", "usage": {}, "assistant_content": "summary",
             "tool_calls": []}]


def events():
    from datetime import datetime
    ts = lambda x: datetime.fromtimestamp(x).isoformat()
    return [type("SystemPromptEvent", (), {"timestamp": ts(98), "system_prompt": "SYS"})(),
            type("MessageEvent", (), {"timestamp": ts(98.5), "source": "user",
                                      "llm_message": SimpleNamespace(content=[SimpleNamespace(text="do it")])})(),
            type("ObservationEvent", (), {"timestamp": ts(100.5), "source": "environment", "tool_call_id": "t1",
                                          "to_llm_message": lambda self: SimpleNamespace(
                                              content=[SimpleNamespace(text="a.py\nb.py")])})(),
            type("MessageEvent", (), {"timestamp": ts(103), "source": "user",
                                      "llm_message": SimpleNamespace(content=[SimpleNamespace(text="nudge")])})()]


def test_conversation_and_root_trajectory_validate(tmp_path):
    from harbor.models.trajectories import Trajectory
    from src.agents import atif
    ev = events()
    d = atif.conversation_trajectory("T/exp01", fake_calls(), ev, {"kind": "experiment", "tag": "exp01",
                                                                   "session": "T.exp01", "t": 0}, "litellm_proxy/q", True)
    Trajectory.model_validate(d)
    srcs = [s["source"] for s in d["steps"]]
    assert srcs == ["system", "user", "agent", "agent", "user"]
    a = d["steps"][2]
    assert a["metrics"]["prompt_token_ids"] == [1, 2] and a["metrics"]["logprobs"] == [-0.1, -0.2]
    assert a["metrics"]["extra"]["call_id"] == "c1" and a["metrics"]["extra"]["aligned"]
    assert a["observation"]["results"][0]["content"] == "a.py\nb.py" and a["llm_call_count"] == 1
    assert d["steps"][3]["metrics"]["extra"]["usage_id"] == "condenser"
    atif.write_json(tmp_path / "trajectories" / "exp01.json", d)
    root = atif.root_trajectory("T", "the task", [{"tag": "exp01", "kind": "experiment", "trajectory_id": "T/exp01",
                                                   "path": "trajectories/exp01.json", "ts": 99.0, "result": {"x": 1}}],
                                {"mode": "lab", "t": 0}, "litellm_proxy/q")
    Trajectory.model_validate(root)
    ref = root["steps"][1]["observation"]["results"][0]["subagent_trajectory_ref"][0]
    assert ref == {"trajectory_id": "T/exp01", "trajectory_path": "trajectories/exp01.json"}
    assert root["steps"][1]["llm_call_count"] == 0 and "metrics" not in root["steps"][1]
    off = atif.conversation_trajectory("T/x", fake_calls(), [], {"session": "T"}, None, False)
    assert "prompt_token_ids" not in off["steps"][0]["metrics"]
    # TrialScan reads back what the writer wrote, in the spool's shape
    from src.lab_credit.trials import trajectory_calls
    back = trajectory_calls(json.loads((tmp_path / "trajectories" / "exp01.json").read_text()))
    assert [c["id"] for c in back] == ["c1", "c2"] and back[0]["response_logprobs"] == [-0.1, -0.2]
    assert back[0]["trial"] == "T.exp01" and back[1]["weight_version"] == 3


def _appender(root, k, n, q):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.agents.record_store import RecordStore
    st = RecordStore(root)
    out = []
    for i in range(n):
        src = Path(root).parent / f"src-{k}-{i}"
        (src / "code").mkdir(parents=True)
        (src / "code" / "m.py").write_text("x" * 1000)
        (src / "record.json").write_text(json.dumps({"id": f"r{k}x{i}", "status": "submitted", "tag": "exp"}))
        rec = st.append("task", src, f"trial{k}", i)
        out.append(rec["seq"])
    q.put(out)


def test_record_store_concurrent_appends(tmp_path):
    from src.agents.record_store import RecordStore
    root = tmp_path / "store"
    q = mp.Queue()
    procs = [mp.Process(target=_appender, args=(str(root), k, 10, q)) for k in range(6)]
    for p in procs:
        p.start()
    st = RecordStore(root)
    seen = []
    while any(p.is_alive() for p in procs):
        t, ids, dirs = st.load("task")
        for d in dirs:                                       # a listed record is always complete
            assert json.loads((d / "record.json").read_text())["seq"] >= 1 and (d / "code" / "m.py").is_file()
        seen.append(t)
        time.sleep(0.01)
    for p in procs:
        p.join()
    seqs = sorted(x for _ in procs for x in q.get())
    assert seqs == list(range(1, 61))                        # dense, unique
    t, ids, _ = st.load("task")
    assert t == 60 and len(set(ids)) == 60 and (root / "task" / "seq").read_text() == "60"
    assert seen == sorted(seen)                              # snapshots only grow
    src = tmp_path / "src-0-0"
    assert st.append("task", src, "trial0", 0) is None       # idempotent by id
    stage = tmp_path / "stage"
    (root / "task" / "r0x0" / "keep").mkdir()
    (root / "task" / "r0x0" / "keep" / "ckpt.bin").write_bytes(b"0" * 10)
    t2, ids2 = st.stage_snapshot("task", stage)
    assert t2 == 60 and not (stage / "r0x0" / "keep").exists() and (stage / "r0x0" / "code" / "m.py").is_file()


def test_private_from_trials_equals_merge(tmp_path):
    """No private.json: the trials' grade.json join gives what lab_record.merge would have stored."""
    from src.agents.record_store import RecordStore
    from src.lab_credit.trials import private_from_trials
    from src.rollout.lab_record import merge
    trials = tmp_path / "trials"
    grades = {"exp": {"score": 0.8, "valid": True, "reward": {"val": 0.3, "test": 0.4}, "val_score": 0.7,
                      "val_valid": True}}
    for k, st in enumerate(("submitted", "no-submission")):
        d = trials / f"task__{k}" / "x"
        (d / "verifier").mkdir(parents=True)
        (d / "verifier" / "grade.json").write_text(json.dumps({"experiments": grades}))
        r = d / "agent" / "records" / f"id{k}"
        r.mkdir(parents=True)
        (r / "record.json").write_text(json.dumps({"id": f"id{k}", "status": st, "tag": "exp", "score": 0.5,
                                                   "sha256": "h", "trial": f"task__{k}"}))
        merge(tmp_path / "old" / "task", trials / f"task__{k}", f"task__{k}", t=k, log=lambda *a: None)
        RecordStore(tmp_path / "new").append("task", r, f"task__{k}", k)
    old = json.loads((tmp_path / "old" / "task" / "private.json").read_text())
    new = private_from_trials(trials, tmp_path / "new" / "task")
    assert new == old


def test_resolve_config_and_dispatch_cmd(tmp_path, monkeypatch):
    from src.agents.lab_openhands_agent import resolve_config
    c = resolve_config({"mode": "lab", "preset": "deep", "exp_max_seconds": 900, "sel_top_m": "5",
                        "condenser_max_events": 120}, environ={"LAB_PARALLEL": "3", "LAB_VALIDATE_CAP": "5"})
    assert c["LAB_CONTINUOUS"] == "1" and c["LAB_EXP_MAX_SECONDS"] == "900" and c["LAB_PARALLEL"] == "3"
    assert c["LAB_EXP_MAX_ITER"] == "500" and c["LAB_THREADS"] == str(20 // 3) and c["LAB_SEL_TOP_M"] == "5"
    assert c["CONDENSER_MAX_EVENTS"] == "120" and c["LAB_VALIDATE_CAP"] == "5" and c["LAB_TOKENS_EXT"] == "0"
    e = resolve_config({"mode": "experiment"}, environ={"LAB_CONTINUOUS": "1"})
    assert "LAB_CONTINUOUS" not in e and e["LAB_TOKENS_EXT"] == "1" and e["LAB_MODE_EXT"] == "experiment"
    s = resolve_config({"mode": "selector", "tokens": "off"}, environ={})
    assert s["LAB_MODE"] == "selector" and s["LAB_TOKENS_EXT"] == "0"
    with pytest.raises(ValueError):
        resolve_config({"preset": "huge"}, environ={})
    z = resolve_config({"mode": "lab", "terminal_max_timeout": 0}, environ={"LLM_TIMEOUT": "0", "CONDENSER_MAX_EVENTS": "120"})
    assert "LLM_TIMEOUT" not in z and "TERMINAL_MAX_TIMEOUT" not in z and z["CONDENSER_MAX_EVENTS"] == "120"
    monkeypatch.setenv("DISPATCH_LAB", "1")
    monkeypatch.setenv("DISPATCH_AGENT_KIND", "external")
    monkeypatch.setenv("SANDBOX", "hpcsb")
    monkeypatch.setenv("DISPATCH_LAB_RECORD", "0")
    import importlib
    import sys
    sys.modules.pop("src.rollout.dispatch", None)
    d = importlib.import_module("src.rollout.dispatch")
    a = SimpleNamespace(model="qwen3.5-9B", run_dir=tmp_path, jobs_dir=tmp_path / "trials", condenser_max_events=120,
                        terminal_max_timeout=1800, llm_timeout=0, agent_timeout_multiplier=1.5)
    ep = {"RELAY_URL": "http://127.0.0.1:4242", "RELAY_SECRET": "SECRET-KEY"}
    cmd = d.external_cmd("spooky", "spooky__1r0", ep, a, False, tmp_path / "t", {"LAB_CONTINUOUS": "1", "LAB_PARALLEL": "2",
                                                                               "LAB_MEMORY_MB": "1024"}, [])
    s = " ".join(cmd)
    assert "SECRET-KEY" not in s and d.EXT_AGENT in cmd and str(d.EXT_VENV / "bin" / "harbor") == cmd[0]
    assert "mode=lab" in s and "parallel=2" in s and "base_url=http://127.0.0.1:4242" in s and "session=spooky__1r0" in s
    sys.modules.pop("src.rollout.dispatch", None)


def test_task_from_trial_config(tmp_path):
    from src.agents.lab_openhands_agent import task_from_trial_config
    (tmp_path / "config.json").write_text(json.dumps({"task": {"path": "/x/tasks/nomad2018-predict-transparent-conductors/"}}))
    assert task_from_trial_config(tmp_path) == "nomad2018-predict-transparent-conductors"
    assert task_from_trial_config(tmp_path / "none") is None


def test_crash_guard_backs_off_and_gives_up():
    from src.agents.lab_openhands_agent import CrashGuard
    slept = []
    g = CrashGuard(limit=3, base=60, cap=900, give_up=6, sleep=slept.append, log=lambda m: None)
    crash, ok = {"ended_by": "crash", "status": "error: x"}, {"ended_by": "submit", "status": "ok"}
    for _ in range(2):
        g.record(crash)
        g.before_start()
    assert slept == [] and not g.give_up                 # under the limit: no wait
    g.record(crash); g.before_start()
    g.record(crash); g.before_start()
    assert slept == [60.0, 120.0]                        # doubling from the limit on
    g.record(ok)
    assert g.streak == 0 and g.wait_s() == 0.0           # one good experiment resets it
    for _ in range(6):
        g.record(crash)
    assert g.give_up and g.wait_s() == 480.0 and g.total == 10
    g2 = CrashGuard(limit=1, base=60, cap=900, give_up=0, sleep=slept.append, log=lambda m: None)
    for _ in range(9):
        g2.record({"status": "error: y"})
    assert g2.wait_s() == 900.0 and not g2.give_up       # capped; give_up=0 never stops
    import time as _t
    g2.before_start(deadline=_t.time() + 5)             # never waits past the run's deadline
    assert slept[-1] <= 5.0
