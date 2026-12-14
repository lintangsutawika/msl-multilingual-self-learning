"""Selector dispatch in training: a task retiring after its quota queues ONE selector, launched once that visit's
experiments have finished; selector trial ids, candidate count, merge_selection (host-side, no experiment record),
launch flags and sel_index."""
import importlib, json, random, sys, types
from pathlib import Path

import pytest


@pytest.fixture
def dp(monkeypatch):
    monkeypatch.setenv("DISPATCH_LAB", "1"); monkeypatch.setenv("LAB_SELECTOR", "1")
    monkeypatch.setenv("DISPATCH_LAB_RECORD", "1"); monkeypatch.setenv("DISPATCH_LAB_SCHED", "1")
    sys.modules.pop("src.rollout.dispatch", None)
    m = importlib.import_module("src.rollout.dispatch")
    m.log = lambda msg: None
    return m


def test_retire_queues_one_selector_after_visit(dp):
    s = dp.LabScheduler(["a", "b"], inflight=4, per_task=4, quota=3, gap=0, rng=random.Random(0))
    q = dp.SelectorQueue()
    running, visit, now = set(), [], 0.0
    for i in range(3):
        t = s.pick({}, now); trial = f"{t}__0101000000x{i}"
        s.note(t, trial); running.add(trial); visit.append((t, trial)); now += 1
    assert len({t for t, _ in visit}) == 1           # one active task (4 in flight / 4 per task)
    # the 4th pick retires the task(s) that reached the quota
    s.pick({}, now)
    ret = s.pop_retired()
    assert ret and all(len(trs) == 3 for _, trs in ret)
    task, trials = ret[0]
    q.add(ret)
    assert q.ready(running) is None                  # its experiments are still running
    for tr in trials[:-1]:
        running.discard(tr)
    assert q.ready(running) is None
    running.discard(trials[-1])
    assert q.ready(running) == task                  # all finished: exactly one selector
    assert q.ready(running) is None
    assert s.pop_retired() == []


def test_selector_ids(dp):
    assert dp.is_selector("titanic__1213101010sel3")
    assert not dp.is_selector("titanic__1213101010x12") and not dp.is_selector("sel__1213101010r0")


def test_sel_candidates(dp, tmp_path):
    a = tmp_path / "rec"
    for i, (st, sc) in enumerate([("submitted", 0.5), ("submitted", None), ("no-submission", None), ("submitted", 0.7)]):
        (a / f"e{i}").mkdir(parents=True)
        (a / f"e{i}" / "record.json").write_text(json.dumps({"status": st, "score": sc}))
    assert dp.sel_candidates(a) == 2


def test_merge_selection(dp, tmp_path):
    a = types.SimpleNamespace(run_dir=tmp_path / "run", jobs_dir=tmp_path / "run" / "trials")
    trial = "titanic__1213101010sel1"
    (a.run_dir / "sel_index").mkdir(parents=True)
    (a.run_dir / "sel_index" / f"{trial}.json").write_text(json.dumps({"task": "titanic", "t": 7}))
    ag = a.jobs_dir / trial / "x" / "agent"; ag.mkdir(parents=True)
    (ag / "selection.json").write_text(json.dumps({"candidates": [{"id": "e1", "score": 0.8}, {"id": "e2", "score": 0.7}],
                                                   "best_val": "e1", "nominee": "e2", "reason": "r"}))
    (a.run_dir / "record_snapshots" / trial).mkdir(parents=True)
    out = dp.merge_selection(trial, a)
    stored = json.loads((a.run_dir / "selections" / f"{trial}.json").read_text())
    assert stored == out and stored["task"] == "titanic" and stored["t"] == 7 and stored["nominee"] == "e2"
    assert not (a.run_dir / "record_snapshots" / trial).exists()
    assert not (a.run_dir / "records").exists()      # not an experiment record, no stub


def test_launch_selector_flags(dp, tmp_path, monkeypatch):
    calls = []
    real = dp.subprocess.Popen

    def fake(cmd, **kw):  # only the harbor launch is faked (snapshot's cp -al runs for real)
        if cmd[0] != "timeout":
            return real(cmd, **kw)
        calls.append(cmd)
        return types.SimpleNamespace()
    monkeypatch.setattr(dp.subprocess, "Popen", fake)
    run = tmp_path / "run"; (run / "records" / "titanic" / "e1").mkdir(parents=True)
    (run / "records" / "titanic" / "e1" / "record.json").write_text("{}")
    tasks = tmp_path / "tasks"; (tasks / "titanic" / "environment" / "public").mkdir(parents=True)
    a = types.SimpleNamespace(run_dir=run, tasks_dir=str(tasks), model="m", agent="x", max_iterations=10,
                              condenser_max_events=0, terminal_max_timeout=0, llm_timeout=0, agent_timeout_multiplier=0,
                              jobs_dir=run / "trials", trial_timeout=100, sock_dir=tmp_path)
    ep = {"RELAY_URL": "http://r", "RELAY_SECRET": "s", "AGENT_URL": "http://a"}
    (tmp_path / "logs").mkdir()
    dp.launch("titanic", "titanic__1213101010sel1", ep, a, tmp_path / "logs", selector=True)
    dp.launch("titanic", "titanic__1213101010x1", ep, a, tmp_path / "logs")
    sel_cmd, exp_cmd = calls
    assert "LAB_MODE=selector" in sel_cmd and "LAB_MODE=selector" not in exp_cmd
    assert "LAB_SELECTOR=1" in sel_cmd
    assert (run / "sel_index" / "titanic__1213101010sel1.json").is_file()
    assert not (run / "lab_index" / "titanic__1213101010sel1.json").exists()   # not an experiment for the spool
    assert (run / "lab_index" / "titanic__1213101010x1.json").is_file()
    assert json.loads((run / "sel_index" / "titanic__1213101010sel1.json").read_text())["t"] == 1
