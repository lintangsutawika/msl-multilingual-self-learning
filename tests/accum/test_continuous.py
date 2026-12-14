"""lab_runner continuous mode (MLE-bench Lite accum eval): plan_next budgets, and run_continuous keeping LAB_PARALLEL
experiments running until the time or step budget runs out."""
import importlib.util, sys, threading, time

import pytest

from tests.accum.test_lab_runner import SRC, stub_openhands


@pytest.fixture
def lr(monkeypatch):
    stub_openhands()
    spec = importlib.util.spec_from_file_location("lab_runner_cont", SRC / "lab_runner.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "lab_prompt", lambda instr, d, secs=None: f"prompt {secs}")
    return m


CFG = dict(parallel=4, total_seconds=1000.0, total_steps=500, exp_seconds=300.0, exp_iter=200, min_start_seconds=100.0,
           min_start_steps=20, stagger=0.0)


def test_plan_next(lr):
    assert lr.plan_next(0, 1000, 0, 0, 0, CFG) == (200, 300.0)
    assert lr.plan_next(0, 1000, 4, 0, 0, CFG) is None                    # no free slot
    assert lr.plan_next(950, 1000, 0, 0, 0, CFG) is None                  # too little time left
    assert lr.plan_next(0, 1000, 2, 100, 350, CFG) == (50, 300.0)         # steps cut to the unreserved budget
    assert lr.plan_next(0, 1000, 2, 100, 385, CFG) is None                # < min_start_steps unreserved
    assert lr.plan_next(800, 1000, 0, 0, 0, CFG) == (200, 140.0)          # time cut to what is left - 60 s


def test_run_continuous_step_budget(lr):
    """Each fake experiment uses its full step allowance: 500 steps = 200 + 200 + 100, then stop."""
    starts, lock = [], threading.Lock()

    def runner(tag, d, prompt, model, key, url, trial, logs, results, max_iter=None, max_seconds=None):
        with lock:
            starts.append((tag, max_iter))
        time.sleep(0.05)
        results[tag] = {"dir": str(d), "calls": max_iter}

    cfg = dict(CFG, parallel=2)
    order = lr.run_continuous("instr", "m", "k", "u", "t", None, {}, cfg=cfg, runner=runner, sleep=lambda s: time.sleep(0.01))
    assert order == ["exp01", "exp02", "exp03"]
    assert sorted(i for _, i in starts) == [100, 200, 200]


def test_run_continuous_time_budget_and_parallelism(lr):
    """Fake clock: each experiment takes 300 s; with 1000 s and min_start 100 s, slots refill until < 100 s remain."""
    now = [0.0]
    running, peak, lock = [0], [0], threading.Lock()

    def runner(tag, d, prompt, model, key, url, trial, logs, results, max_iter=None, max_seconds=None):
        with lock:
            running[0] += 1; peak[0] = max(peak[0], running[0])
        time.sleep(0.03)
        with lock:
            running[0] -= 1
        results[tag] = {"dir": str(d), "calls": 10}

    def sleep(s):  # the loop's poll: advance the fake clock by one experiment's length
        now[0] += 300.0
        time.sleep(0.05)

    order = lr.run_continuous("instr", "m", "k", "u", "t", None, {}, cfg=dict(CFG, total_steps=10_000),
                              runner=runner, clock=lambda: now[0], sleep=sleep)
    assert peak[0] <= 4
    assert len(order) >= 4                    # the first wave fills all 4 slots
    assert now[0] >= 900                      # stopped only when less than min_start_seconds remained


def test_runner_crash_counts_a_step(lr):
    """An experiment that crashes before reporting calls still uses budget (no endless restart loop)."""
    n = [0]

    def runner(tag, d, prompt, model, key, url, trial, logs, results, max_iter=None, max_seconds=None):
        n[0] += 1
        results[tag] = {"dir": str(d), "calls": 0}

    order = lr.run_continuous("i", "m", "k", "u", "t", None, {}, cfg=dict(CFG, total_steps=30, min_start_steps=20, parallel=1),
                              runner=runner, sleep=lambda s: time.sleep(0.001))
    assert 1 <= len(order) <= 11
