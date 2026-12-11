"""LabScheduler: active set size, per-task cap, stagger gap, quota rotation, every task visited."""
import random

from src.rollout.dispatch import LabScheduler


def test_scheduler():
    tasks = [f"t{i}" for i in range(10)]
    s = LabScheduler(tasks, inflight=8, per_task=4, quota=6, gap=100, rng=random.Random(0))
    assert s.n_active == 2
    inflight, now, started = {}, 0.0, []
    first = s.pick(inflight, now); inflight[first] = 1
    second = s.pick(inflight, now); inflight[second] = 1
    assert first != second and s.pick(inflight, now) is None         # both inside their gap
    now = 100
    x = s.pick(inflight, now); inflight[x] += 1; y = s.pick(inflight, now); inflight[y] += 1
    assert {x, y} == {first, second}
    for k in range(2, 4):
        now = 100 * k
        for _ in range(2):
            t = s.pick(inflight, now); inflight[t] += 1
    assert inflight == {first: 4, second: 4} and s.pick(inflight, 10_000) is None   # per-task cap
    # finishing and continuing: quota 6 retires a task, a new one comes in; over time all tasks are visited
    seen, now = set(), 1000.0
    for _ in range(400):
        now += 100
        for t in list(inflight):
            if inflight[t]:
                inflight[t] -= 1
        t = s.pick(inflight, now)
        if t:
            inflight[t] = inflight.get(t, 0) + 1
            seen.add(t)
        assert len(s.active) <= 2
    assert seen == set(tasks)
