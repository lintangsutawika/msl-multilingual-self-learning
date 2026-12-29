"""LabCredit on task groups (src/lab_credit/estimator.py group_advantage, _assign_group): the peer baseline is
leave-one-out, the mean over the group's OTHER finished members (stragglers never), optionally with the lifelong
same-task peers within the window (the episode itself never); the frontier term is unchanged; a selector keeps its own rule; a group unit's members are credited and frozen
per experience. Ungrouped experiences are credited exactly as before (test_estimator.py)."""
import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("platoon")

from test_estimator import FAKE_KEY, FakeSource  # noqa: E402

from src.lab_credit import credit as C  # noqa: E402
from src.lab_credit.estimator import LabCreditEstimator, LabCreditOptions  # noqa: E402


@pytest.fixture
def keys(tmp_path):
    d = tmp_path / "keys" / "tk" / "environment"
    d.mkdir(parents=True)
    (d / "score_key").write_bytes(FAKE_KEY)
    return str(tmp_path / "keys")


class GroupSource(FakeSource):
    def __init__(self, now=1000.0):
        super().__init__(now)
        self.groups = {}

    def group(self, gid):
        return self.groups.get(gid)


def world():
    s = GroupSource(now=1000.0)
    # group g: 4 slots, wave 0; g4 is a straggler (cancelled) even though an outcome came in
    for i, (r, fin) in enumerate([(0.8, 10), (0.2, 20), (0.5, 30), (0.9, 40)]):
        s.add(f"g{i + 1}", t=3 + i, R=r, finished=fin)
    s.groups["G0"] = {"grp": "G0", "task": "tk", "members": [
        {"exp": "g1", "wave": 0, "slot": 0, "state": "running", "status": "scored", "finished_at": 10, "kind": "experiment"},
        {"exp": "g2", "wave": 0, "slot": 1, "state": "ended", "status": "scored", "finished_at": 20, "kind": "experiment"},
        {"exp": "g3", "wave": 0, "slot": 2, "state": "running", "status": "scored", "finished_at": 30, "kind": "experiment"},
        {"exp": "g4", "wave": 0, "slot": 3, "state": "cancelled", "status": "scored", "finished_at": 40,
         "kind": "experiment"}]}
    # lifelong peers of the task: p0 within the window of g1 (t=3, window 2), p1 out of it
    s.add("p0", t=4, R=0.1, finished=5)
    s.add("p1", t=9, R=0.7, finished=6)
    return s


def est(src, keys, **o):
    o.setdefault("score_keys_dir", keys)
    o.setdefault("window", 2)
    return LabCreditEstimator(None, LabCreditOptions(**o), source=src)


def test_group_mean_only(keys):
    e = est(world(), keys, lifelong_peers=False)
    a, case, audit = e.group_advantage("g1", "G0")
    assert case == "group" and audit["group_members"] == ["g2", "g3"] and audit["lifelong"] == []
    assert a == pytest.approx(0.8 - (0.2 + 0.5) / 2)              # leave-one-out; alpha 0, no normalization: A = peer
    assert "g1" not in audit["peers"]
    assert (audit["wave"], audit["slot"]) == (0, 0)


def test_group_mean_plus_lifelong(keys):
    e = est(world(), keys)
    a, case, audit = e.group_advantage("g1", "G0")
    # p0 (t=4, |4-3| <= 2) joins; p1 (t=9) does not; g4 (a straggler) never; the group's own members are not re-counted
    assert case == "group+lifelong" and audit["lifelong"] == ["p0"]
    assert a == pytest.approx(0.8 - (0.2 + 0.5 + 0.1) / 3)
    assert audit["group_mean"] == pytest.approx(0.35) and "g1" not in audit["peers"]


def test_members_not_finished_as_of_take_are_out(keys):
    s = world()
    s.t_now = 25            # the take: g3 (30) has not finished yet
    e = est(s, keys, lifelong_peers=False)
    a, _, audit = e.group_advantage("g2", "G0")
    assert audit["group_members"] == ["g1"] and a == pytest.approx(0.2 - 0.8)


def test_frontier_term_unchanged(keys):
    s = world()
    s.snaps[("tk", 3)] = [0.3, 0.6, 0.5]
    e = est(s, keys, alpha=0.5, frontier_ref="topk", frontier_k=5, normalize=True, lifelong_peers=False)
    a, _, audit = e.group_advantage("g1", "G0")
    rf = C.frontier_ref("g1", [0.3, 0.6, 0.5], "topk", 5)
    F = C.frontier_term(0.8, rf, True, True)
    assert a == C.combine_advantage(0.8 - 0.35, F, 0.5, True, -0.1) and audit["F"] == F


def test_selector_member_keeps_its_rule(keys):
    s = world()
    s.add("sel1", kind="selector", t=4)
    s.sels["sel1"] = {"task": "tk", "t": 4, "candidates": ["g2", "g1"], "r_test": {"g1": 0.7, "g2": 0.4},
                      "nominee": "g1"}
    e = est(s, keys, selector=True)
    a, case, audit = e.group_advantage("sel1", "G0")
    assert (a, case) == (pytest.approx(0.7 - 0.4), "sel-differ") and audit["group"] == "G0"


def test_alone_in_its_group_falls_back(keys):
    s = world()
    s.groups["G1"] = {"grp": "G1", "task": "tk", "members": [
        {"exp": "g1", "wave": 1, "slot": 0, "state": "running", "status": "scored", "finished_at": 10,
         "kind": "experiment"}]}
    a, case, audit = est(s, keys, lifelong_peers=False, fallback_n=2).group_advantage("g1", "G1")
    # nothing else to average: today's fallback, the task's last 2 finished experiments other than g1 (by finish time)
    last = sorted([("p0", 5, 0.1), ("p1", 6, 0.7), ("g2", 20, 0.2), ("g3", 30, 0.5), ("g4", 40, 0.9)],
                  key=lambda x: x[1])[-2:]
    assert case == "group-fallback" and audit["peers"] == [x[0] for x in last]
    assert a == pytest.approx(0.8 - sum(x[2] for x in last) / 2)


def test_unknown_group_fails_alone(keys):
    from src.lab_credit.estimator import NotCreditable

    with pytest.raises(NotCreditable):
        est(world(), keys).group_advantage("g1", "nope")


def test_assign_a_group_unit_and_settle(keys):
    pytest.importorskip("tinker")
    from platoon.train.credit.api import CreditGroup
    from platoon.train.credit.runtime import assign_credit
    from platoon.train.policy.spec import MAIN
    from platoon.train.workflow.crediting import member_rollout

    from src.lab_credit.config import LabConfig
    from src.lab_credit.harness import StatsRecorder, collection_result
    from test_estimator import _seg

    cfg = LabConfig.from_env({}, check_reward_split=False)
    members = []
    for i, x in enumerate(["g1", "g2", "g3"]):
        r = collection_result([_seg(x, 2)], cfg, 3, "tk", x)
        r.experience_id, r.experience_group = x, "G0"
        members.append(member_rollout(i, r, MAIN, tagged=False))
    g = CreditGroup(task_id="G0/g1", label="tk", entry="lab", settings=None, members=members, policies={},
                    versions={}, stats=StatsRecorder())
    e = est(world(), keys, lifelong_peers=False)
    c = asyncio.run(assign_credit(e, g))
    import torch
    R = {"g1": 0.8, "g2": 0.2, "g3": 0.5}
    want = {x: R[x] - sum(r for y, r in R.items() if y != x) / 2 for x in R}   # leave-one-out
    for m, x in zip(g.members, ["g1", "g2", "g3"]):
        for smp in m.samples:
            adv, mask = smp.advantages, smp.mask
            assert bool((adv[mask > 0] == float(torch.tensor(want[x], dtype=adv.dtype))).all())
    assert len(c.samples) == 3
    assert e.state()["frozen"] == {}
    e.settle(g)
    frozen = e.state()["frozen"]
    assert set(frozen) == {"g1", "g2", "g3"} and all(v[1] == "group" for v in frozen.values())
    # a resume (or a later unit) reuses the frozen A
    assert e._credit("g1", "G0")[2] == {"reused": True}
    assert any("credit/lab/group/baseline_members" in s for s in g.stats.calls)
