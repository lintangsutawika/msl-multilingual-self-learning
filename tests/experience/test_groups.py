"""Task groups in the experience service (src/experience/groups.py, store.py): the readiness rule (m of G, grace, hard
cap, drop), each group held until close + grace or until every member ended and then claimed once, whole; stragglers
(named, acknowledged, never claimed, never peers); the metrics; and that a run without groups is handed out exactly as
before (G = 1 parity)."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.experience.client import LocalClient  # noqa: E402
from src.experience.groups import GroupRule, Member, evaluate  # noqa: E402
from src.experience.store import Store  # noqa: E402

RULE = GroupRule(size=4, min_finished=3, straggler_grace_s=100.0, max_s=1000.0)


# --- the pure rule ----------------------------------------------------------------------------------------------------
def M(exp, fin=None, trainable=True, state="running", ended=None):
    return Member(exp, state, fin, trainable and fin is not None, ended)


def test_closes_at_m_of_g_then_grace_then_stragglers():
    ms = [M("a", 10), M("b", 20), M("c"), M("d")]
    assert evaluate(RULE, 0.0, ms, 25).state == "open"           # 2 of 4
    ms[2] = M("c", 30)
    v = evaluate(RULE, 0.0, ms, 31)
    assert (v.state, v.closed_at, v.reason, v.kept, v.deadline, v.stragglers, v.ready_at) == (
        "closed", 30, "min_finished", 3, 130, [], 130)                # held until close + grace (d still runs)
    assert evaluate(RULE, 0.0, ms, 129.9).stragglers == []        # within the grace
    assert evaluate(RULE, 0.0, ms, 130).stragglers == ["d"]       # past it
    ms[3] = M("d", 140)                                           # an outcome stamped after the deadline
    assert evaluate(RULE, 0.0, ms, 150).stragglers == ["d"]
    ms[3] = M("d", 120)                                           # within the grace: a member, ready once all ended
    v = evaluate(RULE, 0.0, ms, 150)
    assert v.stragglers == [] and v.ready_at == 120


def test_close_time_is_the_facts_not_the_clock():
    ms = [M("a", 10), M("b", 20), M("c", 30), M("d", 40)]
    assert evaluate(RULE, 0.0, ms, 10_000).closed_at == 30        # the m-th trainable finish, whenever evaluated


def test_untrainable_finishes_do_not_count():
    ms = [M("a", 10), M("b", 20, trainable=False), M("c", 30, trainable=False), M("d")]
    assert evaluate(RULE, 0.0, ms, 500).state == "open"
    ms[3] = M("d", 600)                                           # every member over: closes, keeps 2 (>= min(2, m))
    v = evaluate(RULE, 0.0, ms, 601)
    assert (v.state, v.reason, v.kept) == ("closed", "all_ended", 2)


def test_hard_cap_keeps_two_or_drops():
    two = [M("a", 10), M("b", 20), M("c"), M("d")]
    v = evaluate(RULE, 0.0, two, 1000)
    assert (v.state, v.reason, v.kept, v.closed_at) == ("closed", "max_s", 2, 1000)
    assert evaluate(RULE, 0.0, two, 1100).stragglers == ["c", "d"]   # the grace applies after the cap too
    one = [M("a", 10), M("b"), M("c"), M("d")]
    v = evaluate(RULE, 0.0, one, 1000)
    assert (v.state, v.kept) == ("dropped", 1)
    ended_empty = [M("a", ended=5, state="ended"), M("b", ended=6, state="ended"), M("c", 7, trainable=False),
                   M("d", ended=8, state="ended")]
    assert evaluate(RULE, 0.0, ended_empty, 9).state == "dropped"


def test_small_groups_and_rule_checks():
    r = GroupRule(size=2, min_finished=1, straggler_grace_s=10, max_s=100)
    v = evaluate(r, 0.0, [M("a", 5), M("b")], 6)
    assert (v.state, v.kept, v.deadline) == ("closed", 1, 15)
    assert r.min_keep == 1 and RULE.min_keep == 2
    with pytest.raises(ValueError):
        GroupRule(size=4, min_finished=5)
    with pytest.raises(ValueError):
        GroupRule(size=0)


def test_skipped_members_count_as_ended():
    ms = [M("a", 10), M("b", 20), M("c", state="skipped", ended=3), M("d", 25, trainable=False)]
    v = evaluate(RULE, 0.0, ms, 30)
    assert (v.state, v.reason, v.kept) == ("closed", "all_ended", 2)


# --- the store ------------------------------------------------------------------------------------------------------
GOPT = {"size": 4, "min_finished": 3, "straggler_grace_s": 100.0, "max_s": 1000.0}


@pytest.fixture
def st(tmp_path):
    s = Store(tmp_path / "store", fsync=False)
    s.create_run("r", {"version_shift": 0, "max_staleness": 100, "clock": "client", "ready_policy": "lab_peers",
                       "ready_options": {"window": 4, "min_peers": 2, "peer_timeout": 10800},
                       "group_options": GOPT})
    yield s, LocalClient(s, "r")
    s.close()


def ingest(c, exp, task="T", t=0, fin=None, status="scored", reward=0.5, kind="experiment", ts=1.0, **meta):
    c.open(exp, task=task, kind=kind, t=t, **meta)
    c.add_steps(exp, [{"seq": 0, "call_id": f"{exp}-0", "ts": ts, "prompt_token_ids": [1, 2],
                       "completion_token_ids": [3], "logprobs": [-0.1], "aligned": True, "weight_version": 0}])
    c.end(exp, 1)
    if fin is not None:
        c.outcome(exp, {"status": status, "finished_at": fin, "reward": reward,
                        "facts": {"lab": {}, "grade": {}}})


def group(c, grp, members, task="T", opened=0.0):
    c.register_group(grp, task, opened_at=opened)
    for i, x in enumerate(members):
        c.add_member(grp, x, wave=0, slot=i, visit=i // 2, launched_at=opened + i)


def test_group_lifecycle(st):
    s, c = st
    group(c, "T__g0", ["a", "b", "c", "d"])
    ingest(c, "a", fin=10, ts=1)
    ingest(c, "b", fin=20, ts=2)
    ingest(c, "c", ts=3)
    ingest(c, "d", ts=4)
    assert c.take("w", 5, now=25) == []                           # open: 2 of 4
    c.outcome("c", {"status": "scored", "finished_at": 30, "reward": 0.1, "facts": {}})
    assert c.take("w", 5, now=31) == []                           # closed, held until close + grace (130)
    got = c.take("w", 5, now=131)
    assert len(got) == 1 and got[0]["kind"] == "group" and got[0]["group"] == got[0]["exp"] == "T__g0"
    assert [m["exp"] for m in got[0]["members"]] == ["a", "b", "c"]
    g = got[0]["group_info"]
    assert (g["state"], g["kept"], g["reason"], g["fill_s"], g["start_spread_s"]) == ("closed", 3, "min_finished", 30,
                                                                                      3.0)
    assert [m["wave"] for m in g["members"]] == [0, 0, 0, 0] and [m["slot"] for m in g["members"]] == [0, 1, 2, 3]
    # d past the grace (deadline 130): a straggler, named to the dispatcher until acknowledged
    assert c.group_actions(now=131)["cancel"] == ["d"]
    assert s.view("r", "d")["group"]["state"] == "straggler"
    c.outcome("d", {"status": "scored", "finished_at": 140, "reward": 0.9, "facts": {}})
    assert c.take("w", 5, now=150) == []                          # never ready
    assert "d" not in [x for _, x, _, _ in s._peer_pool("r", "T")]  # never a peer
    c.member_cancelled("d")
    assert c.group_actions(now=151)["cancel"] == []
    assert s.view("r", "d")["group"]["state"] == "cancelled"
    m = c.metrics()["groups"]
    assert (m["closed"], m["dropped"], m["stragglers_cancelled"], m["stragglers_by_task"]) == (1, 0, 1, {"T": 1})
    assert m["size_at_close"] == {"3": 1} and m["fill_s"]["p50"] == 30


def test_held_whole_until_every_member_ended(st):
    """A member finishing within the grace is in the same, single claim: one claim per group (B groups ~ B x G)."""
    s, c = st
    group(c, "T__g0", ["a", "b", "c", "d"])
    for i, x in enumerate("abc"):
        ingest(c, x, fin=10 * (i + 1), ts=i + 1)
    ingest(c, "d", ts=4)
    assert c.take("w", 5, now=31) == []
    c.outcome("d", {"status": "scored", "finished_at": 100, "reward": 0.2, "facts": {}})   # within the grace (130)
    got = c.take("w", 5, now=101)                                  # every member ended: ready before the deadline
    assert len(got) == 1 and [m["exp"] for m in got[0]["members"]] == ["a", "b", "c", "d"]
    assert c.take("w", 5, now=1000) == []                          # claimed once
    s.release("r", "w")                                            # a restarted trainer: the whole group again
    assert [m["exp"] for m in c.take("w", 5, now=1001)[0]["members"]] == ["a", "b", "c", "d"]


def test_dropped_group_is_never_handed_out(st):
    s, c = st
    group(c, "T__g0", ["a", "b", "c", "d"])
    ingest(c, "a", fin=10)
    for x in "bcd":
        ingest(c, x)
    assert c.take("w", 5, now=1000) == []
    assert s.group_view("r", "T__g0")["state"] == "dropped"
    assert c.group_actions(now=1100)["cancel"] == ["b", "c", "d"]


def test_skip_and_registration_rules(st):
    s, c = st
    c.register_group("T__g1", "T", opened_at=0)
    assert c.register_group("T__g1", "T", opened_at=5) == {"created": False}
    with pytest.raises(Exception):
        c.register_group("T__g1", "U")
    for i in range(4):
        c.add_member("T__g1", f"m{i}", 1, i, 0, launched_at=0)
    with pytest.raises(Exception):
        c.add_member("T__g1", "m9", 1, 4, 0)                     # the group holds G members
    assert c.add_member("T__g1", "m0", 1, 0, 0) == {"created": False}   # idempotent
    with pytest.raises(Exception):
        c.register_group("bad id!", "T")
    c.register_group("T__g2", "T", opened_at=0)
    c.add_member("T__g2", "T__g2.skip3", 2, 3, 1, launched_at=0, state="skipped")
    assert s.group_view("r", "T__g2")["members"][0]["state"] == "skipped"


def test_ungrouped_runs_unchanged(st, tmp_path):
    """No group registered: ready / take hand out exactly the plain manifests in the old order (the G = 1 path)."""
    s, c = st
    for i, x in enumerate(["p1", "p2", "p3"]):
        ingest(c, x, t=0, fin=10 + i, ts=5 - i)
    got = c.take("w", 5, now=50)
    assert [m["exp"] for m in got] == ["p3", "p2", "p1"] and all("members" not in m and "group" not in m for m in got)
    assert not s._has_groups("r") and "groups" not in c.metrics()
    # the selector of a group run is its own unit, as before
    group(c, "T__g0", ["a", "b", "c", "d"])
    ingest(c, "sel1", kind="selector", fin=60, ts=0.5)
    got = c.take("w", 5, now=61, kinds=["experiment", "selector"])
    assert [m["exp"] for m in got] == ["sel1"]


def test_episode_meta_recorded(st):
    s, c = st
    ingest(c, "x", fin=1, group="T__g0", wave=2, slot=1, visit=0)
    assert s.view("r", "x")["group"] == {"grp": "T__g0", "wave": 2, "slot": 1, "visit": 0, "state": None}


def test_http_group_endpoints(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.experience.service import create_app

    s = Store(tmp_path / "s", fsync=False)
    tok = s.create_run("r", {"group_options": {**GOPT, "size": 2, "min_finished": 1}})
    h = {"Authorization": f"Bearer {tok}"}
    api = TestClient(create_app(s))
    assert api.post("/v1/runs/r/groups", json={"grp": "T__g0", "task": "T"}, headers=h).json() == {"created": True}
    assert api.post("/v1/runs/r/groups/T__g0/members", json={"exp": "a", "wave": 0, "slot": 0, "visit": 0},
                    headers=h).json() == {"created": True}
    assert api.post("/v1/runs/r/members/a/ended", json={"exit": 0}, headers=h).json() == {"n": 1}
    assert api.get("/v1/runs/r/group_actions", headers=h).json() == {"cancel": [], "open": ["T__g0"]}
    v = api.get("/v1/runs/r/groups/T__g0", headers=h).json()
    assert v["size"] == 2 and v["members"][0]["state"] == "ended"
    assert api.get("/v1/runs/r/group_actions").status_code == 401
    s.close()
