"""Replays on a recorded run (C4 arm B, the experience path's E3 run: /groups/.../msl/experience/c4-B):

1. G = 1 parity: on a copy of the store (now with the task-group tables), the estimator over the service source gives
   every experience the advantage and case the run's credit log recorded, at the recorded clock (878 of 879; the one
   other differs identically on main: a live-cache artefact of the recording, see the test).
2. Regrouped by task (G = 4, m = 3): the run's experiments, grouped in start order per task into waves of 4, ingested
   into a scratch store (client clock) and replayed over their finish times: groups close per the rule, each is
   claimed once, whole (held until close + grace or every member ended), stragglers are never claimed and never peers,
   and each member's credit is the leave-one-out group baseline (the group's other finished members as of the take,
   + the lifelong peers within the window; never itself)."""
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
G = "/groups/gai51740/aci18914wh/msl"
C4 = Path(f"{G}/experience/c4-B")
RUN = "rollout-c4-B"
KNOWN_LIVE_CACHE_DIFF = "homesite-quote-conversion__1220063012x243"
pytestmark = pytest.mark.skipif(not (C4 / "experience.sqlite").exists(), reason="needs the C4 arm B store")
pytest.importorskip("platoon")


@pytest.fixture(scope="module")
def c4(tmp_path_factory):
    from src.experience.store import Store

    d = tmp_path_factory.mktemp("c4") / "store"
    shutil.copytree(C4, d, ignore=shutil.ignore_patterns("service.json", "*.log", "payload"))
    s = Store(d, fsync=False)
    yield s
    s.close()


def options():
    from src.experience import runconfig as RC
    from src.lab_credit.estimator import LabCreditOptions

    rc = RC.resolve(RC.load(REPO / "configs/runs/c4-B.yaml"), "http://x", RUN, "/dev/null")
    o = RC.lab_options(rc)
    o.pop("source"), o.pop("source_options")
    return LabCreditOptions(**o)


def test_g1_parity_with_the_recorded_credit_log(c4):
    from src.experience.client import LocalClient
    from src.lab_credit.estimator import LabCreditEstimator
    from src.lab_credit.peers import service_source

    o = options()
    recs = c4.credit_records(RUN, "platoon")
    assert len(recs) > 100
    src = service_source(o.rule(), client=LocalClient(c4, RUN))
    n = same = 0
    diff = []
    for exp, rec in sorted(recs.items()):
        if rec.get("now") is None:          # selectors log no clock
            continue
        src.set_clock(rec["now"])
        a, case, audit = LabCreditEstimator(None, o, source=src).advantage(exp)
        n += 1
        if a == rec["A"] and case == rec["case"]:
            same += 1
        else:
            diff.append((exp, rec["A"], rec["case"], len(rec.get("peers") or []), a, case, len(audit.get("peers") or []),
                         sorted(set(rec.get("peers") or []) ^ set(audit.get("peers") or []))))
    print(f"G=1 parity on C4 arm B: {same}/{n} experiences equal to the credit log (A and case); differ: {diff}")
    # One experience differs on main (01f3712) too: in the live run its peer x198 had finished 12 s before the take,
    # but the live ServicePeerSource's 30 s task cache did not hold it yet; the replay (pinned clock) sees it.
    assert n > 100 and [d[0] for d in diff] in ([], [KNOWN_LIVE_CACHE_DIFF])


def test_regrouped_by_task(c4, tmp_path):
    from src.experience.client import LocalClient
    from src.experience.store import Store
    from src.lab_credit.estimator import LabCreditEstimator
    from src.lab_credit.peers import service_source

    rule = {"size": 4, "min_finished": 3, "straggler_grace_s": 1800.0, "max_s": 10800.0}
    s = Store(tmp_path / "scratch", fsync=False)
    s.create_run("g", {"version_shift": -1, "max_staleness": 6, "clock": "client", "group_options": rule,
                       "ready_policy": "lab_peers", "ready_options": {"window": 6, "min_peers": 2,
                                                                     "peer_timeout": 10800}})
    c = LocalClient(s, "g")
    exps = [v for v in c4.experiences(RUN, kind="experiment", facts=True) if v["outcome"] and v["first_ts"]]
    by_task: dict[str, list] = {}
    for v in sorted(exps, key=lambda v: (v["first_ts"], v["exp"])):
        by_task.setdefault(v["task"], []).append(v)
    groups = {}
    for task, vs in by_task.items():
        for k in range(0, len(vs) - len(vs) % 4, 4):   # full waves only
            gid = f"{task}__c4w{k // 4}"
            members = vs[k:k + 4]
            c.register_group(gid, task, opened_at=min(m["first_ts"] for m in members))
            for i, m in enumerate(members):
                c.add_member(gid, m["exp"], wave=k // 4, slot=i, visit=i // 2, launched_at=m["first_ts"])
            groups[gid] = members
    for v in exps:
        c.open(v["exp"], task=v["task"], kind="experiment", t=v["t"], record_ids=v["record_ids"])
        c.add_steps(v["exp"], [{"seq": 0, "call_id": f"{v['exp']}-0", "ts": v["first_ts"], "prompt_token_ids": [1],
                                "completion_token_ids": [2], "logprobs": [-0.1], "aligned": True, "weight_version": 9}])
        c.end(v["exp"], 1)
        c.outcome(v["exp"], {k: v["outcome"].get(k) for k in ("status", "reason", "failure_kind", "detail",
                                                                "finished_at", "facts", "reward")})
    assert len(groups) > 10
    o = options()
    est = LabCreditEstimator(None, o, source=(src := service_source(o.rule(), client=c)))
    clocks = sorted({v["outcome"]["finished_at"] for v in exps} | {v["outcome"]["finished_at"] + 1801 for v in exps})
    from src.lab_credit.estimator import NotCreditable

    claims, credited, failed = [], {}, []
    for now in clocks:
        for u in c.take("platoon", 1000, now=now, kinds=["experiment"], policy_version=0):
            if u.get("kind") != "group":
                continue
            claims.append((now, u))
            src.set_clock(now)
            for m in u["members"]:
                try:
                    credited[m["exp"]] = est.group_advantage(m["exp"], u["group"])
                except NotCreditable:   # fails alone (no reward on the split), as in a run
                    failed.append(m["exp"])
    c.group_actions(now=clocks[-1] + 86400)
    gv = {g["grp"]: g for g in c.groups()}
    strag = {m["exp"] for g in gv.values() for m in g["members"] if m["state"] == "straggler"}
    handed = [m["exp"] for _, u in claims for m in u["members"]]
    assert len(credited) > 10 and len(handed) == len(set(handed))                      # each member handed out once
    assert not strag & set(handed)                              # stragglers never trained ...
    assert all(not strag & set(a["peers"]) for _, _, a in credited.values())   # ... and never peers
    assert len({u["group"] for _, u in claims}) == len(claims)   # one claim per group
    for now, u in claims:
        g = gv[u["group"]]
        assert g["state"] == "closed" and len(u["members"]) >= 2 and now >= g["ready_at"]
        fin = sorted(m["finished_at"] for m in g["members"] if m["status"] == "scored")
        if g["reason"] == "min_finished":
            assert g["closed_at"] == fin[2] and len(u["members"]) >= 3
        assert g["ready_at"] == min(g["deadline"], max(fin[-1], g["closed_at"])) or len(fin) < 4
    for exp, (a, case, audit) in credited.items():
        assert case in ("group", "group+lifelong", "group-fallback") and exp not in audit["peers"]   # leave-one-out
        if case != "group-fallback":
            assert set(audit["peers"]) == set(audit["group_members"]) | set(audit["lifelong"])
    closed = [g for g in gv.values() if g["state"] == "closed"]
    dropped = [g for g in gv.values() if g["state"] == "dropped"]
    fill = sorted(g["fill_s"] for g in closed)
    print(f"C4 arm B regrouped by task (G=4, m=3): {len(gv)} groups, {len(closed)} closed, {len(dropped)} dropped, "
          f"{len(strag)} stragglers, {len(claims)} claims, {len(credited)} members credited ({len(failed)} not "
          f"creditable); fill p50 "
          f"{fill[len(fill) // 2] / 60:.0f} min; close reasons "
          f"{ {r: sum(g['reason'] == r for g in gv.values()) for r in ('min_finished', 'all_ended', 'max_s')} }; "
          f"cases { {k: sum(v[1] == k for v in credited.values()) for k in ('group', 'group+lifelong', 'group-fallback')} }; "
          f"members per claim { {n: sum(len(u['members']) == n for _, u in claims) for n in (2, 3, 4)} }")
    s.close()
