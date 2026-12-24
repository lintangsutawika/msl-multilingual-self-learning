"""ExperienceWorkflow claiming whole task groups (dispatch.group_size G > 1): one draw = one unit = the group's ready
members, each converted alone (rows equal to the ungrouped path's), stamped with its experience and group ids; settle
marks every member consumed at the next durable checkpoint; a late member is a further unit of the same group."""
import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("platoon")

from platoon.train.credit.runtime import settle_credit  # noqa: E402
from test_workflow import _checkpoint, conversation, ingest, make_wf, reference  # noqa: E402

from src.credit.fixed import FixedCredit  # noqa: E402
from src.experience.client import LocalClient  # noqa: E402
from src.experience.store import Store  # noqa: E402
from src.platoon_spool.workflow import datum_to_dict  # noqa: E402


@pytest.fixture
def gsetup(tmp_path):
    s = Store(tmp_path / "store", fsync=False)
    s.create_run("r", {"version_shift": 0, "max_staleness": 2,
                       "group_options": {"size": 3, "min_finished": 2, "straggler_grace_s": 1e6, "max_s": 1e7}})
    c = LocalClient(s, "r")
    t0 = time.time() - 100     # the service's clock is the wall clock here
    c.register_group("T__v1w0", "T", opened_at=t0)
    for i, x in enumerate(["a", "b", "c"]):
        c.add_member("T__v1w0", x, wave=0, slot=i, visit=0, launched_at=t0 + i)
    yield s, c, tmp_path, t0
    s.close()


def test_a_draw_claims_the_whole_group(gsetup):
    s, c, tmp, t0 = gsetup
    convs = {"a": conversation(1, wv0=3), "b": conversation(2, wv0=3), "c": conversation(3, wv0=3)}
    ingest(c, "a", convs["a"], fin=t0 + 10)
    ingest(c, "b", convs["b"], fin=t0 + 20)
    adv = {"a": 0.5, "b": -0.25, "c": 1.0}
    wf = make_wf(c, tmp, version=3)
    wf.entry_credit = {None: FixedCredit(options={"advantages": adv})}
    out = asyncio.run(wf.arun_episode({"task_id": "draw"}))
    g = out.credit.group
    assert g.task_id.startswith("T__v1w0/") and len(g.members) == 2
    assert [m.result.experience_id for m in g.members] == ["a", "b"]
    assert {m.result.experience_group for m in g.members} == {"T__v1w0"}
    rows = sorted(json.dumps(datum_to_dict(d), sort_keys=True) for d in out)
    want = sorted(json.dumps(r, sort_keys=True) for x in ("a", "b") for r in reference(convs[x], adv[x], 3))
    assert rows == want and len(want) > 2       # the same rows as each experience alone
    settle_credit(out)
    assert {"a", "b"} <= wf.settled
    ck = tmp / "checkpoints.jsonl"
    _checkpoint(wf, ck)
    wf.scan_checkpoints({})
    assert s.claim("r", "platoon", "a")["status"] == s.claim("r", "platoon", "b")["status"] == "consumed"
    # c finishes later (within the grace): a further unit of the same group
    ingest(c, "c", convs["c"], fin=t0 + 30)
    out2 = asyncio.run(wf.arun_episode({"task_id": "draw"}))
    assert [m.result.experience_id for m in out2.credit.group.members] == ["c"]
    lines = [json.loads(x) for x in (tmp / "experience_pipeline.jsonl").read_text().splitlines()]
    assert lines[0]["kind"] == "group" and lines[0]["group"] == "T__v1w0" and lines[0]["group_kept"] == 2
    assert [m["slot"] for m in lines[0]["members"]] == [0, 1] and lines[0]["group_start_spread_s"] == 2.0
