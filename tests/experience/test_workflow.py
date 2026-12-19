"""E0: ExperienceWorkflow through platoon's real group path (converter, credit stage, verdict), against the datums
SpoolWorkflow / TrialWorkflow build today, and the claim / checkpoint / resume protocol (no double training, no loss)."""
import asyncio
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
pytest.importorskip("platoon")

from platoon.train.config_defs import WorkflowConfig  # noqa: E402
from platoon.train.credit.runtime import credit_states, load_credit_states, settle_credit  # noqa: E402

from src.credit.fixed import FixedCredit  # noqa: E402
from src.experience.client import LocalClient  # noqa: E402
from src.experience.store import Store  # noqa: E402
from src.experience.workflow import ExperienceWorkflow, HandshakeError  # noqa: E402
from src.lab_credit.spool import aligned, segments, seq_len  # noqa: E402
from src.platoon_spool.workflow import datum_to_dict, segment_datum  # noqa: E402


def conversation(seed, n=12, break_every=4, unaligned_at=None, wv0=0):
    rng = random.Random(seed)
    calls, full = [], []
    for i in range(n):
        prompt = ([rng.randrange(50000) for _ in range(rng.randrange(20, 60))] if i % break_every == 0 or not full
                  else full + [rng.randrange(50000) for _ in range(rng.randrange(3, 30))])
        resp = [rng.randrange(50000) for _ in range(rng.randrange(2, 20))]
        lps = [round(-rng.random() * 3, 6) for _ in resp]
        if i == unaligned_at:
            lps = lps[:-1]
        calls.append({"id": f"s{seed}-c{i}", "ts": 100.0 + i, "prompt_token_ids": prompt, "response_token_ids": resp,
                      "response_logprobs": lps, "ids_logprobs_aligned": i != unaligned_at,
                      "weight_version": wv0 + i // 4, "finish_reason": "stop"})
        full = prompt + resp
    return calls


def ingest(c, exp, calls, task="T", t=0, fin=50.0, reward=0.3):
    from src.experience.outcomes import step_from_call

    c.open(exp, task=task, kind="experiment", t=t)
    c.add_steps(exp, [step_from_call(x, i) for i, x in enumerate(calls)])
    c.end(exp, len(calls))
    c.outcome(exp, {"status": "scored", "finished_at": fin, "reward": reward})


def make_wf(c, tmp, version=0, **kw):
    cfg = WorkflowConfig(group_size=1, filter_zero_advantage_datums=False)
    llm = SimpleNamespace(version=version, renderer=None, tokenizer=None)
    wf = ExperienceWorkflow(rollout_fn=None, get_task_fn=None, config=cfg, model_info=SimpleNamespace(llm=llm),
                            log_path=str(tmp), client=c, version_shift=0, max_staleness=2, critic_only_steps=0,
                            heartbeat=False, max_tokens=kw.pop("max_tokens", 10**6), **kw)
    wf.version = version
    wf.stale_filter = "datum"   # as platoon's trainer sets it (train.stale_filter: datum, frontend.py)
    return wf


@pytest.fixture
def setup(tmp_path):
    s = Store(tmp_path / "store", fsync=False)
    s.create_run("r", {"version_shift": 0, "max_staleness": 2})
    yield s, LocalClient(s, "r"), tmp_path
    s.close()


def reference(calls, adv, version, max_staleness=2, max_tokens=10**6):
    """SpoolWorkflow's datums of an experiment's trainable segments (seg_ok + segment_datum)."""
    out = []
    for seg in segments(sorted(calls, key=lambda c: c["ts"])):
        vs = [c["weight_version"] for c in seg if c.get("weight_version") is not None]
        v = min(vs) if vs else version
        if not aligned(seg) or seq_len(seg) > max_tokens or version - v > max_staleness:
            continue
        out.append(datum_to_dict(segment_datum(seg, adv, v)))
    return out


def test_datums_equal_spoolworkflow(setup):
    s, c, tmp = setup
    convs = {"e1": conversation(1), "e2": conversation(2, unaligned_at=5), "e3": conversation(3, n=20, break_every=7)}
    for exp, calls in convs.items():
        ingest(c, exp, calls)
    adv = {"e1": 0.25, "e2": -0.5, "e3": 0.0}
    wf = make_wf(c, tmp, version=3)
    wf.entry_credit = {None: FixedCredit(options={"advantages": adv})}
    rows = []
    for _ in range(3):
        out = asyncio.run(wf.arun_episode({"task_id": "draw"}))
        rows += [datum_to_dict(d) for d in out]
    flat = sorted(json.dumps(r, sort_keys=True) for r in rows)
    want = sorted(json.dumps(r, sort_keys=True) for exp, calls in convs.items() for r in reference(calls, adv[exp], 3))
    if flat != want:
        diffs = []
        for a, b in zip(flat, want):
            da, db = json.loads(a), json.loads(b)
            diffs += [k for k in ("model_input",) if da[k] != db[k]]
            diffs += [k for k in set(da["loss_fn_inputs"]) | set(db["loss_fn_inputs"])
                      if da["loss_fn_inputs"].get(k) != db["loss_fn_inputs"].get(k)]
        pytest.fail(f"{len(flat)} vs {len(want)} rows; differing keys {sorted(set(diffs))}")
    assert len(want) > 3
    # e2 unaligned segment and the stale segments (version 3, max staleness 2: wv 0) are not rows
    assert len(rows) < sum(len(segments(cl)) for cl in convs.values())


def test_handshake_refuses_mismatch(setup):
    s, c, tmp = setup
    with pytest.raises(HandshakeError):
        ExperienceWorkflow(rollout_fn=None, get_task_fn=None, config=WorkflowConfig(group_size=1),
                           model_info=SimpleNamespace(llm=SimpleNamespace(version=0)), client=c, version_shift=-1,
                           max_staleness=2, critic_only_steps=0, heartbeat=False)


def _checkpoint(wf, path: Path):
    """What platoon's full checkpoint appends: a row whose loop_state carries the estimators' state."""
    row = {"name": f"ckpt{len(path.read_text().splitlines()) if path.exists() else 0}",
           "credit": credit_states(wf)}   # platoon's rows are flat: loop_state's keys at the top level
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def test_crash_resume_no_double_no_loss(setup):
    s, c, tmp = setup
    exps = [f"e{i}" for i in range(6)]
    for i, exp in enumerate(exps):
        ingest(c, exp, conversation(10 + i, n=4, wv0=3), fin=10.0 + i)
    trained: list[str] = []
    ck = tmp / "ckpts" / "checkpoints.jsonl"
    ck.parent.mkdir()

    wf1 = make_wf(c, tmp / "ckpts", version=3, prefetch=4)
    wf1.entry_credit = {None: FixedCredit(options={"default": 1.0})}
    outs = [asyncio.run(wf1.arun_episode({"task_id": "x"})) for _ in range(3)]      # claims 4 (prefetch), runs 3
    names = [o.credit.group.task_id for o in outs]
    for o, name in zip(outs[:2], names):                                              # 2 settle and train
        settle_credit(o)
        trained.append(name)
    saved = _checkpoint(wf1, ck)
    assert wf1.scan_checkpoints({}) == 2                                             # durable -> consumed
    settle_credit(outs[2])                                                            # settles after the checkpoint
    trained.append(names[2])                                                          # (trained, then lost: crash)
    # --- crash: wf1 is gone; the resume rolls back to `saved` ---
    trained = trained[:2]
    wf2 = make_wf(c, tmp / "ckpts", version=3, prefetch=2)
    wf2.entry_credit = {None: FixedCredit(options={"default": 1.0})}
    load_credit_states(wf2, saved["credit"])
    seen = []
    for _ in range(4):
        o = asyncio.run(wf2.arun_episode({"task_id": "x"}))
        seen.append(o.credit.group.task_id)
        settle_credit(o)
    trained += seen
    assert sorted(trained) == sorted(exps)                                            # each exactly once
    assert set(seen) == set(exps) - set(names[:2])
    _checkpoint(wf2, ck)
    wf2.scan_checkpoints({})
    assert all(s.claim("r", "platoon", x)["status"] == "consumed" for x in exps)


def test_eval_phase_workflow_is_inert():
    """platoon builds an eval-phase workflow from eval_workflow_kwargs (none on this path): it must construct."""
    wf = ExperienceWorkflow(rollout_fn=None, get_task_fn=None, config=WorkflowConfig(group_size=1),
                            model_info=SimpleNamespace(llm=SimpleNamespace(version=0)), stats_scope="eval")
    assert wf.inert
    wf.publish_model_binding(None, 3)
    with pytest.raises(RuntimeError):
        asyncio.run(wf.arun_episode({"task_id": "x"}))


def test_final_sweep_marks_consumed(setup):
    """The final checkpoint is written as platoon ends: the frontend's sweep after exit marks its experiences consumed."""
    from src.experience.workflow import sweep_consumed

    s, c, tmp = setup
    for i in range(3):
        ingest(c, f"f{i}", conversation(50 + i, n=4, wv0=3), fin=10.0 + i)
    ck = tmp / "ck" / "train" / "checkpoints.jsonl"
    ck.parent.mkdir(parents=True)
    wf = make_wf(c, tmp / "ck", version=3, prefetch=3)
    wf.entry_credit = {None: FixedCredit(options={"default": 0.5})}
    for _ in range(3):
        settle_credit(asyncio.run(wf.arun_episode({"task_id": "x"})))
    _checkpoint(wf, ck)                       # the final row, written after the watcher stopped
    assert sweep_consumed(c, str(tmp / "ck"), "platoon", "r") == 3
    assert all(s.claim("r", "platoon", f"f{i}")["status"] == "consumed" for i in range(3))
