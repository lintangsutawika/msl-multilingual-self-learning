"""E1: the lab credit as a platoon credit estimator (src/lab_credit/estimator.py), its PeerSource
(src/lab_credit/peers.py) and the platoon harness (src/lab_credit/harness.py).

Pure parts run anywhere; the estimator's assign needs platoon + tinker + torch (the platoon venv)."""
import asyncio, json, os, random, time

import pytest

from src.lab_credit import credit as C
from src.lab_credit.config import LabConfig
from src.lab_credit.estimator import LabCreditOptions, options_from_env, options_from_labconfig
from src.lab_credit.peers import RULE_FIELDS, Peer, PeerSource

LABSEL_ENV = {"SPOOL_MAX_STALENESS": "6", "SPOOL_LAB_WINDOW": "", "SPOOL_LAB_ALPHA": "0.5",
              "SPOOL_LAB_FRONTIER_REF": "topk", "SPOOL_LAB_FRONTIER_K": "5", "SPOOL_LAB_NORMALIZE": "1",
              "SPOOL_LAB_SELECTOR": "1", "SPOOL_SEL_WEIGHT": "1", "SPOOL_SEL_NONOM_A": "-0.1",
              "SPOOL_LAB_REWARD_SPLIT": "val", "SPOOL_LAB_MIN_PEERS": "2", "SPOOL_LAB_PEER_TIMEOUT": "10800",
              "SPOOL_LAB_FALLBACK_N": "8", "SPOOL_LAB_NOVAL_R": "-0.1", "SPOOL_LAB_AUTO_SUBMIT_R_FACTOR": "1.0"}


# --- pure: the refactor of accum_advantages into peer_term -------------------------------------------------------
def test_peer_term_is_accum_advantages():
    rng = random.Random(0)
    for _ in range(200):
        exps = [{"trial": f"x__{i:03d}", "task": rng.choice("ab"), "t": rng.randint(0, 12),
                 "finished": rng.uniform(0, 100)} for i in range(rng.randint(1, 25))]
        R = {e["trial"]: rng.choice([-0.1, rng.random()]) for e in exps}
        now, w, mp, to, fb = rng.uniform(0, 130), rng.randint(0, 6), rng.randint(0, 4), rng.uniform(0, 60), rng.randint(0, 8)
        got = C.accum_advantages(exps, now, R, w, mp, to, fb)
        for e in exps:
            if e["finished"] > now:
                assert e["trial"] not in got
                continue
            done = [p for p in exps if p["task"] == e["task"] and p["finished"] <= now]
            # the estimator's call: peers without e itself, the same order
            one = C.peer_term(e, [p for p in done if p is not e], now, R, w, mp, to, fb)
            assert one == got.get(e["trial"])
            forced = C.peer_term(e, done, now, R, w, mp, to, fb, force=True)
            if one is None:
                assert forced[1].startswith("early-fallback")
            else:
                assert forced == one


# --- options --------------------------------------------------------------------------------------------------
def test_options_mirror_the_environment():
    o = options_from_env(LABSEL_ENV)
    assert (o.alpha, o.frontier_ref, o.frontier_k, o.normalize, o.window, o.selector) == (0.5, "topk", 5, True, 6, True)
    cfg = LabConfig.from_env(LABSEL_ENV)
    rule = o.rule()
    assert {f: getattr(rule, f) for f in RULE_FIELDS} == {f: getattr(cfg, f) for f in RULE_FIELDS}
    acc = options_from_env({"SPOOL_MAX_STALENESS": "6", "SPOOL_LAB_WINDOW": "4", "SPOOL_LAB_ALPHA": "0",
                            "SPOOL_LAB_REWARD_SPLIT": "val"})
    assert (acc.alpha, acc.normalize, acc.window) == (0.0, False, 4)
    # defaults as from_env's
    d = LabCreditOptions()
    assert (d.normalize, d.window, d.reward_split, d.min_peers, d.peer_timeout, d.fallback_n) == (False, 4, "test", 2,
                                                                                              10800.0, 8)
    assert LabCreditOptions(max_staleness=6).window == 6 and LabCreditOptions(alpha=0.5).normalize is True


@pytest.mark.parametrize("bad, field", [({"alpha": 1.5}, "alpha"), ({"frontier_ref": "mean"}, "frontier_ref"),
                                        ({"frontier_k": 0}, "frontier_k"), ({"reward_split": "train"}, "reward_split"),
                                        ({"reward_split": "val", "validate": False}, "reward_split"),
                                        ({"window": -1}, "window"), ({"alpha": "x"}, "alpha"),
                                        ({"source": "nocolon"}, "source")])
def test_options_refused(bad, field):
    with pytest.raises(ValueError, match=f"^{field}:"):
        LabCreditOptions(**bad)


def test_options_through_platoon_schema():
    pytest.importorskip("platoon")
    from platoon.options import schema_options
    so = schema_options(LabCreditOptions, name="lab")
    parsed, problems = so.check({"alpha": 0.5, "frontier_ref": "topk", "window": 6, "reward_split": "val",
                                 "source_options": {"env": {"SPOOL_DIR": "/x"}}}, "environments.0.credit_options")
    assert not problems and parsed.alpha == 0.5 and parsed.normalize is True and parsed.window == 6
    _, problems = so.check({"alpha": 2}, "environments.0.credit_options")
    assert problems and any("alpha" in p for p in problems)
    _, problems = so.check({"alpah": 0.5}, "environments.0.credit_options")
    assert problems  # unknown key


def test_registered_and_resolvable():
    pytest.importorskip("platoon")
    from platoon.train.credit.registry import estimator_problem, resolve_credit_estimator
    from src.lab_credit.estimator import LabCreditEstimator
    assert estimator_problem(LabCreditEstimator) is None
    assert resolve_credit_estimator("lab") is LabCreditEstimator
    assert resolve_credit_estimator("src.lab_credit.estimator:LabCreditEstimator") is LabCreditEstimator


def test_check_against_the_config():
    pytest.importorskip("platoon")
    from types import SimpleNamespace as NS
    from src.lab_credit.estimator import check_options
    ctx = lambda gs=None, ms=None, egs=None: NS(entry="lab", policies=("main",), config=NS(
        train=NS(workflow_config=NS(group_size=gs), max_staleness=ms),
        environments=[NS(label="lab", workflow_config=NS(group_size=egs))]))
    check_options(LabCreditOptions(max_staleness=6), ctx(1, 6))
    check_options(LabCreditOptions(), ctx())
    with pytest.raises(ValueError, match="group_size"):
        check_options(LabCreditOptions(), ctx(gs=8))
    with pytest.raises(ValueError, match="group_size"):
        check_options(LabCreditOptions(), ctx(gs=1, egs=4))
    with pytest.raises(ValueError, match="max_staleness"):
        check_options(LabCreditOptions(max_staleness=6), ctx(1, 4))
    with pytest.raises(ValueError, match="source"):
        check_options(LabCreditOptions(source="no.such.module:f"), ctx())


# --- a fake PeerSource ------------------------------------------------------------------------------------------
# It serves FACTS only (the record dict, the verifier's grade with its rewards, the archive's private entries), built
# so that today's accum_raw -> experiment_reward gives the R the test names: the estimator does the shaping.
FAKE_KEY = b"fake-score-key"


def _sign(comp: str, score: float) -> str:
    import hashlib, hmac
    s = repr(float(score))
    return f"score={s} sig={hmac.new(FAKE_KEY, f'{comp}:{s}'.encode(), hashlib.sha256).hexdigest()[:16]}"


def fake_facts(exp_id, task, R, scored, snap, uid):
    """Facts whose accum_raw gives R (on either split) when scored, the no-submission value otherwise, and snap_r =
    snap; every score is unique (no copy)."""
    archive, private = [], {}
    for j, v in enumerate(snap):
        rid = f"{exp_id}-rec{j}"
        archive.append({"id": rid, "sha256": f"sha-{rid}", "score": 100.0 + uid * 10 + j, "status": "submitted"})
        private[rid] = {"test_score": 200.0 + uid * 10 + j, "test_valid": True, "reward": {"val": v, "test": v}}
    store = []
    grade = {"experiments": {}, "reward_spec": {}}
    if scored:
        val, test = 300.0 + uid, 400.0 + uid
        store = [{"status": "submitted", "tag": "exp", "sha256": f"sha-{exp_id}", "score": val,
                  "signed": _sign(task, val), "auto_submitted": False}]
        grade["experiments"]["exp"] = {"score": test, "valid": True, "reward": {"val": R, "test": R}}
    return {"lab": {"store": store, "archive": archive}, "grade": grade, "private": private}


class FakeSource:
    """In-memory PeerSource: experiments {id: facts}, a clock, snapshots {(task, t): rewards} (each experiment's own
    archive), selections."""

    def __init__(self, now=1000.0):
        self.t_now, self.exps, self.snaps, self.sels, self.calls = now, {}, {}, {}, 0

    def add(self, exp_id, task="tk", t=0, R=0.5, finished=0.0, scored=True, status="scored", kind="experiment"):
        self.exps[exp_id] = {"exp_id": exp_id, "task": task, "kind": kind, "status": status, "reason": "", "t": t,
                             "finished": finished, "_R": R, "_scored": scored}

    def _facts(self, f):
        uid = sorted(self.exps).index(f["exp_id"])
        return fake_facts(f["exp_id"], f["task"], f["_R"], f["_scored"], self.snaps.get((f["task"], f["t"]), []), uid)

    def now(self):
        return self.t_now

    def experiment(self, exp_id):
        self.calls += 1
        f = self.exps.get(exp_id)
        if f is None:
            return None
        out = {k: v for k, v in f.items() if not k.startswith("_")}
        if f["kind"] == "experiment":
            out["facts"] = self._facts(f)
            if f["finished"] > self.t_now:
                out["status"] = "pending"
        return out

    def peers(self, task, version_window, exclude_experiment):
        lo, hi = version_window or (None, None)
        return [Peer(k, f["t"], "scored", f["finished"], self._facts(f)) for k, f in sorted(self.exps.items())
                if f["task"] == task and f["kind"] == "experiment" and f["status"] == "scored"
                and f["finished"] <= self.t_now and k != exclude_experiment and (lo is None or lo <= f["t"] <= hi)]

    def selection(self, exp_id):
        return self.sels.get(exp_id)

    def credited(self, experiment_id):
        return False


FAKE_KEYS_DIR = None


@pytest.fixture(autouse=True)
def fake_keys(tmp_path):
    global FAKE_KEYS_DIR
    d = tmp_path / "fake-keys" / "tk" / "environment"
    d.mkdir(parents=True)
    (d / "score_key").write_bytes(FAKE_KEY)
    FAKE_KEYS_DIR = str(tmp_path / "fake-keys")


def test_fake_is_a_peer_source():
    assert isinstance(FakeSource(), PeerSource)




def _seg(trial, n=2, start=0):
    out, prompt = [], [1, 2, 3]
    for i in range(n):
        out.append({"id": f"{trial}-{start + i}", "trial": trial, "ts": i, "prompt_token_ids": list(prompt),
                    "response_token_ids": [10 + i, 11 + i], "response_logprobs": [-0.1, -0.2],
                    "ids_logprobs_aligned": True, "weight_version": 1})
        prompt = prompt + [10 + i, 11 + i, 99]
    return out


def _est(src, **opts):
    from src.lab_credit.estimator import LabCreditEstimator
    opts.setdefault("score_keys_dir", FAKE_KEYS_DIR)
    return LabCreditEstimator(None, LabCreditOptions(**opts), source=src)


def _group(exp_id, nseg=2):
    from src.lab_credit.harness import collection_result, credit_group
    cfg = LabConfig.from_env({}, check_reward_split=False)
    segs = [_seg(exp_id, 2, 10 * j) for j in range(nseg)]
    return credit_group(exp_id, "tk", collection_result(segs, cfg, 3, "tk", exp_id))


def _run(coro):
    return asyncio.run(coro)


def _labsel_world():
    s = FakeSource(now=1000.0)
    s.add("e1", t=3, R=0.8, finished=10)
    for i, (t, r) in enumerate([(1, 0.2), (5, 0.4), (10, 0.9), (2, -0.1)]):
        s.add(f"p{i}", t=t, R=r, finished=20 + i, scored=r != -0.1)
    s.snaps[("tk", 3)] = [0.3, 0.6, 0.5]
    return s


def test_assign_sets_every_action_token():
    pytest.importorskip("tinker")
    from src.lab_credit.harness import credit
    s = _labsel_world()
    est = _est(s, alpha=0.5, frontier_ref="topk", frontier_k=5, normalize=True, window=6, reward_split="val")
    g = _group("e1")
    c = _run(credit(est, g))
    # by hand: peers within |t - 3| <= 6: p0 (0.2), p1 (0.4), p3 (-0.1); p2 (t=10) out
    peer = 0.8 - (0.2 + 0.4 + -0.1) / 3
    rf = sorted([0.3, 0.6, 0.5], reverse=True)[2]          # topk 5 of 3 -> the 3rd best
    F = min(1.0, (0.8 - rf) / (1 - rf))
    want = 0.5 * peer / 1.1 + 0.5 * F
    a, case = est.state()["frozen"]["e1"]
    assert case == "peers" and a == C.combine_advantage(peer, F, 0.5, True, -0.1) and a == pytest.approx(want)
    for smp in c.samples:
        adv, mask = smp.advantages, smp.mask
        assert len(smp.calls) == 2
        assert bool((adv[mask > 0] == float(__import__("torch").tensor(a, dtype=adv.dtype))).all())
        assert bool((adv[mask == 0] == 0).all())
    assert len(c.samples) == 2


def test_state_round_trip_and_resume_never_recredits():
    pytest.importorskip("tinker")
    from src.lab_credit.harness import credit
    s = _labsel_world()
    est = _est(s, window=6)
    _run(credit(est, _group("e1")))
    st = json.loads(json.dumps(est.state()))
    a0 = st["frozen"]["e1"][0]
    # peers change after the freeze (new finishers); a resumed estimator keeps the frozen A
    s.add("late", t=3, R=-0.1, finished=500, scored=False)
    fresh = _est(s, window=6)
    assert fresh.advantage("e1")[0] != a0
    resumed = _est(s, window=6)
    resumed.load_state(st)
    g = _group("e1")
    _run(credit(resumed, g))
    assert resumed.state() == st
    assert g.stats.calls[-1]["credit/lab/reused"] == 1.0
    assert all(float(x.advantages[x.mask > 0][0]) == pytest.approx(a0) for x in g.samples())


def test_pending_until_settled():
    """assign keeps A pending (not in state) until settle; a second group of the same experience reuses it."""
    pytest.importorskip("tinker")
    from src.lab_credit.harness import credit
    s = _labsel_world()
    est = _est(s, window=6)
    _run(credit(est, _group("e1"), settle=False))
    assert est.state() == {"frozen": {}}
    a = est._pending["e1"][0]
    s.add("late", t=3, R=-0.1, finished=500, scored=False)
    g2 = _group("e1")
    _run(credit(est, g2, settle=False))
    assert float(g2.samples()[0].advantages[g2.samples()[0].mask > 0][0]) == pytest.approx(a)
    est.settle(g2)
    assert est.state()["frozen"]["e1"][0] == a


def test_never_blocks_and_documents_the_fallback():
    """Short of peers before the timeout: assign does not wait, it applies the fallback baseline (early-fallback)."""
    pytest.importorskip("tinker")
    from src.lab_credit.harness import credit
    s = FakeSource(now=100.0)
    s.add("e1", t=0, R=0.7, finished=99)        # finished 1 s ago, timeout 3 h
    s.add("far", t=50, R=0.3, finished=50)      # outside the window: no peer, but a fallback experiment
    est = _est(s, window=4)
    g = _group("e1")
    t0 = time.monotonic()
    _run(asyncio.wait_for(credit(est, g), 5))
    assert time.monotonic() - t0 < 5
    a, case = est.state()["frozen"]["e1"]
    assert case == "early-fallback" and a == pytest.approx(0.7 - 0.3)
    assert g.stats.calls[-1]["credit/lab/case/early-fallback"] == 1.0
    # nobody else: early-fallback-empty, baseline 0
    s2 = FakeSource(now=100.0)
    s2.add("e1", t=0, R=0.7, finished=99)
    est2 = _est(s2)
    _run(credit(est2, _group("e1")))
    assert est2.state()["frozen"]["e1"] == [0.7, "early-fallback-empty"]
    # after the timeout: today's plain fallback
    s.t_now = 99 + 3 * 3600
    est3 = _est(s, window=4)
    _run(credit(est3, _group("e1")))
    assert est3.state()["frozen"]["e1"][1] == "fallback"


def test_selector_groups():
    pytest.importorskip("tinker")
    from src.lab_credit.harness import credit
    s = FakeSource()
    for sid, nom in (("s1", "b"), ("s2", "a"), ("s3", None)):
        s.add(sid, kind="selector")
        s.sels[sid] = {"task": "tk", "t": 3, "candidates": ["a", "b", "c"], "r_test": {"a": 0.5, "b": 0.7, "c": 0.2},
                       "nominee": nom}
    est = _est(s, selector=True, sel_weight=2.0)
    for sid in ("s1", "s2", "s3"):
        _run(credit(est, _group(sid)))
    fr = est.state()["frozen"]
    assert fr["s1"] == [pytest.approx(0.4), "sel-differ"] and fr["s2"] == [0.0, "sel-agree"]
    assert fr["s3"] == [pytest.approx(-0.1), "sel-no-nomination"]
    # selector off: the group fails alone (trains nothing), the run goes on
    off = _est(s)
    from platoon.train.credit.api import ScoringFailed
    assert isinstance(_run(credit(off, _group("s1"))), ScoringFailed) and off.state() == {"frozen": {}}


def test_not_creditable_groups_fail_alone():
    pytest.importorskip("tinker")
    from platoon.train.credit.api import ScoringFailed
    from src.lab_credit.harness import credit
    s = FakeSource(now=100.0)
    s.add("later", finished=200)                  # not finished as of the clock
    s.add("bad", status="invalid")
    est = _est(s)
    for exp in ("later", "bad", "unknown"):
        assert isinstance(_run(credit(est, _group(exp))), ScoringFailed)
    assert est.state() == {"frozen": {}}


# --- the run-files-backed source equals today's engine --------------------------------------------------------
@pytest.fixture
def world(tmp_path, monkeypatch):
    from tests.accum.test_spool_accum import BOARD, COMP, COMP2, KEY
    root = tmp_path / "rollout"
    for d in ("spool", "trials", "lab_index", "records", "selections"):
        (root / d).mkdir(parents=True)
    tasks = tmp_path / "tasks"
    for c in (COMP, COMP2):
        (tasks / c / "environment").mkdir(parents=True)
        (tasks / c / "environment" / "score_key").write_bytes(KEY)
        (tasks / c / "environment" / "leaderboard.csv").write_text("score\n" + "\n".join(str(x) for x in BOARD))
    (tmp_path / "dirs.json").write_text(json.dumps({COMP: "higher", COMP2: "higher"}))
    env = dict(SPOOL_DIR=root / "spool", SPOOL_TRIALS_DIR=root / "trials", SPOOL_STATE=tmp_path / "consumed.json",
               SPOOL_TASKS_DIR=tasks, SCORE_KEYS_DIR=tasks, METRIC_DIRECTIONS=tmp_path / "dirs.json",
               SPOOL_SEG_INDEX="off", SPOOL_LAB_FIXED=tmp_path / "fixed.json", **LABSEL_ENV)
    env = {k: str(v) for k, v in env.items()}
    for k in list(os.environ):
        if k.startswith(("SPOOL_", "LAB_")):
            monkeypatch.delenv(k)
    return root, env


def _populate(root, rng):
    from tests.accum.test_spool_accum import COMP, make_exp, vpriv
    priv = {}
    for i in range(14):
        trial = f"{COMP}__{i:03d}"
        test = rng.choice([None, 0.15, 0.35, 0.55, 0.75, 0.95])
        val = None if test is None else rng.choice([0.2, 0.4, 0.6, 0.8])
        make_exp(root, trial, rng.randint(0, 8), test, val=val if val is not None else 0.5)
        tf = root / "trials" / trial / "x" / "agent" / "trajectory.json"
        tr = json.loads(tf.read_text())
        t = json.loads((root / "lab_index" / f"{trial}.json").read_text())["t"]
        tr["archive"] = [{"id": f"rec{j}", "sha256": f"s{j}", "score": [0.3, 0.5, 0.7, 0.2, 0.9, 0.1, 0.6, 0.4][j],
                          "status": "submitted"} for j in range(t)]
        tf.write_text(json.dumps(tr))
        os.utime(root / "trials" / trial / "x" / "result.json", (1000 + 100 * i, 1000 + 100 * i))
    for j in range(8):
        priv[f"rec{j}"] = vpriv([0.35, 0.55, 0.75, 0.25, 0.95, 0.15, 0.65, 0.45][j],
                                [0.3, 0.5, 0.7, 0.2, 0.9, 0.1, 0.6, 0.4][j])
    (root / "records" / COMP).mkdir(parents=True, exist_ok=True)
    (root / "records" / COMP / "private.json").write_text(json.dumps(priv))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_run_source_equals_engine(world, seed):
    """At every clock, the estimator over LabRunSource gives today's engine's live advantage, bit for bit, for every
    experiment today's eligible() would train, and is undecided (or early-fallback) for the others."""
    from src.lab_credit import LabCredit
    from src.lab_credit.estimator import LabCreditEstimator
    from src.lab_credit.peers import LabRunSource
    root, env = world
    _populate(root, random.Random(seed))
    cfg = LabConfig.from_env(env)
    for now in (900, 1250, 1650, 2400, 1000 + 10800 + 300, 1e12):
        today = LabCredit(cfg, log=lambda m: None)
        live = {today.seg_trial[s[0]["id"]]: a for s, a in today.eligible(set(), 0, now=now)}
        src = LabRunSource(LabCredit(cfg, log=lambda m: None), clock=now)
        est = LabCreditEstimator(None, options_from_labconfig(cfg), source=src)
        for trial in sorted(today.raw):
            f = src.experiment(trial)
            if f is None or f["status"] != "scored":
                assert trial not in live
                continue
            a, case, _ = est.advantage(trial)
            if trial in live:
                assert a == live[trial], (now, trial, case)
            else:
                assert case.startswith("early-")


def test_run_source_selectors_equal_engine(world):
    from tests.labsel.test_spool_sel import CANDS, PRIV, write_sel
    from tests.accum.test_spool_accum import COMP
    from src.lab_credit import LabCredit
    from src.lab_credit.estimator import LabCreditEstimator
    from src.lab_credit.peers import LabRunSource
    root, env = world
    for i, nom in enumerate(["eb", "ea", "ec", None]):
        write_sel(root, f"{COMP}__sel{i}", CANDS, nom, PRIV)
    write_sel(root, f"{COMP}__sel9", CANDS, None, PRIV, skipped="1 candidate(s)")
    cfg = LabConfig.from_env(env)
    today = LabCredit(cfg, log=lambda m: None)
    live = {today.seg_trial[s[0]["id"]]: a for s, a in today.eligible(set(), 0, now=1e12)}
    est = LabCreditEstimator(None, options_from_labconfig(cfg),
                             source=LabRunSource(LabCredit(cfg, log=lambda m: None), clock=1e12))
    for i in range(4):
        assert est.advantage(f"{COMP}__sel{i}")[0] == live[f"{COMP}__sel{i}"]
    from src.lab_credit.estimator import NotCreditable
    with pytest.raises(NotCreditable):
        est.advantage(f"{COMP}__sel9")
