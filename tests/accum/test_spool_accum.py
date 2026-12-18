"""SPOOL_REWARD=lab_accum (asynchronous): per-experiment R from the verifier's reward, copy guard, window peers (edges,
late peers), min peers, timeout fallback, malformed trials, staleness, frozen advantages, end to end from files.
The task's verifier owns the reward (grade_experiments.py): fixtures write grade.json / private.json as it does."""
import hashlib, hmac, importlib, json, os, sys
from pathlib import Path

import pytest

COMP, COMP2 = "toytask", "othertask"
KEY = b"k3y"
BOARD = [i / 10 for i in range(10)]


def sign(v, comp=COMP):
    return f"score={v} sig=" + hmac.new(KEY, f"{comp}:{v}".encode(), hashlib.sha256).hexdigest()[:16]


@pytest.fixture
def sr(tmp_path, monkeypatch):
    root = tmp_path / "rollout"
    for d in ("spool", "trials", "lab_index", "records"):
        (root / d).mkdir(parents=True)
    tasks = tmp_path / "tasks"
    for c in (COMP, COMP2):
        (tasks / c / "environment").mkdir(parents=True)
        (tasks / c / "environment" / "score_key").write_bytes(KEY)
        (tasks / c / "environment" / "leaderboard.csv").write_text("score\n" + "\n".join(str(x) for x in BOARD))
    (tmp_path / "dirs.json").write_text(json.dumps({COMP: "higher", COMP2: "higher"}))
    for k, v in dict(SPOOL_DIR=root / "spool", SPOOL_TRIALS_DIR=root / "trials", SPOOL_REWARD="lab_accum",
                     SPOOL_STATE=tmp_path / "consumed.json", SPOOL_OWN_SCORES=tmp_path / "own.json",
                     SPOOL_TASKS_DIR=tasks, SCORE_KEYS_DIR=tasks, METRIC_DIRECTIONS=tmp_path / "dirs.json",
                     SPOOL_SATURATED="", SPOOL_LAB_FRONTIER_BONUS="0", SPOOL_LAB_WINDOW="4", SPOOL_LAB_MIN_PEERS="2",
                     SPOOL_LAB_PEER_TIMEOUT="100").items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.delenv("SPOOL_NOW", raising=False)
    sys.modules.pop("src.trainer.spool_rollout", None)
    m = importlib.import_module("src.trainer.spool_rollout")
    m._root = root
    return m


def q(s):
    return sum(b < s for b in BOARD) / len(BOARD) + 0.5 * sum(b == s for b in BOARD) / len(BOARD)


def ventry(test, val):
    """An experiment's grade.json entry as the task's verifier writes it (rewards per split; BOARD, higher is better)."""
    from src.rollout.accum_verifier.grade_experiments import experiment_entry
    return experiment_entry({"score": test, "valid": test is not None}, {"score": val, "valid": val is not None},
                            BOARD, False)


def vgrade(entries: dict) -> dict:
    from src.rollout.accum_verifier.grade_experiments import reward_spec
    return {"experiments": entries, "reward_spec": reward_spec(BOARD, False, -0.1)}


def vpriv(test, val=None, **kw):
    """A private.json record entry with the verifier's rewards (src/rollout/lab_record.py merge)."""
    e = ventry(test, val)
    return {"test_score": test, "test_valid": test is not None, "reward": e["reward"], **kw}


# --- accum_raw ---------------------------------------------------------------------------------------------------
def traj(val=0.5, sha="h1", status="submitted", signed=True, archive=()):
    rec = {"id": "e1", "tag": "exp", "status": status, "score": val, "sha256": sha,
           "signed": sign(val) if signed and status == "submitted" else ("score=1 sig=0000000000000000" if status == "submitted" else None)}
    return {"store": [rec], "archive": list(archive)}


def test_raw_reasons(sr):
    g = {"experiments": {"exp": {"score": 0.55, "valid": True}}}
    assert sr.accum_raw(COMP, traj(), g, {})["test"] == 0.55
    assert sr.accum_raw(COMP, traj(status="no-submission"), g, {})["why"] == "no submission"
    assert sr.accum_raw(COMP, traj(signed=False), g, {})["why"] == "unverified signature"
    assert sr.accum_raw(COMP, traj(), {"experiments": {"exp": {"score": None, "valid": False}}}, {})["why"] == "invalid on test"
    arch = [{"id": "a1", "sha256": "h1", "score": 0.1}]
    assert sr.accum_raw(COMP, traj(archive=arch), g, {})["why"] == "copy of an earlier record"
    arch = [{"id": "a1", "sha256": "zz", "score": 0.5}]
    priv = {"a1": {"test_score": 0.55, "test_valid": True}}
    r = sr.accum_raw(COMP, traj(archive=arch), g, priv)
    assert r["why"] == "copy of an earlier record"                       # same val AND test score
    priv = {"a1": {"test_score": 0.65, "test_valid": True}}
    r = sr.accum_raw(COMP, traj(archive=arch), g, priv)
    assert r["test"] == 0.55 and r["snap_tests"] == [0.65]               # same val only: not a copy


# --- accum_advantages (pure) ---------------------------------------------------------------------------------------
def E(trial, t, fin, task=COMP):
    return {"trial": trial, "task": task, "t": t, "finished": fin}


def test_window_edges_and_min_peers(sr):
    exps = [E("a", 0, 10), E("b", 4, 11), E("c", 5, 12), E("d", 9, 13), E("x", 0, 10, task=COMP2)]
    R = {"a": 0.2, "b": 0.4, "c": 0.6, "d": 0.8, "x": 1.0}
    adv = sr.accum_advantages(exps, now=20, R=R)
    # a: peers within 4 -> only b (t=4); c (t=5) is outside -> 1 peer < 2, not timed out -> not trainable
    assert "a" not in adv
    # b: peers a (0), c (5) -> |dt| 4 and 1
    assert adv["b"][1] == "peers" and adv["b"][0] == pytest.approx(0.4 - (0.2 + 0.6) / 2)
    # c: peers b (4), d (9) -> |dt| 1 and 4; a (dt 5) excluded
    assert set(adv["c"][2]) == {"b", "d"}
    # d: only c -> waits; other task never counts
    assert "d" not in adv and "x" not in adv


def test_late_peers_and_unfinished(sr):
    exps = [E("a", 0, 10), E("b", 1, 50), E("c", 2, 60)]
    R = {"a": 0.5, "b": 0.3, "c": 0.1}
    assert "a" not in sr.accum_advantages(exps, now=40, R=R)            # peers not finished yet
    adv = sr.accum_advantages(exps, now=70, R=R)                        # later starters finished: now trainable
    assert adv["a"] == (pytest.approx(0.5 - 0.2), "peers", ["b", "c"])


def test_timeout_fallback(sr):
    exps = [E("old%d" % i, i, i) for i in range(10)] + [E("e", 30, 100)]
    R = {e["trial"]: i / 10 for i, e in enumerate(exps)}
    assert "e" not in sr.accum_advantages(exps, now=150, R=R)           # no peers in window, not timed out
    a, case, peers = sr.accum_advantages(exps, now=200, R=R)["e"]
    last8 = [f"old{i}" for i in range(2, 10)]
    assert case == "fallback" and peers == last8
    assert a == pytest.approx(R["e"] - sum(R[p] for p in last8) / 8)
    a, case, _ = sr.accum_advantages([E("solo", 0, 0)], now=500, R={"solo": 0.7})["solo"]
    assert case == "fallback-empty" and a == pytest.approx(0.7)


# --- end to end from files -----------------------------------------------------------------------------------------
def _calls(trial, n, v=0):
    out, prompt = [], [1, 2, 3]
    for i in range(n):
        out.append({"id": f"{trial}-{i}", "trial": trial, "ts": i, "prompt_token_ids": list(prompt),
                    "response_token_ids": [10 + i], "response_logprobs": [-0.1], "ids_logprobs_aligned": True,
                    "weight_version": v})
        prompt = prompt + [10 + i, 99]
    return out


def make_exp(root, trial, t, test, val=0.5, sha=None, finished=True, v=0, grade=True, index=True):
    d = root / "trials" / trial / "x"
    (d / "agent").mkdir(parents=True); (d / "verifier").mkdir()
    rec = {"id": "r" + trial, "tag": "exp", "status": "submitted" if test is not None else "no-submission",
           "score": val, "sha256": sha or ("h" + trial), "signed": sign(val) if test is not None else None}
    (d / "agent" / "trajectory.json").write_text(json.dumps({"store": [rec], "archive": []}))
    if grade:
        (d / "verifier" / "grade.json").write_text(json.dumps(
            vgrade({"exp": ventry(test, val)} if test is not None else {})))
    if finished:
        (d / "result.json").write_text("{}")
    if index is True:
        (root / "lab_index" / f"{trial}.json").write_text(json.dumps({"task": COMP, "t": t}))
    elif index == "bad":
        (root / "lab_index" / f"{trial}.json").write_text("{not json")
    with open(root / "spool" / f"{trial}.jsonl", "w") as fh:
        for c in _calls(trial, 3, v):
            fh.write(json.dumps(c) + "\n")


def test_eligible_end_to_end(sr, capsys):
    root = sr._root
    make_exp(root, f"{COMP}__1", 0, 0.55)
    make_exp(root, f"{COMP}__2", 1, 0.25)
    make_exp(root, f"{COMP}__3", 2, None)                              # no submission -> NOVAL
    make_exp(root, f"{COMP}__4", 3, 0.95, finished=False)               # still running: not a peer yet
    make_exp(root, f"{COMP}__5", 0, 0.5, grade=False)                   # stopped: no grades -> skipped
    make_exp(root, f"{COMP}__6", 0, 0.5, index="bad")                   # malformed index -> skipped
    out = sr._lab_accum_eligible(set(), 0)
    by = {seg[0]["trial"]: a for seg, a in out}
    n = sr.LAB_NOVAL_R
    assert by[f"{COMP}__1"] == pytest.approx(q(.55) - (q(.25) + n) / 2)
    assert by[f"{COMP}__2"] == pytest.approx(q(.25) - (q(.55) + n) / 2)
    assert by[f"{COMP}__3"] == pytest.approx(n - (q(.55) + q(.25)) / 2)
    assert set(by) == {f"{COMP}__1", f"{COMP}__2", f"{COMP}__3"}
    log = capsys.readouterr().out
    assert "skipped (no trajectory or no test grades" in log and "skipped (unreadable lab_index)" in log
    assert f"accum exp {COMP}__1 task {COMP} t=0" in log and "case=peers" in log
    # freeze: train __1, then a late peer arrives; __1 keeps its advantage, __4 becomes trainable
    batch = [x for x in out if x[0][0]["trial"] == f"{COMP}__1"]
    sr._save_consumed(set()); sr.accum_fix_consumed(batch)
    (root / "trials" / f"{COMP}__4" / "x" / "result.json").write_text("{}")
    out2 = {seg[0]["trial"]: a for seg, a in sr._lab_accum_eligible(set(), 0)}
    assert out2[f"{COMP}__1"] == pytest.approx(by[f"{COMP}__1"])
    assert f"{COMP}__4" in out2 and out2[f"{COMP}__2"] != pytest.approx(by[f"{COMP}__2"])
    assert json.loads(sr._ACCUM_FIXED_FILE.read_text())[f"{COMP}__1"][0] == pytest.approx(by[f"{COMP}__1"])


def test_staleness_and_timeout_from_files(sr, monkeypatch):
    root = sr._root
    make_exp(root, f"{COMP}__1", 0, 0.55, v=0)
    monkeypatch.setattr(sr, "MAX_STALENESS", "2")
    assert sr._lab_accum_eligible(set(), 0) == []                       # alone: waits for peers
    monkeypatch.setenv("SPOOL_NOW", str(1e12))                          # long after: fallback-empty
    out = sr._lab_accum_eligible(set(), 1)
    assert len(out) == 1 and out[0][1] == pytest.approx(q(.55))
    assert sr._lab_accum_eligible(set(), 5) == []                       # step 5: weights of step 0 too stale


def test_reward_split_and_validate_off(sr):
    g = {"experiments": {"exp": {"score": 0.55, "valid": True}}}
    on_test = sr.accum_raw(COMP, traj(val=0.45), g, {}, split="test", validate=True)
    on_val = sr.accum_raw(COMP, traj(val=0.45), g, {}, split="val", validate=True)
    assert on_test["test"] == 0.55 and on_test["split"] == "test"
    assert on_val["test"] == 0.45 and on_val["split"] == "val"
    # off: no signed score; the signature check and the val part of the copy guard drop out
    t_off = {"store": [{"id": "e1", "tag": "exp", "status": "submitted", "score": None, "signed": None,
                        "self_score": 0.9, "sha256": "h1"}], "archive": []}
    assert sr.accum_raw(COMP, t_off, g, {}, split="test", validate=True)["why"] == "unverified signature"
    off = sr.accum_raw(COMP, t_off, g, {}, split="test", validate=False)
    assert off["test"] == 0.55 and off["why"] == ""
    t_off["archive"] = [{"id": "a1", "sha256": "zz", "score": None}]
    priv = {"a1": {"test_score": 0.55, "test_valid": True}}
    assert sr.accum_raw(COMP, t_off, g, priv, split="test", validate=False)["why"] == "copy of an earlier record"
    priv = {"a1": {"test_score": 0.5, "test_valid": True}}
    assert sr.accum_raw(COMP, t_off, g, priv, split="test", validate=False)["test"] == 0.55


def test_val_split_refused_when_validate_off(tmp_path, monkeypatch):
    monkeypatch.setenv("SPOOL_REWARD", "lab_accum"); monkeypatch.setenv("SPOOL_LAB_REWARD_SPLIT", "val")
    monkeypatch.setenv("LAB_VALIDATE", "off"); monkeypatch.setenv("SPOOL_DIR", str(tmp_path))
    sys.modules.pop("src.trainer.spool_rollout", None)
    with pytest.raises(ValueError, match="LAB_VALIDATE=off"):
        importlib.import_module("src.trainer.spool_rollout")
    sys.modules.pop("src.trainer.spool_rollout", None)


def test_overfitting_monitor(sr, capsys):
    g = vgrade({"exp": ventry(0.35, 0.75)})
    raw = sr.accum_raw(COMP, traj(val=0.75), g, {}, split="val", validate=True)
    assert raw["test"] == 0.75 and raw["mon_val"] == 0.75 and raw["mon_test"] == 0.35
    e = {**raw, "task": COMP}
    mon = sr._accum_monitor(e, {COMP: "higher"})
    assert mon["r_val"] == pytest.approx(q(.75)) and mon["r_test"] == pytest.approx(q(.35)) and mon["mon_both"]
    st = [dict(mon, case="peers"), {"r_val": sr.LAB_NOVAL_R, "r_test": sr.LAB_NOVAL_R, "mon_both": False, "case": "fallback"}]
    met = sr._accum_batch_metrics(st, 2)
    assert met["batch/accum_val_test_gap"] == pytest.approx(q(.75) - q(.35))
    assert met["batch/accum_R_val_mean"] == pytest.approx((q(.75) + sr.LAB_NOVAL_R) / 2)
    assert met["batch/accum_fallback_frac"] == 0.5
    # end to end: the per-experiment log line carries val, test, R(val), R(test)
    root = sr._root
    make_exp(root, f"{COMP}__1", 0, 0.55, val=0.5); make_exp(root, f"{COMP}__2", 1, 0.25, val=0.5)
    make_exp(root, f"{COMP}__3", 1, 0.65, val=0.6)
    sr._lab_accum_eligible(set(), 0)
    log = capsys.readouterr().out
    assert "monitor: val=0.5 test=0.55 R(val)=" in log and "R(test)=" in log


# --- accum2: frontier advantage, window = max staleness -----------------------------------------------------------
def _reload(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    sys.modules.pop("src.trainer.spool_rollout", None)
    return importlib.import_module("src.trainer.spool_rollout")


def test_window_defaults_to_max_staleness(sr, monkeypatch):
    monkeypatch.delenv("SPOOL_LAB_WINDOW", raising=False)
    assert _reload(monkeypatch, SPOOL_MAX_STALENESS=6).LAB_WINDOW == 6
    assert _reload(monkeypatch, SPOOL_MAX_STALENESS=6, SPOOL_LAB_WINDOW=3).LAB_WINDOW == 3


def test_frontier_refs(sr):
    snap = [0.1, 0.5, 0.3, 0.9, 0.7]
    assert sr.frontier_ref("x", snap, "best") == 0.9
    assert sr.frontier_ref("x", snap, "topk", 3) == 0.5           # 3rd best
    assert sr.frontier_ref("x", snap[:2], "topk", 5) == 0.1       # fewer than K -> worst
    r1 = sr.frontier_ref("trial-a", snap, "randk", 3)
    assert r1 == sr.frontier_ref("trial-a", snap, "randk", 3)     # reproducible across restarts
    assert r1 in snap and r1 >= sorted(snap)[2]                   # max of 3 of 5 >= 3rd smallest
    assert sr.frontier_ref("x", snap, "randk", 99) == 0.9         # K >= n -> best
    assert sr.frontier_ref("x", [], "best") is None


def test_frontier_term_and_combination(sr):
    assert sr.frontier_term(0.8, 0.6, True) == pytest.approx(0.2)
    assert sr.frontier_term(0.5, 0.6, True) == 0.0                # below the bar
    assert sr.frontier_term(0.8, None, True) == 0.0               # empty snapshot
    assert sr.frontier_term(0.8, 0.1, False) == 0.0               # no scored submission / copy
    assert sr.combine_advantage(0.2, 0.4, 0.0) == 0.2             # alpha 0 = accum1
    assert sr.combine_advantage(0.2, 0.4, 0.5) == pytest.approx(0.3)
    assert sr.combine_advantage(-0.3, 0.0, 1.0) == 0.0
    # a copy of the best record never clears the best bar
    assert sr.frontier_term(0.6, sr.frontier_ref("c", [0.2, 0.6, 0.6], "best"), True) == 0.0


def test_bad_frontier_settings_refused(sr, monkeypatch):
    for env in ({"SPOOL_LAB_ALPHA": 1.5}, {"SPOOL_LAB_FRONTIER_REF": "mean"}, {"SPOOL_LAB_FRONTIER_K": 0}):
        with pytest.raises(ValueError):
            _reload(monkeypatch, **env)
        for k in env:
            monkeypatch.delenv(k)


def test_frontier_end_to_end(sr, monkeypatch, capsys):
    root = sr._root
    make_exp(root, f"{COMP}__1", 0, 0.55)
    make_exp(root, f"{COMP}__2", 1, 0.25)
    # __3 started from a snapshot holding one archived record with test score 0.40 and beats it
    make_exp(root, f"{COMP}__3", 1, 0.85)
    tf = root / "trials" / f"{COMP}__3" / "x" / "agent" / "trajectory.json"
    tr = json.loads(tf.read_text()); tr["archive"] = [{"id": "old", "sha256": "hold", "score": 0.4, "status": "submitted"}]
    tf.write_text(json.dumps(tr))
    (root / "records" / COMP).mkdir(parents=True, exist_ok=True)
    (root / "records" / COMP / "private.json").write_text(json.dumps({"old": vpriv(0.40, 0.4)}))
    monkeypatch.setattr(sr, "LAB_ALPHA", 0.5)
    by = {seg[0]["trial"]: a for seg, a in sr._lab_accum_eligible(set(), 0)}
    peer3 = q(.85) - (q(.55) + q(.25)) / 2
    assert by[f"{COMP}__3"] == pytest.approx(0.5 * peer3 + 0.5 * (q(.85) - q(.40)))
    peer1 = q(.55) - (q(.25) + q(.85)) / 2
    assert by[f"{COMP}__1"] == pytest.approx(0.5 * peer1)          # empty snapshot: no frontier term
    log = capsys.readouterr().out
    assert "frontier[best]=" in log and "alpha=0.5" in log


def test_normalized_terms(sr):
    rng = 1.0 - min(0.0, sr.LAB_NOVAL_R)
    assert sr.frontier_term(0.9, 0.8, True, normalize=True) == pytest.approx(0.5)   # closed half the headroom
    assert sr.frontier_term(0.97, 0.95, True, normalize=True) == pytest.approx(0.4)
    assert sr.frontier_term(1.0, 1.0, True, normalize=True) == 0.0                 # no headroom
    assert sr.frontier_term(0.5, 0.8, True, normalize=True) == 0.0
    assert sr.combine_advantage(rng, 0.0, 0.0, normalize=True) == pytest.approx(1.0)  # peer term max -> 1
    assert sr.combine_advantage(0.2, 0.5, 0.5, normalize=True) == pytest.approx(0.5 * 0.2 / rng + 0.25)
    assert sr.combine_advantage(0.2, 0.5, 0.5, normalize=False) == pytest.approx(0.35)


def test_normalize_default_follows_alpha(sr, monkeypatch):
    monkeypatch.delenv("SPOOL_LAB_NORMALIZE", raising=False)
    assert _reload(monkeypatch, SPOOL_LAB_ALPHA=0).LAB_NORMALIZE is False   # accum1 unchanged
    assert _reload(monkeypatch, SPOOL_LAB_ALPHA=0.5).LAB_NORMALIZE is True
    assert _reload(monkeypatch, SPOOL_LAB_ALPHA=0.5, SPOOL_LAB_NORMALIZE=0).LAB_NORMALIZE is False
    monkeypatch.delenv("SPOOL_LAB_ALPHA"); monkeypatch.delenv("SPOOL_LAB_NORMALIZE")
