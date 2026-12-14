"""SPOOL_LAB_SELECTOR=1: the selector's advantage A_sel = w [R_test(nominee) - R_test(best-val)] (agree -> 0, better
-> positive, worse -> negative, no nomination -> -0.1), end to end from selection files, logging and batch metrics;
experiments' advantages unchanged."""
import importlib, json, sys

import pytest

from tests.accum.test_spool_accum import COMP, COMP2, KEY, BOARD, make_exp, _calls, q  # noqa: F401


def make_sr(tmp_path, monkeypatch):
    """As tests/accum/test_spool_accum.py's sr fixture."""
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


@pytest.fixture
def sr(tmp_path, monkeypatch):
    monkeypatch.setenv("SPOOL_LAB_SELECTOR", "1")
    return make_sr(tmp_path, monkeypatch)


def test_sel_advantage_cases(sr):
    cands = ["a", "b", "c"]  # best validation first
    r = {"a": 0.5, "b": 0.7, "c": 0.2}
    assert sr.sel_advantage("a", cands, r) == (0.0, "agree")
    assert sr.sel_advantage("b", cands, r) == (pytest.approx(0.2), "differ")
    assert sr.sel_advantage("c", cands, r) == (pytest.approx(-0.3), "differ")
    assert sr.sel_advantage(None, cands, r) == (-0.1, "no-nomination")
    assert sr.sel_advantage("zzz", cands, r) == (-0.1, "no-nomination")
    assert sr.sel_advantage("b", cands, r, weight=2.0)[0] == pytest.approx(0.4)


def write_sel(root, trial, cands, nominee, private, skipped=None):
    (root / "selections").mkdir(exist_ok=True)
    (root / "selections" / f"{trial}.json").write_text(json.dumps({
        "candidates": [{"id": i, "score": v} for i, v in cands], "best_val": cands[0][0], "nominee": nominee,
        "skipped": skipped, "task": COMP, "t": len(cands)}))
    (root / "records" / COMP).mkdir(parents=True, exist_ok=True)
    (root / "records" / COMP / "private.json").write_text(json.dumps(private))
    with open(root / "spool" / f"{trial}.jsonl", "w") as fh:
        for c in _calls(trial, 2):
            fh.write(json.dumps(c) + "\n")


PRIV = {"ea": {"test_score": 0.45, "test_valid": True}, "eb": {"test_score": 0.75, "test_valid": True},
        "ec": {"test_score": None, "test_valid": False}}
CANDS = [("ea", 0.9), ("eb", 0.8), ("ec", 0.7)]


def test_sel_end_to_end(sr, capsys):
    root = sr._root
    write_sel(root, f"{COMP}__1213000000sel1", CANDS, "eb", PRIV)          # better on test
    write_sel(root, f"{COMP}__1213000000sel2", CANDS, "ea", PRIV)          # agree
    write_sel(root, f"{COMP}__1213000000sel3", CANDS, "ec", PRIV)          # invalid on test -> worse
    write_sel(root, f"{COMP}__1213000000sel4", CANDS, None, PRIV)          # no nomination
    write_sel(root, f"{COMP}__1213000000sel5", CANDS, None, PRIV, skipped="1 candidate(s)")
    out = sr._eligible(set(), 0)
    adv = {seg[0]["trial"]: a for seg, a in out}
    assert adv[f"{COMP}__1213000000sel1"] == pytest.approx(q(0.75) - q(0.45))
    assert adv[f"{COMP}__1213000000sel2"] == 0.0
    assert adv[f"{COMP}__1213000000sel3"] == pytest.approx(-0.1 - q(0.45))
    assert adv[f"{COMP}__1213000000sel4"] == pytest.approx(-0.1)
    assert f"{COMP}__1213000000sel5" not in adv
    log = capsys.readouterr().out
    line = next(l for l in log.splitlines() if "accum sel" in l and "sel1" in l)
    assert "nominee=eb best-val=ea case=differ" in line and "R_test=" in line and "R_val=" in line
    # batch metrics: selectors separate from experiments
    m = sr._episode_metrics(out)
    assert m["batch/sel_count"] == 4
    assert m["batch/sel_agree_frac"] == pytest.approx(1 / 3)
    assert m["batch/sel_gain_mean"] == pytest.approx(((q(0.75) - q(0.45)) + 0 + (-0.1 - q(0.45))) / 3)
    assert m["batch/sel_A_mean"] == pytest.approx(sum(adv.values()) / 4)


def test_experiments_unchanged_with_selectors(sr, monkeypatch):
    """Experiments' advantages are identical with and without selector episodes in the spool."""
    root = sr._root
    for i, (tr, t, x) in enumerate([("a", 0, 0.35), ("b", 1, 0.55), ("c", 2, 0.75)]):
        make_exp(root, f"{COMP}__{tr}", t, x)
    base = {seg[0]["trial"]: a for seg, a in sr._eligible(set(), 0)}
    write_sel(root, f"{COMP}__1213000000sel1", CANDS, "eb", PRIV)
    with_sel = {seg[0]["trial"]: a for seg, a in sr._eligible(set(), 0)}
    assert {k: v for k, v in with_sel.items() if "sel" not in k} == base and len(with_sel) == len(base) + 1


def test_sel_staleness_and_frozen(sr, monkeypatch):
    root = sr._root
    write_sel(root, f"{COMP}__1213000000sel1", CANDS, "eb", PRIV)
    monkeypatch.setattr(sr, "MAX_STALENESS", "2")
    assert sr._eligible(set(), 5) == []                                     # weights of step 0, step 5: stale
    batch = sr._eligible(set(), 1)
    sr.accum_fix_consumed(batch)
    assert sr._ACCUM_FIXED[f"{COMP}__1213000000sel1"][0] == pytest.approx(q(0.75) - q(0.45))


def test_sel_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("SPOOL_LAB_SELECTOR", raising=False)
    m = make_sr(tmp_path, monkeypatch)
    write_sel(m._root, f"{COMP}__1213000000sel1", CANDS, "eb", PRIV)
    assert m._eligible(set(), 0) == [] and "batch/sel_count" not in m._episode_metrics([])
