"""src/lab_credit as a library (no miles imports): rewards come from the verifier (grade.json / private.json); a
grade without rewards is skipped unless replaying with the verifier backfill, which gives the same advantages; the
engine used directly equals the MILES adapter; config; the dispatcher's saturated-task exclusion."""
import importlib, json, subprocess, sys
from pathlib import Path

import pytest

from test_spool_accum import COMP, BOARD, make_exp, q, sr, ventry, vpriv  # noqa: F401  (sr: fixture)

REPO = Path(__file__).resolve().parents[2]


def test_no_miles_or_platoon_imports():
    code = ("import sys; sys.path.insert(0, %r); import src.lab_credit, src.lab_credit.engine; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('miles', 'platoon', 'tinker', 'torch')]; "
            "print(bad); sys.exit(1 if bad else 0)") % str(REPO)
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def _strip_rewards(root: Path):
    """Rewrite every grade.json / private.json as the verifier wrote them before rewards (accum1)."""
    for g in root.glob("trials/*/*/verifier/grade.json"):
        d = json.loads(g.read_text())
        d.pop("reward_spec", None)
        d["experiments"] = {k: {"score": v["score"], "valid": v["valid"]} for k, v in d["experiments"].items()}
        g.write_text(json.dumps(d))
    for p in root.glob("records/*/private.json"):
        d = json.loads(p.read_text())
        p.write_text(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "reward"} for k, v in d.items()}))


def _world(root):
    make_exp(root, f"{COMP}__1", 0, 0.55, val=0.5)
    make_exp(root, f"{COMP}__2", 1, 0.25, val=0.3)
    make_exp(root, f"{COMP}__3", 2, None)
    make_exp(root, f"{COMP}__4", 2, 0.85, val=0.8)
    tf = root / "trials" / f"{COMP}__4" / "x" / "agent" / "trajectory.json"
    tr = json.loads(tf.read_text())
    tr["archive"] = [{"id": "old", "sha256": "hold", "score": 0.4, "status": "submitted"}]
    tf.write_text(json.dumps(tr))
    (root / "records" / COMP).mkdir(parents=True, exist_ok=True)
    (root / "records" / COMP / "private.json").write_text(json.dumps({"old": vpriv(0.45, 0.4)}))


@pytest.mark.parametrize("split", ["val", "test"])
def test_backfill_equals_verifier_rewards(sr, split):
    """A replay of a run graded before the verifier wrote rewards (SPOOL_REWARD_BACKFILL=verifier) gives exactly the
    advantages and log lines of the same run graded with rewards; without the backfill it is skipped."""
    import os
    from src.lab_credit import LabConfig, LabCredit
    root = sr._root
    _world(root)
    env = {**os.environ, "SPOOL_LAB_ALPHA": "0.5", "SPOOL_LAB_FRONTIER_REF": "best", "SPOOL_LAB_REWARD_SPLIT": split,
           "SPOOL_SEG_INDEX": "off"}
    logs = []
    a = LabCredit(LabConfig.from_env(env), log=logs.append).eligible(set(), 0, now=1e12)
    assert a and not any("skipped" in l for l in logs)
    _strip_rewards(root)
    logs2 = []
    assert LabCredit(LabConfig.from_env(env), log=logs2.append).eligible(set(), 0, now=1e12) == []
    assert any("grade.json has no verifier rewards" in l for l in logs2)
    logs3 = []
    b = LabCredit(LabConfig.from_env({**env, "SPOOL_REWARD_BACKFILL": "verifier"}), log=logs3.append).eligible(
        set(), 0, now=1e12)
    assert [(s[0]["id"], x) for s, x in a] == [(s[0]["id"], x) for s, x in b]   # bit-identical advantages
    assert [l.split("  [cases")[0] for l in logs] == [l.split("  [cases")[0] for l in logs3]


def test_engine_equals_adapter(sr):
    from src.lab_credit import LabCredit
    root = sr._root
    _world(root)
    via_adapter = [(s[0]["id"], a) for s, a in sr._lab_accum_eligible(set(), 0)]
    direct = [(s[0]["id"], a) for s, a in LabCredit(sr.LAB_CFG, log=lambda m: None).eligible(set(), 0)]
    assert via_adapter == direct and len(direct) == 4
    # R of __4 is the verifier's val/test reward (val split by default here: test), the frontier from private.json
    raw = sr.LC.raw[f"{COMP}__4"]
    assert raw["r"] == pytest.approx(q(0.85)) and raw["snap_r"] == [pytest.approx(q(0.45))]


def test_settings_forwarded_to_the_layer(sr, monkeypatch):
    monkeypatch.setattr(sr, "MAX_STALENESS", "3")
    assert sr.LAB_CFG.max_staleness == 3 and sr.MAX_STALENESS == "3"
    monkeypatch.setattr(sr, "LAB_ALPHA", 0.25)
    assert sr.LAB_CFG.alpha == 0.25
    monkeypatch.undo()
    assert sr.LAB_CFG.max_staleness is None and sr.LAB_CFG.alpha == 0.0


def test_config_from_env():
    from src.lab_credit import LabConfig
    c = LabConfig.from_env({"SPOOL_DIR": "/x/spool", "SPOOL_MAX_STALENESS": "6", "SPOOL_LAB_WINDOW": "",
                            "SPOOL_LAB_ALPHA": "0.5"})
    assert c.window == 6 and c.normalize and c.max_staleness == 6 and c.fixed_file == Path("/x/accum_fixed.json")
    assert LabConfig.from_env({"SPOOL_DIR": "/x/spool"}).window == 4
    with pytest.raises(ValueError):
        LabConfig.from_env({"SPOOL_LAB_REWARD_SPLIT": "val", "LAB_VALIDATE": "off"})
    LabConfig.from_env({"SPOOL_LAB_REWARD_SPLIT": "val", "LAB_VALIDATE": "off"}, check_reward_split=False)


def test_dispatch_excludes_saturated(tmp_path):
    from src.rollout import dispatch
    f = tmp_path / "sat.json"
    f.write_text(json.dumps(["a", "b"]))
    assert dispatch.saturated_tasks({}) is None
    assert dispatch.saturated_tasks({"DISPATCH_EXCLUDE_SATURATED": "0", "SATURATED": str(f)}) is None
    assert dispatch.saturated_tasks({"DISPATCH_EXCLUDE_SATURATED": "1", "SATURATED": str(f)}) == {"a", "b"}
    g = tmp_path / "sat2.json"
    g.write_text(json.dumps({"c": "why", "_comment": "x"}))
    assert dispatch.saturated_tasks({"DISPATCH_EXCLUDE_SATURATED": "1", "SATURATED": str(f),
                                     "DISPATCH_SATURATED": f"@{g}"}) == {"c"}
    with pytest.raises(OSError):
        dispatch.saturated_tasks({"DISPATCH_EXCLUDE_SATURATED": "1", "SATURATED": str(tmp_path / "missing.json")})
