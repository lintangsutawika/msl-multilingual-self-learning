"""Lending MSL pool nodes to a trainer (src/pool/msl_lend.py, docs/port/platoon-lend.md) against fake keyed engines."""
import json

import pytest

import msl_lend
import msl_pool as mp
from fake_engines import make_pool, refresh_nodes
from harnessforge.pool.sglang import PoolError


@pytest.fixture
def pool(tmp_path):
    cfg, spec, engines = make_pool(tmp_path)
    yield cfg, spec, engines
    for e in engines:
        e.close()


def test_single_key_writes_one_secret(tmp_path):
    cfg, _, engines = make_pool(tmp_path, single_key=True)
    assert mp.read_key(cfg, "api_key") == mp.read_key(cfg, "admin_api_key")
    for e in engines:
        e.close()
    cfg2, _, engines2 = make_pool(tmp_path / "split", single_key=False)
    assert mp.read_key(cfg2, "api_key") != mp.read_key(cfg2, "admin_api_key")
    for e in engines2:
        e.close()


def test_lend_then_unlend(pool, tmp_path):
    cfg, spec, engines = pool
    run_dir = tmp_path / "trainer-x"
    rec = msl_lend.lend(cfg, [1], to="msl-backend-x", run_dir=run_dir, spec_path=str(spec), drain_timeout=5)
    assert rec["status"] == "lent" and rec["nodes"] == [1]
    assert rec["engines"] == [engines[1].url.split("://")[1]] and rec["policy"] == "0"
    assert json.loads((run_dir / "rollout.json").read_text())["status"] == "lent"
    # key file paths only, never the key
    assert mp.read_key(cfg) not in (run_dir / "rollout.json").read_text()
    lent = mp.pool_dir(cfg).pool()["lent"]
    assert set(lent) == {"1"} and lent["1"]["to"] == "msl-backend-x" and lent["1"]["forward"] is True
    assert lent["1"]["on_restart"] == "latest"
    pol = json.loads((run_dir / "engine_restart_policy.json").read_text())
    assert pol["id"] == "0" and pol["path"] == cfg["policy"]["path"]
    # the checks authenticated (keyed engine, /server_info + /model_info need the API key)
    assert engines[1].denied == []
    # the pool's own view: lent engines are out of load()/resync()/floor
    assert mp.get_pool(cfg).engines() == [engines[0].url]
    assert set(mp.engine_versions(cfg)) == {engines[0].url}

    engines[1].weight_version = "3"   # as after the backend's third disk-delta sync
    st = msl_lend.lent_status(cfg)
    assert st["lent"]["1"]["engines"] == {engines[1].url: 3}

    out = msl_lend.unlend(cfg, to="msl-backend-x", run_dir=run_dir)
    assert out["returned"] == [1] and out["versions"] == {engines[1].url: 0}
    upd = [h for h in engines[1].hits if h["path"] == "/update_weights_from_disk"]
    assert upd and upd[-1]["body"]["weight_version"] == "0" and upd[-1]["body"]["model_path"] == cfg["policy"]["path"]
    assert engines[1].denied == [] and engines[0].hits == []
    assert not mp.pool_dir(cfg).pool().get("lent")
    assert json.loads((run_dir / "rollout.json").read_text())["status"] == "returned"
    assert msl_lend.unlend(cfg, to="msl-backend-x")["returned"] == []   # idempotent


def test_lend_split_keys_unlend_uses_admin_key(tmp_path):
    cfg, spec, engines = make_pool(tmp_path, single_key=False)
    try:
        msl_lend.lend(cfg, [0, 1], to="r", run_dir=tmp_path / "t", drain_timeout=5)
        engines[0].weight_version = engines[1].weight_version = "7"
        msl_lend.unlend(cfg, to="r", run_dir=tmp_path / "t")
        assert all(e.weight_version == "0" and e.denied == [] for e in engines)
    finally:
        for e in engines:
            e.close()


@pytest.mark.parametrize("what", ["model_path", "weight_version"])
def test_lend_refused_and_returned(pool, tmp_path, what):
    cfg, _, engines = pool
    if what == "model_path":
        engines[1].model_path = "/somewhere/else"
    else:
        engines[1].weight_version = "12"   # a previous trainer's weights
    with pytest.raises(PoolError, match=what):
        msl_lend.lend(cfg, [1], to="r", run_dir=tmp_path / "t", drain_timeout=5)
    assert not mp.pool_dir(cfg).pool().get("lent")          # returned
    rec = json.loads((tmp_path / "t" / "rollout.json").read_text())
    assert rec["status"] == "refused" and rec["problems"]


def test_lend_refuses_old_agents_and_other_runs(tmp_path):
    cfg, _, engines = make_pool(tmp_path, features=())
    try:
        with pytest.raises(PoolError, match="predates lending"):
            msl_lend.lend(cfg, [1], to="r", run_dir=tmp_path / "t", drain_timeout=5)
        refresh_nodes(cfg, engines)
        msl_lend.lend(cfg, [1], to="r", run_dir=tmp_path / "t", drain_timeout=5)
        with pytest.raises(PoolError, match="lent to 'r'"):
            msl_lend.lend(cfg, [1], to="other", run_dir=tmp_path / "o", drain_timeout=5)
        msl_lend.lend(cfg, [1], to="r", run_dir=tmp_path / "t", drain_timeout=5)   # same run again: fine
    finally:
        for e in engines:
            e.close()


def test_lend_refuses_policy_mismatch(pool, tmp_path):
    cfg, _, _ = pool
    with pytest.raises(PoolError, match="trainer starts from"):
        msl_lend.lend(cfg, [1], to="r", run_dir=tmp_path / "t", hf_checkpoint="/other/ckpt")
    assert not mp.pool_dir(cfg).pool().get("lent")


def test_failed_unlend_keeps_nodes_lent(pool, tmp_path):
    cfg, _, engines = pool
    msl_lend.lend(cfg, [1], to="r", run_dir=tmp_path / "t", drain_timeout=5)
    engines[1].admin_key = "rotated"          # the reload is refused (401)
    with pytest.raises(PoolError):
        msl_lend.unlend(cfg, to="r", run_dir=tmp_path / "t")
    lent = mp.pool_dir(cfg).pool()["lent"]
    assert lent["1"]["to"] == "r" and lent["1"]["forward"] is False   # no longer forwarded to, still lent
    rec = json.loads((tmp_path / "t" / "rollout.json").read_text())
    assert rec["status"] == "lent" and "unlend_error" in rec


def test_cli_lend_lent_unlend(pool, tmp_path, capsys):
    cfg, spec, engines = pool
    assert mp.main(["lend", str(spec), "--to", "r", "--node", "1", "--run-dir", str(tmp_path / "t"),
                    "--drain-timeout", "5"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "lent"
    assert mp.main(["lent", str(spec)]) == 0
    st = json.loads(capsys.readouterr().out)
    assert list(st["lent"]) == ["1"] and st["pool_policy"] == "0"
    assert mp.main(["unlend", str(spec), "--to", "r", "--run-dir", str(tmp_path / "t")]) == 0
    assert json.loads(capsys.readouterr().out)["returned"] == [1]
