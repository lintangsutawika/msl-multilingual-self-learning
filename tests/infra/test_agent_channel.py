"""The node agents' weights channel (src/infra/weights/agent_channel.py) and the WeightPusher using it: adapters copied
once per host and loaded from there, deltas applied by the agents (no /pull_weights), host-local cleanup."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "src" / "pool"), str(REPO / "tests" / "pool")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fake_engines import Engine  # noqa: E402
from src.infra.weights import agent_channel as AC  # noqa: E402
from src.infra.weights.pusher import LentEngines, WeightPusher  # noqa: E402

KEY = "k" * 64


@pytest.fixture
def setup(tmp_path, monkeypatch):
    local = tmp_path / "shm"
    monkeypatch.setenv("MSL_WEIGHTS_LOCAL_ROOTS", str(local))
    pool = tmp_path / "pools" / "msl-pool-x"
    (pool / "nodes").mkdir(parents=True)
    for n in (0, 1):
        (pool / "nodes" / f"{n}.json").write_text(json.dumps({"index": n, "features": ["lend", "weights"]}))
    workers = [AC.WeightsWorker(pool, n) for n in (0, 1)]
    for w in workers:
        w.start()
    lora = {"enable_lora": True, "max_lora_rank": 16, "max_loaded_loras": 5}
    engines = [Engine(api_key=KEY, admin_key=KEY, model_path="/base", name=f"e{i}", lora=lora) for i in range(2)]
    kf = tmp_path / "key"
    kf.write_text(KEY)
    lent = LentEngines(urls=[e.url for e in engines], engine_local_dir=str(local / "run" / "engine-local"),
                       hf_checkpoint=str(tmp_path / "base"), admin_key_file=str(kf), lora=True,
                       adapter_dir=str(tmp_path / "adapters"), lora_keep=2, pool_dir=str(pool), nodes=[0, 1])
    yield tmp_path, pool, workers, engines, lent
    for w in workers:
        w.stop()
    for e in engines:
        e.close()


def _adapter(d: Path, tag: str) -> Path:
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text(json.dumps({"r": 16}))
    (d / "adapter_model.safetensors").write_bytes(tag.encode() * 100)
    return d


def test_channel_requires_every_lent_node(setup):
    tmp, pool, _w, _e, _l = setup
    assert AC.AgentChannel.supported(pool, [0, 1])
    (pool / "nodes" / "1.json").write_text(json.dumps({"index": 1, "features": ["lend"]}))
    assert not AC.AgentChannel.supported(pool, [0, 1]) and not AC.AgentChannel.supported(pool, [])


def test_adapters_are_staged_host_local_and_loaded_from_there(setup):
    tmp, pool, _w, engines, lent = setup
    p = WeightPusher(lent, tmp / "rec", model_id="m", log=lambda s: None)
    assert p.channel is not None
    for v in (1, 2, 3):
        rec = p.push_adapter(_adapter(tmp / "src" / str(v), f"v{v}"), v)
        local = Path(lent.host_root) / "adapters" / f"m@{v}"
        assert rec["load_path"] == str(local) and (local / "adapter_model.safetensors").read_bytes() == f"v{v}".encode() * 100
        assert all(e.adapters[f"m@{v}"] == str(local) for e in engines)
    # keep 2: m@1 unloaded and its host-local copy removed (the /groups copy stays for the exports)
    import time
    for _ in range(50):
        if not (Path(lent.host_root) / "adapters" / "m@1").exists():
            break
        time.sleep(0.1)
    assert not (Path(lent.host_root) / "adapters" / "m@1").exists()
    assert (tmp / "adapters" / "m@1" / "adapter_model.safetensors").exists()
    assert sorted(engines[0].adapters) == ["m@2", "m@3"]


def test_deltas_go_through_the_agents_not_pull_weights(setup, monkeypatch):
    tmp, pool, workers, engines, lent = setup
    calls = []
    real = AC.WeightsWorker.process

    def fake_process(self, r):     # the delta apply itself is host_apply's (test_host_apply.py, numpy + zstandard)
        if r["kind"] == "delta":
            calls.append((self.node, r["target_version"], r["local_dir"], r["stream_id"]))
            return {"seeded": r["target_version"] == 0, "applied": [], "s": 0.0}
        return real(self, r)
    monkeypatch.setattr(AC.WeightsWorker, "process", fake_process)
    delta = tmp / "delta"
    (delta / "weight_v000001").mkdir(parents=True)
    (delta / "weight_v000001" / "model.safetensors.index.json").write_text("{}")
    p = WeightPusher(lent, tmp / "rec", log=lambda s: None)
    p.seed(delta)
    rec = p.push_delta(delta, 1)
    assert rec["label"] == 1 and set(rec["engines"].values()) == {"ok"} and rec["pull_via"] == "agents"
    assert sorted(c[:2] for c in calls) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert all(c[2] == f"{lent.engine_local_dir}/{c[3]}" for c in calls)
    for e in engines:
        paths = [h["path"] for h in e.hits]
        assert "/pull_weights" not in paths
        assert paths == ["/pause_generation", "/flush_cache", "/update_weights_from_disk", "/continue_generation"]


def test_agent_refuses_paths_that_are_not_host_local(setup):
    tmp, pool, workers, _e, _l = setup
    ch = AC.AgentChannel(pool, [0, 1])
    with pytest.raises(AC.ChannelError, match="not host-local"):
        ch.run("remove", paths=[str(tmp / "adapters")], timeout=10)
    with pytest.raises(AC.ChannelError, match="not host-local"):
        ch.run("adapter", src=str(tmp), dest="/groups/elsewhere", timeout=10)


def test_unlend_removes_the_host_local_dir(setup):
    tmp, pool, _w, _e, lent = setup
    import msl_lend
    root = Path(lent.host_root)
    (root / "engine-local" / "s1").mkdir(parents=True)
    (root / "engine-local" / "s1" / "x").write_text("x")
    rp = tmp / "rollout.json"
    rp.write_text(json.dumps({"engine_local_dir": lent.engine_local_dir}))
    cfg = {"state_root": str(tmp / "pools"), "pool_id": "msl-pool-x"}
    logs = []
    assert msl_lend._remove_host_local(cfg, [0, 1], rp, log=logs.append) == str(root)
    assert not root.exists(), logs
