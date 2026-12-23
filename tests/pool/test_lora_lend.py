"""Lending a LoRA pool to the miles-tinker LoRA backend (docs/port/lora-lending.md): lend checks, the run's adapter
record on the lent entries, unlend unloading every adapter and returning the engines on the untouched base, and the
forwarder naming the run's adapter per call with its version. Fake keyed engines with SGLang's LoRA API
(tests/pool/fake_engines.py)."""
import json
import time

import pytest

import msl_lend
import msl_pool as mp
from fake_engines import make_pool
from harnessforge.pool.sglang import PoolError

LORA = {"max_lora_rank": 16, "max_loaded_loras": 5, "max_loras_per_batch": 4, "experts_shared_outer_loras": False}
RUN = "msl-backend-l"


@pytest.fixture
def pool(tmp_path):
    cfg, spec, engines = make_pool(tmp_path, nodes=2, lora=dict(LORA))
    yield cfg, spec, engines
    for e in engines:
        e.close()


def push(engines, run_dir, name, version):
    """What the disk-lora backend does for one version: every engine loads it, then current.json names it."""
    d = run_dir / "adapters" / name
    d.mkdir(parents=True, exist_ok=True)
    for e in engines:
        e.adapters[name] = str(d)
    (run_dir / "adapters" / "current.json").write_text(json.dumps(
        {"name": name, "version": version, "stream_version": version, "path": str(d), "time": time.time()}))


def test_lend_lora_pool_records_the_adapter_record(pool, tmp_path):
    cfg, spec, engines = pool
    run_dir = tmp_path / "trainer-l"
    rec = msl_lend.lend(cfg, [0, 1], to=RUN, run_dir=run_dir, spec_path=str(spec), drain_timeout=5)
    assert rec["status"] == "lent" and rec["lora"] is True
    assert rec["adapter_dir"] == str(run_dir / "adapters")
    assert rec["adapter_record"] == str(run_dir / "adapters" / "current.json")
    assert (rec["lora_rank"], rec["lora_keep"]) == (16, 3)
    lent = mp.pool_dir(cfg).pool()["lent"]
    assert all(v["forward"] is True and v["adapter_record"] == rec["adapter_record"] for v in lent.values())
    assert all(e.denied == [] for e in engines)


@pytest.mark.parametrize("flags, match", [
    (None, "without --enable-lora"),
    (dict(LORA, max_lora_rank=8), "max_lora_rank 8"),
    (dict(LORA, experts_shared_outer_loras=True), "shared-outer"),
    (dict(LORA, max_loaded_loras=2), "max_loaded_loras 2"),
])
def test_lend_refuses_engines_the_backend_cannot_load_into(pool, tmp_path, flags, match):
    cfg, _, engines = pool
    engines[1].lora = flags
    with pytest.raises(PoolError, match=match):
        msl_lend.lend(cfg, [0, 1], to=RUN, run_dir=tmp_path / "t", drain_timeout=5)
    assert not mp.pool_dir(cfg).pool().get("lent")       # both returned
    assert json.loads((tmp_path / "t" / "rollout.json").read_text())["status"] == "refused"


def test_lend_refuses_leftover_adapters(pool, tmp_path):
    cfg, _, engines = pool
    engines[0].adapters["model-old@7"] = "/old"
    with pytest.raises(PoolError, match="adapters already loaded"):
        msl_lend.lend(cfg, [0], to=RUN, run_dir=tmp_path / "t", drain_timeout=5)


def test_unlend_unloads_every_adapter_and_keeps_the_base(pool, tmp_path):
    cfg, _, engines = pool
    run_dir = tmp_path / "t"
    msl_lend.lend(cfg, [0, 1], to=RUN, run_dir=run_dir, drain_timeout=5)
    push(engines, run_dir, "model-a@1", 1)
    push(engines, run_dir, "model-a@2", 2)
    out = msl_lend.unlend(cfg, to=RUN, run_dir=run_dir)
    assert out["returned"] == [0, 1] and out["base_reloaded"] is False
    assert all(sorted(v) == ["model-a@1", "model-a@2"] for v in out["unloaded"].values())
    assert all(e.adapters == {} for e in engines)
    # the base was never touched: no weight reload, every engine still reports the pool policy
    assert not [h for e in engines for h in e.hits if h["path"] == "/update_weights_from_disk"]
    assert out["versions"] == {e.url: 0 for e in engines}
    assert not mp.pool_dir(cfg).pool().get("lent")
    rec = json.loads((run_dir / "rollout.json").read_text())
    assert rec["status"] == "returned" and rec["base_reloaded"] is False
    assert all(e.denied == [] for e in engines)


def test_unlend_reloads_the_base_when_an_engine_reports_another_version(pool, tmp_path):
    cfg, _, engines = pool
    msl_lend.lend(cfg, [0, 1], to=RUN, run_dir=tmp_path / "t", drain_timeout=5)
    engines[1].weight_version = "5"
    out = msl_lend.unlend(cfg, to=RUN, run_dir=tmp_path / "t")
    assert out["base_reloaded"] is True
    assert [h for h in engines[1].hits if h["path"] == "/update_weights_from_disk"]
    assert all(e.weight_version == "0" for e in engines)


def test_unlend_keeps_nodes_lent_when_an_adapter_will_not_unload(pool, tmp_path, monkeypatch):
    cfg, _, engines = pool
    msl_lend.lend(cfg, [0, 1], to=RUN, run_dir=tmp_path / "t", drain_timeout=5)
    push(engines, tmp_path / "t", "model-a@1", 1)
    engines[0].admin_key = "rotated"          # unload refused (401)
    monkeypatch.setattr(msl_lend, "UNLOAD_SETTLE", 3.0)
    with pytest.raises(PoolError, match="adapters still loaded"):
        msl_lend._unload_run_adapters(cfg, mp.get_pool(cfg), [0, 1], settle=0)
    with pytest.raises(PoolError):
        msl_lend.unlend(cfg, to=RUN, run_dir=tmp_path / "t")
    lent = mp.pool_dir(cfg).pool()["lent"]
    assert set(lent) == {"0", "1"} and all(v["forward"] is False for v in lent.values())


def test_backend_config_for_a_lent_lora_pool(pool, tmp_path, monkeypatch):
    """src/platoon_spool/backend.py on a LoRA rollout.json: miles-tinker LoRA mode with the disk-lora sync into the
    run's adapter dir, TP2 x EP8, rank 16 / alpha 32, KL refused."""
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    from src.platoon_spool import backend

    cfg, _, _ = pool
    run_dir = tmp_path / "t"
    rec = msl_lend.lend(cfg, [0, 1], to=RUN, run_dir=run_dir, drain_timeout=5)
    abci = tmp_path / "abci-base.json"
    abci.write_text(json.dumps({"launcher": {}, "gateway": {"extra_site": "/x"}}))
    monkeypatch.setenv("BACKEND_ABCI_BASE", str(abci))
    for k in ("KL_COEF", "LR", "LORA_RANK", "BACKEND_TP", "MEGATRON_MODEL_TYPE", "BACKEND_MODEL_NAME", "MILES_TINKER_SRC"):
        monkeypatch.delenv(k, raising=False)
    run = backend.backend_run(rec, run_dir, "backend")
    g = run["gateway"]
    assert g["train_mode"] == "lora" and g["tp"] == 2 and g["lora"]["rank"] == 16 and g["lora"]["alpha"] == 32
    a = g["extra_args"]
    i = a.index("--update-weight-transfer-mode")
    assert a[i + 1] == "disk-lora" and a[a.index("--update-weight-disk-dir") + 1] == str(run_dir / "adapters")
    assert a[a.index("--expert-model-parallel-size") + 1] == "8" and "--tinker-kl-coef" not in a
    assert run["model"]["megatron_model_type"] == "qwen3.6-35B-A3B_multilora"
    assert g["miles_src"].endswith("miles-tinker-msl-lora")
    assert run["train"]["optimizer"]["learning_rate"] == 1e-5
    monkeypatch.setenv("KL_COEF", "0.01")
    with pytest.raises(SystemExit, match="KL_COEF"):
        backend.backend_run(rec, run_dir, "backend")
    monkeypatch.setenv("KL_COEF", "0")
    monkeypatch.setenv("LORA_RANK", "32")
    with pytest.raises(SystemExit, match="LORA_RANK 32"):
        backend.backend_run(rec, run_dir, "backend")


def test_lora_exporter_links_versions_into_steps(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.platoon_spool.export import LoraExporter

    ad = tmp_path / "adapters"
    for v in (1, 2, 3):
        d = ad / f"model-a@{v}"
        d.mkdir(parents=True)
        (d / "adapter_model.safetensors").write_bytes(b"w%d" % v)
        (d / "adapter_config.json").write_text("{}")
        (d / "version.json").write_text(json.dumps({"name": f"model-a@{v}", "version": v}))
    (ad / ".model-a@4.partial").mkdir()
    out = tmp_path / "hf"
    ex = LoraExporter(ad, out, every=1, run_id="r", base="/base", base_model="Qwen/Qwen3.6-35B-A3B", log=lambda s: None)
    assert ex.poll() == [1, 2, 3]
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == ["step_0", "step_1"]   # v2 = step 0, v3 = step 1
    assert (out / "step_1" / "adapter_model.safetensors").read_bytes() == b"w3"
    assert (out / "step_1" / "adapter_model.safetensors").stat().st_ino == (ad / "model-a@3" / "adapter_model.safetensors").stat().st_ino
    meta = json.loads((out / "step_0" / "HF_EXPORT.json").read_text())
    assert meta["adapter"] is True and meta["version"] == 2 and meta["base"] == "/base"
    assert json.loads((out / "latest.json").read_text())["step"] == 1
    import shutil
    shutil.rmtree(ad / "model-a@3")          # retired by the backend: the export survives
    assert (out / "step_1" / "adapter_model.safetensors").read_bytes() == b"w3"
    # platoon's final save re-publishes the last step's adapter: not a new step
    d = ad / "model-a@4"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"w3")
    (d / "adapter_config.json").write_text("{}")
    (d / "version.json").write_text(json.dumps({"name": "model-a@4", "version": 4}))
    assert ex.poll(final=True) == [4]
    assert not (out / "step_2").exists() and json.loads((out / "latest.json").read_text())["step"] == 1
