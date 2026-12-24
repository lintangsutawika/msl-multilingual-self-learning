"""The forwarder on engines of a LoRA pool lent to its run (docs/port/lora-lending.md): before the backend's first
push calls run on the base (version 0 from the engine); afterwards each call names the run's current adapter
(<trainer run>/adapters/current.json, via the lent entries' "adapter_record") and records its version; a new version is
picked up within the record cache (3 s); an engine that lacks the adapter (restarted) is skipped and the call retried."""
import json
import time

import pytest

pytest.importorskip("httpx")
pytest.importorskip("aiohttp")
pytest.importorskip("websockets")

import msl_lend  # noqa: E402
from fake_engines import make_pool  # noqa: E402
from test_forwarder_lent import CHAT, call, start_forwarder  # noqa: E402

RUN = "msl-backend-l"
LORA = {"max_lora_rank": 16, "max_loaded_loras": 5, "max_loras_per_batch": 4}


@pytest.fixture
def pool(tmp_path):
    cfg, spec, engines = make_pool(tmp_path, nodes=2, lora=dict(LORA))
    procs = []
    yield cfg, spec, engines, procs
    for p in procs:
        p.terminate()
        p.wait(10)
    for e in engines:
        e.close()


def push(engines, run_dir, name, version):
    d = run_dir / "adapters" / name
    d.mkdir(parents=True, exist_ok=True)
    for e in engines:
        e.adapters[name] = str(d)
    rec = run_dir / "adapters" / "current.json"
    tmp = rec.with_suffix(".tmp")
    tmp.write_text(json.dumps({"name": name, "version": version, "path": str(d)}))
    tmp.replace(rec)


def records(spool):
    return [json.loads(line) for f in sorted(spool.glob("*.jsonl")) for line in f.read_text().splitlines()]


def test_calls_name_the_runs_adapter_and_record_its_version(pool, tmp_path):
    cfg, spec, engines, procs = pool
    run_dir = tmp_path / "trainer-l"
    msl_lend.lend(cfg, [0, 1], to=RUN, run_dir=run_dir, drain_timeout=5)
    spool = tmp_path / "spool"
    p, url = start_forwarder(spec, spool, FWD_INCLUDE_LENT_TO=RUN)
    procs.append(p)

    st, resp = call(url, "/sessions/t0/v1/chat/completions", CHAT)   # before the first push: the base
    assert st == 200 and "+" not in resp["choices"][0]["message"]["content"]
    push(engines, run_dir, "model-a@1", 1)
    time.sleep(3.5)
    for i in range(4):
        st, resp = call(url, f"/sessions/t{i}/v1/chat/completions", CHAT)
        assert st == 200 and resp["choices"][0]["message"]["content"].endswith("+model-a@1")
    push(engines, run_dir, "model-a@2", 2)
    time.sleep(3.5)
    for i in range(4):
        st, resp = call(url, f"/sessions/t{i}/v1/chat/completions", CHAT)
        assert st == 200 and resp["choices"][0]["message"]["content"].endswith("+model-a@2")

    recs = records(spool)
    assert len(recs) == 9
    base = [r for r in recs if r.get("weight_version_source") == "engine"]
    assert len(base) == 1 and base[0]["weight_version"] == 0
    lora = [r for r in recs if r.get("weight_version_source") == "adapter"]
    assert sorted((r["lora_path"], r["weight_version"]) for r in lora) == \
        [("model-a@1", 1)] * 4 + [("model-a@2", 2)] * 4
    # the agents' requests never named an adapter themselves, and no admin call went through
    assert not [h for e in engines for h in e.hits if h["path"] in ("/load_lora_adapter", "/unload_lora_adapter")
                and h["body"].get("lora_name", "").startswith("x")]


def test_an_engine_without_the_adapter_is_skipped(pool, tmp_path):
    cfg, spec, engines, procs = pool
    run_dir = tmp_path / "trainer-l"
    msl_lend.lend(cfg, [0, 1], to=RUN, run_dir=run_dir, drain_timeout=5)
    push(engines, run_dir, "model-a@3", 3)
    engines[0].adapters.clear()               # node 0's engine restarted on the base after the push
    spool = tmp_path / "spool"
    p, url = start_forwarder(spec, spool, FWD_INCLUDE_LENT_TO=RUN)
    procs.append(p)
    for i in range(6):
        st, resp = call(url, f"/sessions/s{i}/v1/chat/completions", CHAT)
        assert st == 200 and resp["choices"][0]["message"]["content"] == "node1+model-a@3"
    recs = records(spool)
    assert len(recs) == 6 and all(r["weight_version"] == 3 and r["upstream"] == engines[1].url for r in recs)
