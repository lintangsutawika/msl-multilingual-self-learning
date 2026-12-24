"""src/infra/weights: the sink miles-tinker attaches to and the WeightPusher (docs/port/infra-ownership.md S4/S5),
against fake keyed engines (tests/pool/fake_engines.py)."""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "src" / "pool"), str(REPO / "tests" / "pool")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fake_engines import Engine  # noqa: E402
from src.infra.weights.pusher import LentEngines, PushError, WeightPusher, stream_id  # noqa: E402
from src.infra.weights.sink import SinkState, make_server  # noqa: E402

KEY = "k" * 64


def _publish(delta: Path, v: int) -> None:
    d = delta / f"weight_v{v:06d}"
    d.mkdir(parents=True)
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"version": f"{v:06d}"}, "weight_map": {}}))


def _lent(tmp: Path, engines: list[Engine], *, lora: bool = False) -> LentEngines:
    kf = tmp / "admin_api_key"
    kf.write_text(KEY)
    os.chmod(kf, 0o600)
    return LentEngines(urls=[e.url for e in engines], engine_local_dir=str(tmp / "shm" / "engine-local"),
                       hf_checkpoint=str(tmp / "base"), admin_key_file=str(kf), lora=lora,
                       adapter_dir=str(tmp / "adapters") if lora else None, lora_keep=3)


@pytest.fixture
def engines():
    es = [Engine(api_key=KEY, admin_key=KEY, model_path="/base", name=f"e{i}") for i in range(4)]
    yield es
    for e in es:
        e.close()


@pytest.fixture
def lora_engines():
    es = [Engine(api_key=KEY, admin_key=KEY, model_path="/base", name=f"e{i}",
                 lora={"enable_lora": True, "max_lora_rank": 16, "max_loaded_loras": 5}) for i in range(3)]
    yield es
    for e in es:
        e.close()


def _kill(e: Engine) -> None:
    """A dead engine: stop serving AND close the socket (a listening socket nobody accepts on hangs clients)."""
    e.server.shutdown()
    e.server.server_close()


def _paths(e: Engine) -> list[str]:
    return [h["path"] for h in e.hits]


def test_push_delta_frame_labels_and_records(tmp_path, engines):
    delta = tmp_path / "delta"
    delta.mkdir()
    p = WeightPusher(_lent(tmp_path, engines), tmp_path / "rec", log=lambda s: None)
    p.seed(delta)
    for v in (1, 2, 3):
        _publish(delta, v)
        rec = p.push_delta(delta, v)
        assert rec["label"] == v and set(rec["engines"].values()) == {"ok"}
    sid = stream_id(delta)
    local = f"{tmp_path}/shm/engine-local/{sid}"
    # all fake engines share host 127.0.0.1: one pull per host per version (SGLang's per-host flock dedups the rest)
    pulls = [h for e in engines for h in e.hits if h["path"] == "/pull_weights"]
    assert [h["body"]["target_version"] for h in pulls] == [0, 1, 2, 3]
    assert all(h["body"]["local_checkpoint_dir"] == local and h["body"]["source_dir"] == str(delta) for h in pulls)
    for e in engines:
        frame = [x for x in _paths(e) if x != "/pull_weights"]
        assert frame == ["/pause_generation", "/flush_cache", "/update_weights_from_disk", "/continue_generation"] * 3
        assert e.weight_version == "3" and e.model_path == local
        assert [h["body"]["mode"] for h in e.hits if h["path"] == "/pause_generation"] == ["retract"] * 3
        assert not e.denied
    assert [r["label"] for r in p.rec.versions()] == [1, 2, 3]
    assert p.rec.state()["last_label"] == 3 and p.current()["label"] == 3


def test_label_shift_mainline_and_new_stream_continues(tmp_path, engines):
    """mainline's warmup publishes v1 (the loaded weights): label_shift 1 -> launch save v2 = label 1. A restarted
    trainer recreates the delta dir (new stream, versions from 1 again): fresh host dir, labels keep rising."""
    rec = tmp_path / "rec"
    d1 = tmp_path / "d1"
    d1.mkdir()
    p = WeightPusher(_lent(tmp_path, engines), rec, label_shift=1, log=lambda s: None)
    p.seed(d1)
    labels = []
    for v in (1, 2, 3):
        _publish(d1, v)
        labels.append(p.push_delta(d1, v)["label"])
    assert labels == [0, 1, 2]
    d2 = tmp_path / "d2"
    d2.mkdir()
    p2 = WeightPusher(_lent(tmp_path, engines), rec, label_shift=1, log=lambda s: None)
    p2.seed(d2)
    for v in (1, 2):
        _publish(d2, v)
        labels.append(p2.push_delta(d2, v)["label"])
    assert labels == [0, 1, 2, 3, 4]
    dirs = {h["body"]["local_checkpoint_dir"] for e in engines for h in e.hits if h["path"] == "/pull_weights"}
    base = f"{tmp_path}/shm/engine-local"
    assert dirs == {f"{base}/{stream_id(d1)}", f"{base}/{stream_id(d2)}"}


def test_unpublished_version_and_failing_engine(tmp_path, engines):
    delta = tmp_path / "delta"
    delta.mkdir()
    p = WeightPusher(_lent(tmp_path, engines), tmp_path / "rec", log=lambda s: None)
    with pytest.raises(PushError, match="not published"):
        p.push_delta(delta, 1)
    _publish(delta, 1)
    _kill(engines[2])
    with pytest.raises(PushError, match="reload of label 1 failed"):
        p.push_delta(delta, 1)
    last = p.rec.versions()[-1]
    assert last["engines"][engines[2].url] != "ok" and last["engines"][engines[0].url] == "ok"
    assert p.rec.state().get("last_label") is None and p.current() is None


def _adapter(d: Path, tag: str) -> Path:
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32, "target_modules": ["x"]}))
    (d / "adapter_model.safetensors").write_bytes(tag.encode() * 10)
    return d


def test_push_adapter_current_json_and_keep(tmp_path, lora_engines):
    p = WeightPusher(_lent(tmp_path, lora_engines, lora=True), tmp_path / "rec", model_id="model-x",
                     log=lambda s: None)
    for v in range(1, 6):
        p.push_adapter(_adapter(tmp_path / "src" / str(v), f"v{v}"), v)
        cur = json.loads((tmp_path / "adapters" / "current.json").read_text())
        assert cur["name"] == f"model-x@{v}" and cur["version"] == v
        assert cur["engines"] == [e.url for e in lora_engines]
    for e in lora_engines:
        assert sorted(e.adapters) == ["model-x@3", "model-x@4", "model-x@5"]       # keep 3
        assert e.adapters["model-x@5"] == str(tmp_path / "adapters" / "model-x@5")
    staged = tmp_path / "adapters" / "model-x@2"
    assert json.loads((staged / "version.json").read_text())["version"] == 2       # LoraExporter's format
    assert (staged / "adapter_model.safetensors").read_bytes() == b"v2" * 10      # kept after retirement (exports)
    assert (staged / "adapter_model.safetensors").stat().st_ino == \
        (tmp_path / "src" / "2" / "adapter_model.safetensors").stat().st_ino    # hard link, no copy


def test_adapter_load_failure_keeps_previous_current(tmp_path, lora_engines):
    p = WeightPusher(_lent(tmp_path, lora_engines, lora=True), tmp_path / "rec", model_id="m", log=lambda s: None)
    p.push_adapter(_adapter(tmp_path / "s1", "a"), 1)
    lora_engines[1].lora = None                      # this engine now refuses LoRA loads
    with pytest.raises(PushError):
        p.push_adapter(_adapter(tmp_path / "s2", "b"), 2)
    assert json.loads((tmp_path / "adapters" / "current.json").read_text())["version"] == 1
    with pytest.raises(PushError, match="not a PEFT adapter"):
        p.push_adapter(tmp_path / "s1" / "..", 3)


def test_follow_mainline_sampler_commits(tmp_path, lora_engines):
    """mainline: <tinker root>/<model>/sampler_weights/<n> -> .<n>.<commit>/ (only committed links count); labels in
    commit order whatever the names (a named checkpoint save is that step's version)."""
    import time
    root = tmp_path / "tinker"
    sw = root / "model-a" / "sampler_weights"
    sw.mkdir(parents=True)

    def commit(name, cid, tag):
        _adapter(sw / f".{name}.{cid * 8}", tag)
        os.symlink(f".{name}.{cid * 8}", sw / name)
        time.sleep(0.01)
    commit("1", "ab", "m1")
    commit("2", "ac", "m2")
    _adapter(sw / f".3.{'cd' * 8}", "uncommitted")         # written, link not swapped in yet
    p = WeightPusher(_lent(tmp_path, lora_engines, lora=True), tmp_path / "rec", model_id="model-a",
                     log=lambda s: None)
    assert [r["label"] for r in p.follow_samplers(root)] == [1, 2]
    assert p.follow_samplers(root) == []
    os.symlink(f".3.{'cd' * 8}", sw / "3")
    time.sleep(0.01)
    commit("checkpoint-000003", "ef", "named")              # platoon's checkpoint save of the next step
    assert [r["label"] for r in p.follow_samplers(root)] == [3, 4]
    assert sorted(lora_engines[0].adapters) == ["model-a@2", "model-a@3", "model-a@4"]
    p2 = WeightPusher(_lent(tmp_path, lora_engines, lora=True), tmp_path / "rec", model_id="model-a",
                      log=lambda s: None)
    assert p2.follow_samplers(root) == []                   # a restarted pusher does not re-push


def _req(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    r = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                               headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


@pytest.fixture
def sink(tmp_path, engines):
    import threading
    p = WeightPusher(_lent(tmp_path, engines), tmp_path / "rec", log=lambda s: None)
    st = SinkState(p, model_path=str(tmp_path / "base"), log=lambda s: None)
    srv = make_server(st, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", st, p
    srv.shutdown()


def test_sink_discovery_answers_like_an_engine(sink):
    url, st, _ = sink
    code, info = _req(url + "/server_info")
    assert code == 200 and info["tp_size"] == 1 and info["pp_size"] == 1 and info["dp_size"] == 1
    assert info["internal_states"][0]["world_size"] == 1 and info["model_path"] == st.model_path
    assert _req(url + "/health")[0] == 200
    assert _req(url + "/model_info")[1]["weight_version"] == "default"
    assert _req(url + "/get_weight_version")[1] == {"weight_version": "default"}


def test_sink_drives_the_pusher_with_miles_disk_delta_frame(tmp_path, sink, engines):
    """The call sequence miles' disk-delta protocol makes per version (msl-kl _reload_engines)."""
    url, st, p = sink
    delta = tmp_path / "delta"
    delta.mkdir()
    local = "/trainer-side/unused"
    assert _req(url + "/pull_weights", "POST", {"target_version": 0, "local_checkpoint_dir": local,
                                                "source_dir": str(delta)})[0] == 200
    for v in (1, 2):
        _publish(delta, v)
        for path, body in (("/pull_weights", {"target_version": v, "local_checkpoint_dir": local,
                                              "source_dir": str(delta)}),
                           ("/pause_generation", {"mode": "retract"}), ("/flush_cache", {}),
                           ("/update_weights_from_disk", {"model_path": local, "weight_version": str(v)}),
                           ("/continue_generation", {})):
            code, out = _req(url + path, "POST", body)
            assert code == 200, (path, out)
    assert [e.weight_version for e in engines] == ["2"] * 4
    assert _req(url + "/get_weight_version")[1]["weight_version"] == "2"
    assert [r["label"] for r in p.rec.versions()] == [1, 2]


def test_sink_refuses_sampling_and_unknown_weight_paths(sink):
    url, _, _ = sink
    assert _req(url + "/generate", "POST", {"text": "hi"})[0] == 503
    assert _req(url + "/v1/chat/completions", "POST", {})[0] == 503
    assert _req(url + "/update_weights_from_tensor", "POST", {})[0] == 501
    assert _req(url + "/init_weights_update_group", "POST", {})[0] == 501
    code, out = _req(url + "/update_weights_from_disk", "POST", {"model_path": "x"})
    assert code == 400 and "without a pull" in out["message"]


def test_sink_push_failure_is_an_error_for_miles(tmp_path, sink, engines):
    url, _, _ = sink
    delta = tmp_path / "delta"
    delta.mkdir()
    _publish(delta, 1)
    _req(url + "/pull_weights", "POST", {"target_version": 1, "local_checkpoint_dir": "x", "source_dir": str(delta)})
    _kill(engines[0])
    code, out = _req(url + "/update_weights_from_disk", "POST", {"model_path": "x", "weight_version": "1"})
    assert code == 500 and "msl push failed" in out["message"]


def test_state_survives_repeated_seed_and_reload(tmp_path, engines):
    """Regression: the saved state already holds "mode"; a second seed / a new pusher on the same records works."""
    delta = tmp_path / "delta"
    delta.mkdir()
    lent = _lent(tmp_path, engines)
    p = WeightPusher(lent, tmp_path / "rec", log=lambda s: None)
    p.seed(delta)
    p.seed(delta)
    _publish(delta, 1)
    p.push_delta(delta, 1)
    p2 = WeightPusher(lent, tmp_path / "rec", log=lambda s: None)
    p2.seed(delta)
    _publish(delta, 2)
    assert p2.push_delta(delta, 2)["label"] == 2 and p2.rec.state()["mode"] == "full"
