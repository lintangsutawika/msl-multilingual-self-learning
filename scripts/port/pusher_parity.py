"""Parity replays of the WeightPusher on the two staged smokes' real data (docs/port/infra-ownership.md S4/S5 gate).
CPU only: fake keyed engines (tests/pool/fake_engines.py) stand in for the lent SGLang engines; the trainer side is
replayed from what the smokes left on disk (read only).

  9B full FT (trainer-defaults-smoke1): miles' disk-delta call sequence (warmup pull(0), then per version pull(v),
     pause, flush, update_weights_from_disk(weight_version=v), continue) through the sink, against the real delta
     stream. Today's run ended with every engine at 5 (delta.version.json engine_version 5) after labels 1..5.
  35B LoRA (trainer-lora35-smoke2): the sampler adapters still on disk (hf/step_0..3 = versions 2..5) through
     push_adapter. Today: current.json model-cc1e0b337006@5 (version 5); keep 3, so unlend unloaded 3 per engine.

    python scripts/port/pusher_parity.py --out <dir>        (prints and writes <dir>/pusher_parity.json)
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "tests" / "pool")]

from fake_engines import Engine  # noqa: E402
from src.infra.weights.pusher import LentEngines, WeightPusher  # noqa: E402
from src.infra.weights.sink import SinkState, make_server  # noqa: E402

RUNS = Path("/groups/gai51740/aci18914wh/msl/runs")
KEY = "p" * 64


def post(url: str, body: dict) -> int:
    r = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                               headers={"content-type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as resp:
        return resp.status


def full9b(out: Path) -> dict:
    run = RUNS / "trainer-defaults-smoke1"
    delta = run / "backend" / "weights" / "delta"
    today = json.loads((run / "backend" / "weights" / "delta.version.json").read_text())
    versions = sorted(int(p.name[len("weight_v"):]) for p in delta.glob("weight_v*"))
    engines = [Engine(api_key=KEY, admin_key=KEY, model_path="/base", name=f"e{i}") for i in range(8)]
    kf = out / "key"
    kf.write_text(KEY)
    lent = LentEngines(urls=[e.url for e in engines], engine_local_dir="/dev/shm/parity/engine-local",
                       hf_checkpoint="/base", admin_key_file=str(kf))
    pusher = WeightPusher(lent, out / "full9b-records", log=lambda s: None)
    st = SinkState(pusher, model_path="/base", log=lambda s: None)
    srv = make_server(st, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    sink = f"http://127.0.0.1:{srv.server_address[1]}"
    local = "/trainer/hf-local"          # miles' own --update-weight-local-checkpoint-dir: ignored by the sink
    post(sink + "/pull_weights", {"target_version": 0, "local_checkpoint_dir": local, "source_dir": str(delta)})
    for v in versions:
        for path, body in (("/pull_weights", {"target_version": v, "local_checkpoint_dir": local,
                                              "source_dir": str(delta)}),
                           ("/pause_generation", {"mode": "retract"}), ("/flush_cache", {}),
                           ("/update_weights_from_disk", {"model_path": local, "weight_version": str(v)}),
                           ("/continue_generation", {})):
            assert post(sink + path, body) == 200, path
    srv.shutdown()
    recs = pusher.rec.versions()
    frames = {e.url: [h["path"] for h in e.hits if h["path"] != "/pull_weights"] for e in engines}
    want_frame = ["/pause_generation", "/flush_cache", "/update_weights_from_disk", "/continue_generation"] * len(versions)
    res = {
        "versions": versions, "labels": [r["label"] for r in recs],
        "engines_final": sorted({e.weight_version for e in engines}),
        "today_engine_version": today["engine_version"], "today_stream_version": today["stream_version"],
        "pulls": sum(1 for e in engines for h in e.hits if h["path"] == "/pull_weights"),
        "frame_per_engine_ok": all(f == want_frame for f in frames.values()),
        "push_s": [r["push_s"] for r in recs],
    }
    res["parity"] = (res["labels"] == versions and res["engines_final"] == [str(today["engine_version"])]
                     and res["frame_per_engine_ok"])
    for e in engines:
        e.close()
    return res


def lora35b(out: Path) -> dict:
    run = RUNS / "trainer-lora35-smoke2"
    today = json.loads((run / "adapters" / "current.json").read_text())
    steps = {}
    for d in sorted((run / "hf").glob("step_*")):
        meta = json.loads((d / "HF_EXPORT.json").read_text())
        steps[int(meta["version"])] = d
    model_id = today["name"].split("@")[0]
    lora = {"enable_lora": True, "max_lora_rank": 16, "max_loaded_loras": 5}
    engines = [Engine(api_key=KEY, admin_key=KEY, model_path="/base", name=f"e{i}", lora=lora) for i in range(8)]
    kf = out / "key"
    kf.write_text(KEY)
    lent = LentEngines(urls=[e.url for e in engines], engine_local_dir="/unused", hf_checkpoint="/base",
                       admin_key_file=str(kf), lora=True, adapter_dir=str(out / "adapters"), lora_keep=3)
    pusher = WeightPusher(lent, out / "lora35b-records", model_id=model_id, log=lambda s: None)
    currents = []
    for v, d in sorted(steps.items()):
        pusher.push_adapter(d, v)
        currents.append(json.loads((out / "adapters" / "current.json").read_text())["name"])
    loaded = sorted({tuple(sorted(e.adapters)) for e in engines})
    ok_recs = [r for r in pusher.rec.versions() if r["kind"] == "adapter"]
    res = {"versions": sorted(steps), "current_sequence": currents, "today_current": today["name"],
           "loaded_per_engine": [list(x) for x in loaded], "push_s": [r["push_s"] for r in ok_recs],
           "hard_linked": all((out / "adapters" / f"{model_id}@{v}" / "adapter_model.safetensors").stat().st_ino ==
                              (steps[v] / "adapter_model.safetensors").stat().st_ino for v in steps)}
    res["parity"] = (currents[-1] == today["name"] and loaded == [tuple(f"{model_id}@{v}" for v in (3, 4, 5))])
    for e in engines:
        e.close()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"full9b": full9b(out), "lora35b": lora35b(out)}
    (out / "pusher_parity.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0 if all(r["parity"] for r in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
