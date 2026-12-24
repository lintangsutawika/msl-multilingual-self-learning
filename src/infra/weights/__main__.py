"""python -m src.infra.weights serve --rollout-json R --record-dir D [--label-shift N] [--tinker-root T]
                                      [--port P] [--addr-file F]

Runs on the trainer node next to the trainer engine (scripts/port/backend.pbs): the sink miles-tinker attaches to
(full weights: disk-delta through the sink) and, with --tinker-root (mainline LoRA: miles pushes nothing), a loop that
pushes every committed sampler adapter. Writes {"addr": "host:port", "url"} to --addr-file once listening.
"""
from __future__ import annotations

import argparse
import json
import signal
import socket
import sys
import threading
import time
from pathlib import Path

from .pusher import LentEngines, PushError, WeightPusher
from .records import write_json
from .sink import SinkState, make_server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.infra.weights")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--rollout-json", required=True)
    s.add_argument("--record-dir", required=True)
    s.add_argument("--label-shift", type=int, default=0)
    s.add_argument("--model-id", default="msl")
    s.add_argument("--tinker-root")
    s.add_argument("--poll", type=float, default=2.0)
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--advertise", default="")
    s.add_argument("--addr-file", required=True)
    a = ap.parse_args(argv)
    lent = LentEngines.from_rollout_json(a.rollout_json)
    pusher = WeightPusher(lent, a.record_dir, label_shift=a.label_shift, model_id=a.model_id)
    lora = {"max_lora_rank": int(lent.raw.get("lora_rank") or 16), "max_loaded_loras": lent.lora_keep + 2} \
        if lent.lora else None
    state = SinkState(pusher, model_path=lent.hf_checkpoint, lora=lora)
    srv = make_server(state, a.host, a.port)
    host = a.advertise or socket.gethostbyname(socket.gethostname())
    addr = f"{host}:{srv.server_address[1]}"
    write_json(Path(a.addr_file), {"addr": addr, "url": f"http://{addr}", "t": time.time()})
    print(f"[sink] listening on {addr}; {len(lent.urls)} lent engines; records {a.record_dir}", flush=True)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    while not stop.is_set():
        if a.tinker_root:
            try:
                with state.lock:
                    pusher.follow_samplers(a.tinker_root)
            except PushError as e:
                print(f"[sink] adapter push failed (retrying): {e}", flush=True)
        stop.wait(a.poll)
    srv.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
