"""The sink: the one "engine" miles-tinker attaches to (--rollout-external-engine-addrs <sink>). miles writes each
weight version to disk and calls the sink; the sink hands the version to the WeightPusher, which puts it into the
engines MSL lent (docs/port/infra-ownership.md C2, 3.3). miles never reaches a lent engine.

Answers what miles calls on an external engine (msl-kl and mainline): discovery (/server_info, /model_info,
/get_weight_version, /health, /v1/models), the disk-delta frame (/pull_weights, /pause_generation, /flush_cache,
/update_weights_from_disk, /continue_generation, /update_weight_version) and LoRA (/load_lora_adapter,
/unload_lora_adapter). Sampling (/generate, /v1/*) is refused loudly (503): MSL samples through its forwarder, never
through the trainer engine. Any other POST is refused (501), so a weight path the sink does not know fails instead of
being dropped silently.

    /pull_weights(target_version=0)        -> pusher.seed(source_dir)        (miles' warmup: host-local base)
    /pull_weights(target_version=N)        -> remembered (N, source_dir)
    /update_weights_from_disk(version=..)  -> pusher.push_delta(source_dir, N)   synchronously (D4)
    /load_lora_adapter(name, path)         -> pusher.push_adapter(path, label from name "<model>@<label>[@commit]")
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .pusher import PushError, WeightPusher

OK = {"success": True, "message": "msl sink"}


class SinkState:
    def __init__(self, pusher: WeightPusher | None, *, model_path: str, lora: dict | None = None,
                 log=lambda s: print(s, flush=True)):
        self.pusher, self.model_path, self.lora, self.log = pusher, model_path, lora, log
        self.weight_version: str = "default"
        self.pending: dict[str, Any] = {}        # the last pull: {"target_version", "source_dir"}
        self.calls: list[dict] = []
        self.lock = threading.Lock()            # one weight operation at a time (miles serializes them anyway)

    def server_info(self) -> dict:
        info = {"model_path": self.model_path, "tp_size": 1, "pp_size": 1, "dp_size": 1,
                "internal_states": [{"world_size": 1}], "disaggregation_mode": "null",
                "weight_version": self.weight_version, "enable_lora": bool(self.lora), "msl_sink": True}
        if self.lora:
            info.update(self.lora)
        return info

    def post(self, path: str, body: dict) -> tuple[int, dict]:
        with self.lock:
            if path == "/pull_weights":
                tv, src = int(body["target_version"]), body["source_dir"]
                if tv == 0 and self.pusher is not None:
                    self.pusher.seed(src)
                self.pending = {"target_version": tv, "source_dir": src}
                return 200, OK
            if path == "/update_weights_from_disk":
                if not self.pending or self.pusher is None:
                    return 400, {"success": False, "message": "msl sink: update_weights_from_disk without a pull"}
                rec = self.pusher.push_delta(self.pending["source_dir"], self.pending["target_version"])
                self.weight_version = str(body.get("weight_version") or self.weight_version)
                return 200, {**OK, "msl_label": rec["label"]}
            if path == "/load_lora_adapter":
                name, lora_path = body["lora_name"], body["lora_path"]
                label = int(name.split("@")[1]) if name.count("@") >= 1 and name.split("@")[1].isdigit() else None
                if label is None or self.pusher is None:
                    return 400, {"success": False, "message": f"msl sink: cannot label adapter {name!r}"}
                self.pusher.push_adapter(lora_path, label)
                return 200, OK
            if path == "/update_weight_version":
                self.weight_version = str(body.get("new_version") or body.get("weight_version") or self.weight_version)
                return 200, OK
            if path in ("/pause_generation", "/continue_generation", "/flush_cache", "/unload_lora_adapter",
                        "/abort_request"):
                return 200, OK
            if path in ("/generate",) or path.startswith("/v1/"):
                return 503, {"success": False, "message": "msl sink: no sampling through the trainer engine"}
            return 501, {"success": False, "message": f"msl sink: {path} is not supported"}


def make_server(state: SinkState, host: str = "0.0.0.0", port: int = 0) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, obj: Any) -> None:
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            p = self.path.split("?", 1)[0]
            state.calls.append({"m": "GET", "path": p})
            if p.startswith("/health") or p == "/metrics":
                return self._send(200, {})
            if p in ("/server_info", "/get_server_info"):
                return self._send(200, state.server_info())
            if p in ("/model_info", "/get_model_info"):
                return self._send(200, {"model_path": state.model_path, "is_generation": True,
                                        "weight_version": state.weight_version})
            if p == "/get_weight_version":
                return self._send(200, {"weight_version": state.weight_version})
            if p == "/v1/models":
                return self._send(200, {"object": "list", "data": [{"id": state.model_path, "object": "model"}]})
            if p == "/flush_cache":
                return self._send(200, OK)
            return self._send(404, {"success": False, "message": f"msl sink: GET {p}"})

        def do_POST(self):
            p = self.path.split("?", 1)[0]
            n = int(self.headers.get("content-length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                body = {}
            state.calls.append({"m": "POST", "path": p, "body": {k: body[k] for k in list(body)[:6]}})
            try:
                code, out = state.post(p, body)
            except PushError as e:
                state.log(f"[sink] {p}: push failed: {e}")
                code, out = 500, {"success": False, "message": f"msl push failed: {e}"[:2000]}
            except (KeyError, ValueError, TypeError) as e:
                code, out = 400, {"success": False, "message": f"msl sink: bad {p} body: {e}"}
            self._send(code, out)

    return ThreadingHTTPServer((host, port), H)
