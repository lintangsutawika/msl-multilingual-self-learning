"""Fake keyed SGLang engines + an MSL pool dir around them (no GPUs, no jobs), for the lend / forwarder tests.

The auth rule is SGLang 0.5.20's (srt/utils/auth.py decide_request_auth, the version in miles.sif and
miles_latest.sif): /health* and /metrics* are open; admin routes (ADMIN_OPTIONAL) need the admin key when one is
configured; every other route needs the API key."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ADMIN = ("/update_weights_from_disk", "/pull_weights", "/pause_generation", "/continue_generation", "/flush_cache",
         "/update_weight_version", "/load_lora_adapter", "/unload_lora_adapter")


class Engine:
    """lora=None: a plain engine. lora={...}: started with --enable-lora; the dict is merged into /server_info
    (max_lora_rank, max_loaded_loras, experts_shared_outer_loras, enable_lora). SGLang's LoRA API: /load_lora_adapter
    (400 "already loaded" for a registered name), /unload_lora_adapter, /v1/models lists adapters with a parent, a chat
    naming an adapter the engine lacks gets 400 "...has never been loaded..."; the reply's content names the adapter."""

    def __init__(self, *, api_key: str, admin_key: str, model_path: str, weight_version: str = "0", name: str = "e",
                 lora: dict | None = None):
        self.api_key, self.admin_key, self.model_path = api_key, admin_key, model_path
        self.weight_version, self.name = weight_version, name
        self.lora = lora
        self.adapters: dict[str, str] = {}
        self.hits: list[dict] = []
        self.denied: list[str] = []
        eng = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _ok(self, path: str) -> bool:
                if path.startswith("/health") or path.startswith("/metrics"):
                    return True
                want = eng.admin_key if (path in ADMIN and eng.admin_key) else eng.api_key
                if not want:
                    return True
                if self.headers.get("Authorization", "") == f"Bearer {want}":
                    return True
                eng.denied.append(path)
                self._send(401, {"error": "unauthorized"})
                return False

            def _send(self, code, obj, ctype="application/json"):
                body = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
                self.send_response(code)
                self.send_header("content-type", ctype)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if not self._ok(path):
                    return
                if path == "/health":
                    self._send(200, {})
                elif path == "/metrics":
                    self._send(200, "sglang:num_running_reqs 0\nsglang:num_queue_reqs 0\n", "text/plain")
                elif path == "/server_info":
                    info = {"model_path": eng.model_path, "tp_size": 1, "weight_version": eng.weight_version,
                            "enable_lora": eng.lora is not None}
                    self._send(200, {**info, **(eng.lora or {})})
                elif path == "/v1/models":
                    self._send(200, {"data": [{"id": "q", "parent": None}] + [
                        {"id": n, "parent": "q", "root": p} for n, p in sorted(eng.adapters.items())]})
                elif path in ("/model_info", "/get_model_info"):
                    self._send(200, {"model_path": eng.model_path, "weight_version": eng.weight_version})
                else:
                    self._send(404, {})

            def do_POST(self):
                path = self.path.split("?", 1)[0]
                n = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if not self._ok(path):
                    return
                eng.hits.append({"path": path, "body": body})
                if path == "/update_weights_from_disk":
                    eng.model_path = body.get("model_path", eng.model_path)
                    if body.get("weight_version") is not None:
                        eng.weight_version = str(body["weight_version"])
                    self._send(200, {"success": True, "message": "ok"})
                elif path == "/load_lora_adapter":
                    if eng.lora is None:
                        self._send(400, {"success": False, "error_message": "LoRA is not enabled on this server"})
                    elif body["lora_name"] in eng.adapters:
                        self._send(400, {"success": False,
                                         "error_message": f"LoRA adapter {body['lora_name']} is already loaded"})
                    else:
                        eng.adapters[body["lora_name"]] = body["lora_path"]
                        self._send(200, {"success": True, "error_message": ""})
                elif path == "/unload_lora_adapter":
                    if eng.adapters.pop(body.get("lora_name"), None) is None:
                        self._send(400, {"success": False, "error_message": "not loaded"})
                    else:
                        self._send(200, {"success": True})
                elif path == "/v1/chat/completions" and body.get("lora_path") and body["lora_path"] not in eng.adapters:
                    self._send(400, {"object": "error", "message": "Got LoRA adapter that has never been loaded: "
                                     f"{body['lora_path']}", "code": 400})
                elif path == "/v1/chat/completions":
                    content = eng.name + (f"+{body['lora_path']}" if body.get("lora_path") else "")
                    self._send(200, {"id": "c", "model": "q", "metadata": {"weight_version": eng.weight_version},
                                     "choices": [{"index": 0, "finish_reason": "stop",
                                                  "message": {"role": "assistant", "content": content},
                                                  "prompt_token_ids": [1, 2], "response_token_ids": [3],
                                                  "logprobs": {"content": [{"logprob": -0.1}]}}],
                                     "usage": {"prompt_tokens": 2, "completion_tokens": 1}})
                else:
                    self._send(200, {"success": True})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()


def make_pool(tmp: Path, *, nodes: int = 2, single_key: bool = True, features=("lend",), lora: dict | None = None):
    """An MSL pool spec + pool dir with `nodes` nodes of one fake engine each. Returns (cfg, spec_path, engines).
    lora: a LoRA pool ("msl": {"lora": true}) whose engines report these LoRA server args."""
    import msl_pool as mp
    from harnessforge.pool import from_config

    base = tmp / "base-model"
    base.mkdir(parents=True, exist_ok=True)
    cfg = {"pool_id": "msl-pool-test", "state_root": str(tmp / "pools"), "python": "python3",
           "policy": {"id": "0", "path": str(base), "base_model": str(base)},
           "spec": {"nodes": nodes, "gpus_per_node": 1, "tp": 1, "served_name": "q",
                    "launcher": {"kind": "local"}},
           "msl": {"router_api_key": False, "single_key": single_key, **({"lora": True} if lora is not None else {})}}
    spec_path = tmp / "pool.json"
    spec_path.write_text(json.dumps(cfg))
    Path(cfg["state_root"]).mkdir(parents=True, exist_ok=True)
    mp._make_keys(cfg)
    api, admin = mp.read_key(cfg, "api_key"), mp.read_key(cfg, "admin_api_key")
    p = from_config(mp.build_config(cfg))
    p.dir.dir.mkdir(parents=True, exist_ok=True)
    pc = p._config()
    pc["jobs"] = {str(i): f"job{i}" for i in range(nodes)}
    pc["status"] = "ready"
    p.dir.write_pool(pc)
    engines = [Engine(api_key=api, admin_key=admin, model_path=str(base), name=f"node{i}", lora=lora)
               for i in range(nodes)]
    refresh_nodes(cfg, engines, features=features)
    return cfg, spec_path, engines


def refresh_nodes(cfg, engines, *, features=("lend",), ready=True):
    import msl_pool as mp
    d = mp.pool_dir(cfg)
    d.nodes_dir.mkdir(parents=True, exist_ok=True)
    for i, e in enumerate(engines):
        (d.nodes_dir / f"{i}.json").write_text(json.dumps({
            "index": i, "host": "localhost", "ip": "127.0.0.1", "status": "ready" if ready else "starting",
            "updated_at": time.time(), "features": list(features),
            "engines": [{"k": 0, "url": e.url, "ready": ready, "policy": "0", "held": None, "alive": True}]}))
