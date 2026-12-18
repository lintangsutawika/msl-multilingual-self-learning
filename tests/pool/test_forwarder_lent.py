"""The forwarder's lent-engine opt-in (FWD_INCLUDE_LENT_TO, docs/port/platoon-lend.md): node_forwarder.py in local
mode, POOL_SPEC = a pool of fake keyed engines, one node lent to the run."""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("httpx")
pytest.importorskip("aiohttp")
pytest.importorskip("websockets")

import msl_lend  # noqa: E402
import msl_pool as mp  # noqa: E402
from fake_engines import make_pool, refresh_nodes  # noqa: E402

FWD = Path(__file__).resolve().parents[2] / "src" / "relay" / "node_forwarder.py"
SECRET = "test-secret"
RUN = "msl-backend-t"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start_forwarder(spec, spool, **env):
    port = free_port()
    e = {**os.environ, "RELAY_SECRET": SECRET, "LOCAL_PORT": str(port), "POOL_SPEC": str(spec),
         "CAPTURE_DIR": str(spool), "UPSTREAM_HEALTH_PATH": "/health", **env}
    for k in ("FWD_INCLUDE_LENT_TO", "FWD_INCLUDE_UNLENT"):
        if k not in env:
            e.pop(k, None)
    p = subprocess.Popen([sys.executable, str(FWD)], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for _ in range(150):
        if p.poll() is not None:
            pytest.fail(f"forwarder exited: {p.stdout.read().decode()[-2000:]}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            break
        except Exception:
            time.sleep(0.1)
    return p, f"http://127.0.0.1:{port}"


def call(url, path, body=None, method="POST"):
    data = json.dumps(body or {}).encode() if method == "POST" else None
    req = urllib.request.Request(url + path, data=data, method=method,
                                 headers={"content-type": "application/json", "authorization": f"Bearer {SECRET}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


CHAT = {"model": "q", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def pool(tmp_path):
    cfg, spec, engines = make_pool(tmp_path, nodes=2)
    procs = []
    yield cfg, spec, engines, procs
    for p in procs:
        p.terminate()
        p.wait(10)
    for e in engines:
        e.close()


def chat_hits(engines):
    return [sum(h["path"] == "/v1/chat/completions" for h in e.hits) for e in engines]


def test_default_skips_lent_nodes(pool, tmp_path):
    cfg, spec, engines, procs = pool
    msl_lend.lend(cfg, [1], to=RUN, run_dir=tmp_path / "t", drain_timeout=5)
    p, url = start_forwarder(spec, tmp_path / "spool")
    procs.append(p)
    for i in range(6):
        assert call(url, f"/sessions/trial{i}/v1/chat/completions", CHAT)[0] == 200
    assert chat_hits(engines) == [6, 0]


def test_opt_in_routes_to_lent_engines_only(pool, tmp_path):
    cfg, spec, engines, procs = pool
    msl_lend.lend(cfg, [1], to=RUN, run_dir=tmp_path / "t", drain_timeout=5)
    engines[1].weight_version = "4"         # pushed by the backend's disk-delta sync
    spool = tmp_path / "spool"
    p, url = start_forwarder(spec, spool, FWD_INCLUDE_LENT_TO=RUN)
    procs.append(p)
    for i in range(6):
        st, resp = call(url, f"/sessions/trial{i}/v1/chat/completions", CHAT)
        assert st == 200 and resp["choices"][0]["message"]["content"] == "node1"
    assert chat_hits(engines) == [0, 6] and engines[1].denied == []
    recs = [json.loads(line) for f in spool.glob("*.jsonl") for line in f.read_text().splitlines()]
    assert len(recs) == 6
    assert all(r["weight_version"] == 4 and r["weight_version_source"] == "engine"
               and r["upstream"] == engines[1].url for r in recs)
    # admin routes are never forwarded (single-key pool: the injected key would unlock them)
    for path in ("/update_weights_from_disk", "/sessions/trial0/update_weights_from_disk", "//pull_weights",
                 "/pause_generation?x=1"):
        assert call(url, path, {"model_path": "/evil"})[0] == 403
    assert not [h for e in engines for h in e.hits if h["path"] != "/v1/chat/completions"]


def test_opt_in_with_unlent(pool, tmp_path):
    cfg, spec, engines, procs = pool
    msl_lend.lend(cfg, [1], to=RUN, run_dir=tmp_path / "t", drain_timeout=5)
    p, url = start_forwarder(spec, tmp_path / "spool", FWD_INCLUDE_LENT_TO=RUN, FWD_INCLUDE_UNLENT="1")
    procs.append(p)
    for i in range(12):
        assert call(url, f"/sessions/trial{i}/v1/chat/completions", CHAT)[0] == 200
    a, b = chat_hits(engines)
    assert a > 0 and b > 0 and a + b == 12


def test_opt_in_other_run_or_unchecked(pool, tmp_path):
    """Nodes lent to another run, or to this run before lend() finished its checks ("forward" unset), are not
    used; with no engine left the call fails and /health reports the upstream down (no fallback to the router)."""
    cfg, spec, engines, procs = pool
    msl_lend.lend(cfg, [1], to="someone-else", run_dir=tmp_path / "t", drain_timeout=5)
    msl_lend.lend(cfg, [0], to=RUN, run_dir=tmp_path / "t2", drain_timeout=5)
    msl_lend._set_forward(cfg, [0], False)
    p, url = start_forwarder(spec, tmp_path / "spool", FWD_INCLUDE_LENT_TO=RUN)
    procs.append(p)
    st, body = call(url, "/sessions/a/v1/chat/completions", CHAT)
    assert st == 502 and RUN in body["error"]["message"]
    h = call(url, "/health", method="GET")[1]
    assert h["bridge_connected"] is False
    assert chat_hits(engines) == [0, 0]


def test_unlend_stops_forwarding(pool, tmp_path):
    """After unlend the node is an ordinary pool node again: an opt-in forwarder with FWD_INCLUDE_UNLENT=0 no
    longer uses it (it serves the pool's policy, the base)."""
    cfg, spec, engines, procs = pool
    msl_lend.lend(cfg, [1], to=RUN, run_dir=tmp_path / "t", drain_timeout=5)
    p, url = start_forwarder(spec, tmp_path / "spool", FWD_INCLUDE_LENT_TO=RUN)
    procs.append(p)
    assert call(url, "/sessions/a/v1/chat/completions", CHAT)[0] == 200
    msl_lend.unlend(cfg, to=RUN, run_dir=tmp_path / "t")
    refresh_nodes(cfg, engines)
    time.sleep(10.5)    # the forwarder re-reads the pool every 10 s
    st, _ = call(url, "/sessions/b/v1/chat/completions", CHAT)
    assert st == 502 and chat_hits(engines) == [0, 1]


def test_router_routing_refused(pool, tmp_path):
    cfg, spec, engines, procs = pool
    port = free_port()
    e = {**os.environ, "RELAY_SECRET": SECRET, "LOCAL_PORT": str(port), "POOL_SPEC": str(spec),
         "FWD_INCLUDE_LENT_TO": RUN, "POOL_ROUTING": "router"}
    r = subprocess.run([sys.executable, str(FWD)], env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "POOL_ROUTING=engine" in (r.stderr + r.stdout)
