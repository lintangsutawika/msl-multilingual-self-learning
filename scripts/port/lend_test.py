"""C1b real 1-node lend test (docs/port/platoon-lend.md). Run inside an rt_HC job from the repo root; never prints keys:
    qsub -P gai51740 -q R9920261300 -v RTYPE=rt_HC -l select=1 -l walltime=01:30:00 -- <python3.12> scripts/port/lend_test.py

  1. start the 1-node keyed pool (configs/pool/msl-pool-9b-lendtest.json, single key) and wait until it serves
  2. key checks: no key -> 401 on /server_info (what harnessforge's unauthenticated check_engine gets); the ONE key
     -> 200 on /server_info (NORMAL) and on /update_weight_version (ADMIN_OPTIONAL), i.e. what miles' one key needs
  3. start MSL's forwarder (local mode, POOL_SPEC, FWD_INCLUDE_LENT_TO=<dummy run>) + capture
  4. lend node 0 to the dummy run -> router lists none of its engines; the forwarder still reaches them (records
     the serving engine and its weight_version)
  5. set one lent engine's weight_version to "1" (as a disk-delta sync would) -> the forwarder records 1 for calls
     served there (weight_version_source engine)
  6. unlend -> every engine back on policy "0" (reloaded + verified), router lists all 8 again
  7. stop forwarder + pool
"""
import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path.cwd()
SPEC = REPO / "configs/pool/msl-pool-9b-lendtest.json"
OUT = Path(os.environ.get("C1B_OUT", "/groups/gai51740/aci18914wh/msl/c1b/real"))
RUN = "c1b-dummy-run"
CTRL_PY = os.environ.get("POOL_PYTHON", "/home/aci18914wh/hf-dev/remote-sandboxes/venv/bin/python")
FWD_PY = os.environ.get("FWD_PYTHON", "/home/aci18914wh/msl-multilingual-self-learning/.venv/bin/python")
sys.path[:0] = [str(REPO / "src/pool"), str(REPO / "third_party/harnessforge/src")]
import msl_pool as mp  # noqa: E402
import msl_lend  # noqa: E402

cfg = mp.read_spec(SPEC)
KEY = mp.read_key(cfg) if mp.key_dir(cfg).exists() else None


def log(*a):
    print(f"[c1b {time.strftime('%H:%M:%S')}]", *a, flush=True)


def pool(*args, check=True):
    r = subprocess.run(["bash", "scripts/port/pool.sh", *args], env={**os.environ, "POOL_SPEC": str(SPEC),
                       "POOL_PYTHON": CTRL_PY}, capture_output=True, text=True)
    log(f"pool.sh {' '.join(args)} -> rc={r.returncode}")
    if r.stdout.strip():
        print(r.stdout.strip()[-3000:], flush=True)
    if r.returncode and r.stderr.strip():
        print(r.stderr.strip()[-3000:], flush=True)
    if check and r.returncode:
        raise SystemExit(f"pool.sh {args[0]} failed")
    return r


def http(method, url, body=None, key=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    h = {"content-type": "application/json"}
    if key:
        h["authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, (e.read() or b"")[:200].decode(errors="replace")
    except (urllib.error.URLError, OSError) as e:
        return None, repr(e)[:200]


def router_workers():
    return sorted(mp.get_pool(cfg).router_workers())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pool("start")                         # waits until ready
    log(f"pool serving after {time.time() - t0:.0f}s")
    global KEY
    KEY = mp.read_key(cfg)
    assert mp.read_key(cfg, "admin_api_key") == KEY, "single_key spec must write one secret"
    p = mp.get_pool(cfg)
    engines = sorted(p.engines())
    log(f"engines ({len(engines)}): {engines}")
    log(f"router workers before lend ({len(router_workers())}): {router_workers()}")
    assert len(engines) == 8 and router_workers() == engines

    e0 = engines[0]
    st_nokey, _ = http("GET", e0 + "/server_info")
    st_key, info = http("GET", e0 + "/server_info", key=KEY)
    st_adm, _ = http("POST", e0 + "/update_weight_version", {"new_version": "0", "abort_all_requests": False}, key=KEY)
    log(f"/server_info no key -> {st_nokey} (harnessforge check_engine sends none); one key -> {st_key} "
        f"(model_path={info.get('model_path') if isinstance(info, dict) else '?'}, weight_version="
        f"{info.get('weight_version') if isinstance(info, dict) else '?'}); /update_weight_version one key -> {st_adm}")
    assert st_nokey == 401 and st_key == 200 and st_adm == 200

    # forwarder (local mode) with the opt-in
    port = socket.socket()
    port.bind(("127.0.0.1", 0))
    fport = port.getsockname()[1]
    port.close()
    secret = secrets.token_hex(16)
    spool = OUT / "spool"
    spool.mkdir(exist_ok=True)
    fenv = {**os.environ, "RELAY_SECRET": secret, "LOCAL_PORT": str(fport), "POOL_SPEC": str(SPEC),
            "CAPTURE_DIR": str(spool), "UPSTREAM_HEALTH_PATH": "/health", "FWD_INCLUDE_LENT_TO": RUN}
    flog = open(OUT / "forwarder.log", "w")
    fwd = subprocess.Popen([FWD_PY, "src/relay/node_forwarder.py"], env=fenv, stdout=flog, stderr=subprocess.STDOUT)
    furl = f"http://127.0.0.1:{fport}"
    try:
        for _ in range(200):
            if http("GET", furl + "/health")[0] == 200:
                break
            if fwd.poll() is not None:
                raise SystemExit("forwarder exited; see forwarder.log")
            time.sleep(0.3)
        h = http("GET", furl + "/health")[1]
        log(f"forwarder up (opt-in {RUN}), before lend: /health upstream_ok={h.get('upstream_ok')} "
            f"(no engine lent to the run yet -> down, new trials would wait)")
        chat = {"model": "qwen3.5-9B", "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 8,
                "chat_template_kwargs": {"enable_thinking": False}}
        st, body = http("POST", furl + "/sessions/pre-lend/v1/chat/completions", chat, key=secret)
        log(f"forwarder call before lend -> {st} {str(body)[:160]}")
        assert st == 502

        # lend
        t1 = time.time()
        rec = msl_lend.lend(cfg, [0], to=RUN, run_dir=OUT / "trainer-run", spec_path=str(SPEC), drain_timeout=300)
        log(f"lend took {time.time() - t1:.1f}s; rollout.json status={rec['status']} engines={rec['engines']} "
            f"policy={rec['policy']} engine_local_dir={rec['engine_local_dir']}")
        rw = router_workers()
        log(f"router workers after lend ({len(rw)}): {rw}")
        assert not set(rw) & set(engines)
        st_r, _ = http("POST", mp.router_url(cfg) + "/v1/chat/completions", chat, key=KEY, timeout=30)
        log(f"router /v1/chat/completions after lend -> {st_r} (no workers)")
        log("lent status: " + json.dumps(msl_lend.lent_status(cfg)["lent"]))

        time.sleep(11)      # forwarder pool refresh (10 s)
        h = http("GET", furl + "/health")[1]
        log(f"forwarder /health after lend: upstream_ok={h.get('upstream_ok')}")
        for i in range(8):
            st, body = http("POST", furl + f"/sessions/trial{i}/v1/chat/completions", chat, key=secret)
            assert st == 200, (st, body)
        # 5. a "pushed" version on one lent engine
        target = engines[3]
        st_v, _ = http("POST", target + "/update_weight_version", {"new_version": "1", "abort_all_requests": False},
                       key=KEY)
        log(f"set weight_version=1 on {target} (as a disk-delta sync would) -> {st_v}")
        for i in range(8, 40):
            st, body = http("POST", furl + f"/sessions/trial{i}/v1/chat/completions", chat, key=secret)
            assert st == 200, (st, body)
        st_a, _ = http("POST", furl + "/update_weights_from_disk", {"model_path": "/nonexistent"}, key=secret)
        log(f"admin route through the forwarder -> {st_a}")
        assert st_a == 403
        recs = [json.loads(line) for f in sorted(spool.glob("trial*.jsonl")) for line in f.read_text().splitlines()]
        by = {}
        for r in recs:
            by.setdefault(r["upstream"], set()).add((r["weight_version"], r["weight_version_source"]))
        log(f"forwarder records: {len(recs)} calls over {len(by)} lent engines; (weight_version, source) per engine:")
        for u in sorted(by):
            print(f"    {u}: {sorted(by[u])}", flush=True)
        assert set(by) <= set(engines) and len(recs) == 40
        for r in recs:
            after = int(r["trial"].removeprefix("trial")) >= 8
            want = 1 if (r["upstream"] == target and after) else 0
            assert (r["weight_version"], r["weight_version_source"]) == (want, "engine"), r["trial"]
        log(f"calls on {target} after the version change: "
            f"{sum(1 for r in recs if r['upstream'] == target and int(r['trial'][5:]) >= 8)}, all recorded as v1")

        # 6. unlend
        t2 = time.time()
        out = msl_lend.unlend(cfg, to=RUN, run_dir=OUT / "trainer-run")
        log(f"unlend took {time.time() - t2:.1f}s: returned {out['returned']}, versions {out['versions']}")
        assert set(out["versions"].values()) == {0}
        for _ in range(30):
            if router_workers() == engines:
                break
            time.sleep(2)
        log(f"router workers after unlend ({len(router_workers())}): {router_workers() == engines}")
        assert router_workers() == engines
        rj = json.loads((OUT / "trainer-run/rollout.json").read_text())
        log(f"rollout.json after unlend: status={rj['status']} returned_versions={rj.get('returned_versions')}")
        log(f"pool policy {mp.pool_dir(cfg).pool()['policy']['id']}, lent={mp.pool_dir(cfg).pool().get('lent')}; "
            f"lend_history ops={[h['op'] for h in mp.pool_dir(cfg).pool().get('lend_history', [])]}")
        st_r, _ = http("POST", mp.router_url(cfg) + "/v1/chat/completions", chat, key=KEY, timeout=120)
        log(f"router /v1/chat/completions after unlend -> {st_r}")
        log("C1B REAL TEST PASSED")
    finally:
        fwd.terminate()
        fwd.wait(30)
        flog.close()
        pool("stop", check=False)
        log("pool stop requested")


if __name__ == "__main__":
    main()
