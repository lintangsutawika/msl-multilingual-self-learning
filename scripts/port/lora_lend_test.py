"""Stage (a) of LoRA lending (docs/port/lora-lending.md): a real 1-node LoRA pool lent to the miles-tinker LoRA backend.
Run inside an rt_HC job from the repo root (it qsubs the pool and the backend job; 2 rt_HF in all); never prints keys:

    qsub -P gai51740 -q R9920261300 -v RTYPE=rt_HC -l select=1 -l walltime=03:00:00 -- <py> scripts/port/lora_lend_test.py

  1. start the LoRA lend pool (configs/pool/msl-pool-q36-lend.json: 8 TP1 engines, --enable-lora, single key); probe
     logprobs of a fixed sequence on the base (/generate, logprob_start_len 0)
  2. MSL forwarder in local mode with FWD_INCLUDE_LENT_TO + capture; lend node 0 (LoRA checks, adapter_record)
  3. qsub scripts/port/backend.pbs (miles-tinker LoRA, TP2 x EP8, disk-lora) with FRONTEND_CMD =
     scripts/port/lora_lend_client.py: push v1 (launch adapter, B = 0)
  4. calls through the forwarder name v1 and record version 1; probe logprobs under v1 = base
  5. the client trains the adapter on the probe (lr 1e-4) and pushes v2: calls name v2 / record 2; probe logprobs under
     v2 move away from the base and match the trainer's (the served adapter is the trained one); v1 still loaded
  6. the client exits -> backend.pbs exports (hf/step_0 = v2) and unlends: no adapters left, weight_version 0, base
     logprobs as before the lend, router lists all engines again
  7. stop forwarder and pool; summary in OUT/summary.json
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
SPEC = REPO / os.environ.get("LEND_SPEC", "configs/pool/msl-pool-q36-lend.json")
OUT = Path(os.environ.get("LORA_OUT", "/groups/gai51740/aci18914wh/msl/lora-lend/stage-a"))
RUN = os.environ.get("LORA_RUN", "msl-backend-lora-a")
CTRL_PY = os.environ.get("POOL_PYTHON", "/home/aci18914wh/hf-dev/remote-sandboxes/venv/bin/python")
FWD_PY = os.environ.get("FWD_PYTHON", "/home/aci18914wh/msl-multilingual-self-learning/.venv/bin/python")
PLATOON_PY = os.environ.get("PLATOON_PY", "/home/aci18914wh/hf-dev/train/platoon-msl-venv/bin/python")
MILES_SRC = os.environ.get("MILES_TINKER_SRC", "/home/aci18914wh/hf-dev/train/miles-tinker-msl-lora")
PROBE = ("The lighthouse keeper of Brannoch Point counted exactly four hundred and twelve gulls every morning, "
         "wrote the number in a green ledger, and never once told anyone why the number mattered to him.")
sys.path[:0] = [str(REPO / "src/pool"), str(REPO / "third_party/harnessforge/src")]
import msl_pool as mp  # noqa: E402

cfg = mp.read_spec(SPEC)
KEY = None
SUMMARY: dict = {"spec": str(SPEC), "run": RUN}


def log(*a):
    print(f"[lora-a {time.strftime('%H:%M:%S')}]", *a, flush=True)


def save():
    (OUT / "summary.json").write_text(json.dumps(SUMMARY, indent=1))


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


def http(method, url, body=None, key=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    h = {"content-type": "application/json"}
    if key:
        h["authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, (e.read() or b"")[:300].decode(errors="replace")
    except (urllib.error.URLError, OSError) as e:
        return None, repr(e)[:300]


def probe(engine, lora=None, tokens=None):
    """(token ids, logprobs of tokens 1..n-1) of the probe on one engine, optionally under an adapter."""
    body = {"sampling_params": {"max_new_tokens": 1, "temperature": 0.0}, "return_logprob": True,
            "logprob_start_len": 0}
    body.update({"input_ids": tokens} if tokens else {"text": PROBE})
    if lora:
        body["lora_path"] = lora
    st, r = http("POST", engine + "/generate", body, key=KEY)
    assert st == 200, (st, r)
    itl = r["meta_info"]["input_token_logprobs"]
    return [int(x[1]) for x in itl], [float(x[0]) for x in itl[1:]]


def mad(a, b):
    n = min(len(a), len(b))
    return sum(abs(x - y) for x, y in zip(a[:n], b[:n])) / max(n, 1)


def adapters(engine):
    st, r = http("GET", engine + "/v1/models", key=KEY)
    return sorted(m["id"] for m in r.get("data", []) if m.get("parent")) if st == 200 else None


def wait_file(path, what, timeout, job=None):
    t0 = time.time()
    while not path.exists():
        if time.time() - t0 > timeout:
            raise SystemExit(f"timed out ({timeout}s) waiting for {what}")
        if job and "job_state = F" in subprocess.run(["qstat", "-xf", job], capture_output=True, text=True).stdout:
            raise SystemExit(f"backend job {job} ended while waiting for {what}")
        time.sleep(5)
    log(f"{what} after {time.time() - t0:.0f}s")


def main():
    global KEY
    OUT.mkdir(parents=True, exist_ok=True)
    X = OUT / "exchange"
    X.mkdir(exist_ok=True)
    for f in X.iterdir():
        f.unlink()
    trainer = OUT / "trainer-run"
    t0 = time.time()
    pool("start")
    SUMMARY["pool_start_s"] = round(time.time() - t0)
    KEY = mp.read_key(cfg)
    engines = sorted(mp.get_pool(cfg).engines())
    log(f"pool serving after {time.time() - t0:.0f}s, {len(engines)} engines")
    st, info = http("GET", engines[0] + "/server_info", key=KEY)
    SUMMARY["server_lora"] = {k: info.get(k) for k in ("enable_lora", "max_lora_rank", "max_loaded_loras",
                                                        "max_loras_per_batch", "lora_backend",
                                                        "experts_shared_outer_loras")}
    log(f"engine LoRA flags {SUMMARY['server_lora']}")
    toks, base_lp = probe(engines[0])
    (X / "probe.json").write_text(json.dumps({"tokens": toks}))
    SUMMARY["probe_tokens"] = len(toks)

    port = socket.socket()
    port.bind(("127.0.0.1", 0))
    fport = port.getsockname()[1]
    port.close()
    secret = secrets.token_hex(16)
    spool = OUT / "spool"
    spool.mkdir(exist_ok=True)
    for f in spool.glob("*.jsonl"):
        f.unlink()
    fenv = {**os.environ, "RELAY_SECRET": secret, "LOCAL_PORT": str(fport), "POOL_SPEC": str(SPEC),
            "CAPTURE_DIR": str(spool), "UPSTREAM_HEALTH_PATH": "/health", "FWD_INCLUDE_LENT_TO": RUN}
    flog = open(OUT / "forwarder.log", "w")
    fwd = subprocess.Popen([FWD_PY, "src/relay/node_forwarder.py"], env=fenv, stdout=flog, stderr=subprocess.STDOUT)
    furl = f"http://127.0.0.1:{fport}"
    job = None
    chat = {"model": cfg["spec"]["served_name"], "messages": [{"role": "user", "content": "Name one sea bird."}],
            "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False}}

    def calls(tag, n=8):
        for i in range(n):
            st, body = http("POST", furl + f"/sessions/{tag}{i}/v1/chat/completions", chat, key=secret)
            assert st == 200, (st, body)
        recs = [json.loads(x) for f in sorted(spool.glob(f"{tag}*.jsonl")) for x in f.read_text().splitlines()]
        return sorted({(r.get("lora_path"), r["weight_version"], r["weight_version_source"]) for r in recs},
                      key=str), len(recs)

    try:
        for _ in range(200):
            if http("GET", furl + "/health")[0] == 200:
                break
            time.sleep(0.3)
        t1 = time.time()
        import msl_lend
        rec = msl_lend.lend(cfg, [0], to=RUN, run_dir=trainer, spec_path=str(SPEC), drain_timeout=300)
        SUMMARY["lend_s"] = round(time.time() - t1, 1)
        log(f"lent in {SUMMARY['lend_s']}s: {rec['status']} {len(rec['engines'])} engines, adapter_record "
            f"{rec['adapter_record']}")
        time.sleep(11)
        SUMMARY["calls_before_push"] = calls("pre")
        log(f"calls before the first push: {SUMMARY['calls_before_push']}")

        # qsub -V from inside this rt_HC job: drop the job's own PBS / resource / GPU variables, or the backend
        # inherits RTYPE=rt_HC (no GPUs) whatever -v says
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(("PBS_", "CUDA_", "NVIDIA_", "OMPI_", "SGE_")) and k not in ("RTYPE", "TMPDIR")}
        env = {**clean, "ROLLOUT_JSON": str(trainer / "rollout.json"), "TRAINER_DIR": str(trainer),
               "BACKEND_RUN_ID": RUN, "POOL_SPEC": str(SPEC), "MSL_REPO": str(REPO), "MILES_TINKER_SRC": MILES_SRC,
               "WALLTIME": "02:30:00", "KL_COEF": "0", "SPOOL_LOSS_NORM": "experiment", "SPOOL_VERSION_SHIFT": "-1",
               "FRONTEND_CMD": f"{PLATOON_PY} scripts/port/lora_lend_client.py --run-dir {trainer}/backend --dir {X}"}
        r = subprocess.run(["qsub", "-N", "msllora-a-backend", "-j", "oe", "-o", str(OUT / "backend.OU"), "-P",
                            "gai51740", "-q", "R9920261300", "-V", "-v", "RTYPE=rt_HF", "-l", "select=1", "-l",
                            "walltime=02:30:00", "scripts/port/backend.pbs"], env=env, capture_output=True, text=True,
                           cwd=REPO)
        job = r.stdout.strip()
        assert r.returncode == 0 and job, r.stderr
        SUMMARY["backend_job"] = job
        log(f"backend job {job}")
        t2 = time.time()
        wait_file(X / "v1.json", "adapter v1 (backend start + launch push)", 5400, job)
        SUMMARY["backend_ready_to_v1_s"] = round(time.time() - t2)
        cur = json.loads((trainer / "adapters" / "current.json").read_text())
        v1 = json.loads((X / "v1.json").read_text())
        SUMMARY["v1"] = {"name": cur["name"], "version": cur["version"], "push_s": round(v1["push_s"], 1),
                         "adapters": {e: adapters(e) for e in engines[:2]}}
        time.sleep(4)
        SUMMARY["calls_v1"] = calls("v1-")
        _, lp1 = probe(engines[0], cur["name"], toks)
        SUMMARY["v1"].update(engine_vs_base=mad(lp1, base_lp), engine_vs_trainer=mad(lp1, v1["trainer_logprobs"]),
                             trainer_vs_base=mad(v1["trainer_logprobs"], base_lp))
        log(f"v1: {SUMMARY['v1']} calls {SUMMARY['calls_v1']}")
        save()
        (X / "go2").touch()
        wait_file(X / "v2.json", "adapter v2", 1800, job)
        cur2 = json.loads((trainer / "adapters" / "current.json").read_text())
        v2 = json.loads((X / "v2.json").read_text())
        time.sleep(4)
        SUMMARY["calls_v2"] = calls("v2-")
        _, lp2 = probe(engines[0], cur2["name"], toks)
        _, lp2b = probe(engines[5], cur2["name"], toks)
        _, lp1again = probe(engines[0], cur["name"], toks)
        SUMMARY["v2"] = {"name": cur2["name"], "version": cur2["version"], "push_s": round(v2["push_s"], 1),
                         "engine_vs_base": mad(lp2, base_lp), "engine_vs_trainer": mad(lp2, v2["trainer_logprobs"]),
                         "engine0_vs_engine5": mad(lp2, lp2b),
                         "mean_lp_base": sum(base_lp) / len(base_lp), "mean_lp_v2": sum(lp2) / len(lp2),
                         "mean_lp_trainer_v2": sum(v2["trainer_logprobs"]) / len(v2["trainer_logprobs"]),
                         "v1_still_served_vs_before": mad(lp1again, lp1),
                         "adapters": {e: adapters(e) for e in engines[:2]}, "train_metrics": v2.get("metrics")}
        log(f"v2: {json.dumps(SUMMARY['v2'])[:1500]} calls {SUMMARY['calls_v2']}")
        save()
        (X / "done").touch()
        t3 = time.time()
        while "job_state = F" not in subprocess.run(["qstat", "-xf", job], capture_output=True, text=True).stdout:
            if time.time() - t3 > 1800:
                raise SystemExit("backend job did not end within 30 min of done")
            time.sleep(10)
        log(f"backend job ended {time.time() - t3:.0f}s after done")
        rj = json.loads((trainer / "rollout.json").read_text())
        SUMMARY["after_unlend"] = {
            "rollout_status": rj.get("status"), "base_reloaded": rj.get("base_reloaded"),
            "unloaded": {k: v for k, v in (rj.get("unloaded_adapters") or {}).items()},
            "adapters_left": {e: adapters(e) for e in engines},
            "versions": mp.engine_versions(cfg, engines),
            "lent": mp.pool_dir(cfg).pool().get("lent"),
            "router_workers": len(mp.get_pool(cfg).router_workers()),
            "hf": sorted(p.name for p in (trainer / "hf").iterdir()) if (trainer / "hf").is_dir() else [],
        }
        _, lp_after = probe(engines[0], None, toks)
        SUMMARY["after_unlend"]["base_vs_before_lend"] = mad(lp_after, base_lp)
        log(f"after unlend: {json.dumps(SUMMARY['after_unlend'])[:2000]}")
        ok = (SUMMARY["calls_v1"][0] == [[cur["name"], cur["version"], "adapter"]] or
              SUMMARY["calls_v1"][0] == [(cur["name"], cur["version"], "adapter")])
        SUMMARY["ok"] = bool(ok and rj.get("status") == "returned"
                             and not any(SUMMARY["after_unlend"]["adapters_left"].values()))
        log(f"STAGE A {'PASSED' if SUMMARY['ok'] else 'CHECK'}")
    except BaseException as e:
        SUMMARY["error"] = f"{type(e).__name__}: {str(e)[:2000]}"
        log("ERROR", SUMMARY["error"])
        raise
    finally:
        save()
        if job:
            subprocess.run(["qdel", job], capture_output=True)
        fwd.terminate()
        fwd.wait(30)
        flog.close()
        try:
            import msl_lend
            if mp.pool_dir(cfg).pool().get("lent"):
                msl_lend.unlend(cfg, to=RUN, run_dir=trainer)
        except Exception as e:
            log(f"final unlend: {e}")
        pool("stop", check=False)
        log("pool stop requested")


if __name__ == "__main__":
    main()
