"""Weight-sync benchmark for Qwen3.6-35B-A3B LoRA (runs inside miles.sif on one rt_HF node; scripts/port/q36_swap_bench.sh).

Engines (TP1, one GPU each, same flags as the pool + LoRA flags where noted):
  A  base + --enable-lora (shared-outer expert LoRA)   -> /load_lora_adapter time, LoRA serving throughput
  B  base, plain                                        -> throughput control
  C  base, plain                                        -> /update_weights_from_disk of the merged export (cold read)
Checks: prompt logprobs of real spool sequences on A(+adapter) vs C(merged) (export consistency) vs B (base).
"""
import concurrent.futures as cf
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

MODEL, MERGED, ADAPTER, SPOOL, OUT = sys.argv[1:6]
KEY = os.urandom(16).hex()
SG = [sys.executable, "-m", "sglang.launch_server", "--model-path", MODEL, "--tp-size", "1", "--host", "127.0.0.1",
      "--tool-call-parser", "qwen3_coder", "--context-length", "262144", "--enable-metrics", "--api-key", KEY,
      "--admin-api-key", KEY, "--served-model-name", "qwen3.6-35B-A3B", "--weight-version", "0"]
LORA = ["--enable-lora", "--max-lora-rank", "16", "--lora-target-modules", "all", "--experts-shared-outer-loras",
        "--lora-backend", "triton", "--max-loaded-loras", "4", "--max-loras-per-batch", "4"]
res = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def req(url, body=None, timeout=3600):
    r = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                               headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.loads(f.read() or b"null")


def start(name, gpu, port, extra):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    lf = open(f"{OUT}/engine_{name}.log", "w")
    p = subprocess.Popen(SG + ["--port", str(port)] + extra, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return p, f"http://127.0.0.1:{port}"


def wait(url, p, t0):
    while True:
        if p.poll() is not None:
            raise SystemExit(f"engine {url} died")
        try:
            urllib.request.urlopen(url + "/health", timeout=5)
            return time.time() - t0
        except Exception:
            time.sleep(5)


t0 = time.time()
A = start("A_lora", 0, 32000, LORA)
B = start("B_base", 1, 32100, [])
C = start("C_merged", 2, 32200, [])
for n, (p, u) in zip("ABC", (A, B, C)):
    res[f"startup_{n}_s"] = round(wait(u, p, t0), 1)
log("up", res)
uA, uB, uC = A[1], B[1], C[1]

t = time.time()
r = req(uA + "/load_lora_adapter", {"lora_name": "v1", "lora_path": ADAPTER})
res["load_lora_adapter_s"] = round(time.time() - t, 2); res["load_lora_adapter_resp"] = str(r)[:300]
res["models_after_load"] = str(req(uA + "/v1/models"))[:600]
try:
    res["load_again_same_name"] = str(req(uA + "/load_lora_adapter", {"lora_name": "v1", "lora_path": ADAPTER}))[:300]
except Exception as e:
    res["load_again_same_name"] = f"error {e}"[:300]
t = time.time()
r = req(uA + "/load_lora_adapter", {"lora_name": "v1b", "lora_path": ADAPTER})
res["load_lora_adapter_2nd_s"] = round(time.time() - t, 2)
t = time.time()
r = req(uA + "/unload_lora_adapter", {"lora_name": "v1b"})
res["unload_lora_adapter_s"] = round(time.time() - t, 2)
t = time.time()
r = req(uC + "/update_weights_from_disk", {"model_path": MERGED, "weight_version": "1", "flush_cache": True,
                                            "abort_all_requests": False})
res["update_weights_from_disk_merged_cold_s"] = round(time.time() - t, 2); res["udfd_resp"] = str(r)[:300]
t = time.time()
r = req(uB + "/update_weights_from_disk", {"model_path": MERGED, "weight_version": "1", "flush_cache": True,
                                            "abort_all_requests": False})
res["update_weights_from_disk_merged_pagecache_s"] = round(time.time() - t, 2)
# B now serves the merged weights too; restore base on B for the control
t = time.time()
req(uB + "/update_weights_from_disk", {"model_path": MODEL, "weight_version": "0", "flush_cache": True,
                                       "abort_all_requests": False})
res["update_weights_from_disk_base_s"] = round(time.time() - t, 2)
log("swaps", {k: v for k, v in res.items() if k.endswith("_s")})

# --- logprob consistency on real sequences (prompt + response ids from spool records)
seqs = []
for f in sorted(Path(SPOOL).glob("*.jsonl"))[:400]:
    for line in open(f):
        try:
            d = json.loads(line)
        except Exception:
            continue
        ids = (d.get("prompt_token_ids") or []) + (d.get("response_token_ids") or [])
        if 2000 < len(ids) < 60000:
            seqs.append(ids)
        break
    if len(seqs) >= 6:
        break


def lps(url, ids, lora=None):
    body = {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}, "return_logprob": True,
            "logprob_start_len": 0}
    if lora:
        body["lora_path"] = lora
    m = req(url + "/generate", body)["meta_info"]["input_token_logprobs"]
    return [x[0] for x in m if x[0] is not None]


try:
    res["unknown_adapter_request"] = str(lps(uA, seqs[0][:100], "nope"))[:200]
except Exception as e:
    res["unknown_adapter_request"] = f"error {e}"[:300]
cons = []
for ids in seqs:
    a, c, b, a0 = lps(uA, ids, "v1"), lps(uC, ids), lps(uB, ids), lps(uA, ids)
    n = len(ids)
    d = lambda x, y: (round(sum(abs(p - q) for p, q in zip(x, y)) / max(1, len(x)), 5), round(max(abs(p - q) for p, q in zip(x, y)), 3))
    cons.append({"tokens": n, "adapter_vs_merged": d(a, c), "adapter_vs_base": d(a, b), "merged_vs_base": d(c, b),
                 "lora_engine_noadapter_vs_base": d(a0, b)})
res["logprob_consistency(mean_abs,max_abs)"] = cons
log("consistency", cons)


# --- decode throughput: 16 concurrent chat requests, 512 new tokens each
def bench(url, lora=None, n=16):
    body = lambda i: {"model": "qwen3.6-35B-A3B", "messages": [{"role": "user", "content": f"Write a detailed essay about topic {i}: the history of numerical linear algebra."}],
                      "max_tokens": 512, "temperature": 1.0, "ignore_eos": True, **({"lora_path": lora} if lora else {})}
    t = time.time()
    with cf.ThreadPoolExecutor(n) as ex:
        outs = list(ex.map(lambda i: req(url + "/v1/chat/completions", body(i)), range(n)))
    toks = sum(o["usage"]["completion_tokens"] for o in outs)
    return round(toks / (time.time() - t), 1)


for _ in range(1):
    bench(uB, n=4)
res["tok_s_base_B_16"] = bench(uB)
res["tok_s_lora_engine_noadapter_16"] = bench(uA)
res["tok_s_lora_engine_adapter_16"] = bench(uA, "v1")
res["tok_s_merged_C_16"] = bench(uC)
res["tok_s_base_B_64"] = bench(uB, n=64)
res["tok_s_lora_engine_adapter_64"] = bench(uA, "v1", n=64)
log("throughput", {k: v for k, v in res.items() if k.startswith("tok_s")})
Path(OUT, "swap_bench.json").write_text(json.dumps(res, indent=1))
for p, _ in (A, B, C):
    p.terminate()
log("done")
