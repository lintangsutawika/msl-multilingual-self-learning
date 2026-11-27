"""Diagnose Qwen3.6 LoRA export consistency: adapters/merged exports of step 0 and step 1 vs base (prompt logprobs)."""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

MODEL, RUN, SPOOL, OUT = sys.argv[1:5]
KEY = os.urandom(16).hex()
SG = [sys.executable, "-m", "sglang.launch_server", "--model-path", MODEL, "--tp-size", "1", "--host", "127.0.0.1",
      "--context-length", "65536", "--api-key", KEY, "--admin-api-key", KEY, "--weight-version", "0"]
LORA = ["--enable-lora", "--max-lora-rank", "16", "--lora-target-modules", "all", "--experts-shared-outer-loras",
        "--lora-backend", "triton", "--max-loaded-loras", "4", "--max-loras-per-batch", "4"]


def req(url, body=None, timeout=3600):
    r = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                               headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.loads(f.read() or b"null")


def start(name, gpu, port, extra):
    p = subprocess.Popen(SG + ["--port", str(port)] + extra, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                         stdout=open(f"{OUT}/diag_{name}.log", "w"), stderr=subprocess.STDOUT)
    u = f"http://127.0.0.1:{port}"
    while True:
        if p.poll() is not None:
            raise SystemExit(f"{name} died")
        try:
            urllib.request.urlopen(u + "/health", timeout=5); return p, u
        except Exception:
            time.sleep(5)


E = {n: start(n, g, 33000 + 100 * g, LORA if n == "A" else []) for n, g in (("A", 3), ("B", 4), ("C", 5), ("D", 6))}
uA, uB, uC, uD = (E[n][1] for n in "ABCD")
for s in (0, 1):
    print(req(uA + "/load_lora_adapter", {"lora_name": f"a{s}", "lora_path": f"{RUN}/hf/step_{s}/adapter"})["success"], flush=True)
print(req(uC + "/update_weights_from_disk", {"model_path": f"{RUN}/hf/step_0", "weight_version": "1"})["success"], flush=True)
print(req(uD + "/update_weights_from_disk", {"model_path": f"{RUN}/hf/step_1", "weight_version": "2"})["success"], flush=True)

seqs = []
for f in sorted(Path(SPOOL).glob("*.jsonl")):
    for line in open(f):
        d = json.loads(line)
        ids = (d.get("prompt_token_ids") or []) + (d.get("response_token_ids") or [])
        if 1500 < len(ids) < 20000:
            seqs.append((ids, len(d.get("prompt_token_ids") or [])))
        break
    if len(seqs) >= 4:
        break


def lps(url, ids, lora=None):
    body = {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}, "return_logprob": True,
            "logprob_start_len": 0, **({"lora_path": lora} if lora else {})}
    return [x[0] for x in req(url + "/generate", body)["meta_info"]["input_token_logprobs"] if x[0] is not None]


def d(x, y, frm=0):
    z = [abs(p - q) for p, q in zip(x[frm:], y[frm:])]
    return round(sum(z) / max(1, len(z)), 4), round(max(z), 3)


res = []
for ids, plen in seqs:
    base, a0, a1, m0, m1 = lps(uB, ids), lps(uA, ids, "a0"), lps(uA, ids, "a1"), lps(uC, ids), lps(uD, ids)
    r = {"tokens": len(ids)}
    for name, (x, y) in {"a0_vs_base": (a0, base), "a1_vs_base": (a1, base), "a0_vs_a1": (a0, a1),
                         "m0_vs_base": (m0, base), "m1_vs_base": (m1, base), "m0_vs_m1": (m0, m1),
                         "a0_vs_m0": (a0, m0), "a1_vs_m1": (a1, m1)}.items():
        r[name] = d(x, y)
        r[name + "_resp"] = d(x, y, plen - 1)
    r["mean_lp_base"] = round(sum(base) / len(base), 3)
    res.append(r); print(r, flush=True)
Path(OUT, "export_diag.json").write_text(json.dumps(res, indent=1))
for p, _ in E.values():
    p.terminate()
