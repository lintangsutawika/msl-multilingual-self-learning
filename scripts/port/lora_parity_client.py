"""Stage (b) of LoRA lending (docs/port/lora-lending.md), the backend side: a fixed batch of recorded 35B calls (a spool
sampled on the base, no presence penalty) through the miles-tinker LoRA backend at its initial adapter (B = 0, i.e. the
base), as the old MILES LoRA trainer's gap test did on the same spool (qwen36.md: TP2 x CP4, step 0):

  * per-token logprobs of the sampled response tokens (tinker forward, cross_entropy) vs the sampler's recorded
    logprobs -> |d| and d per token (the trainer/sampler gap);
  * one PPO step (clip 0.8/1.28, advantages +1/-1 alternating, weights = 1 / response tokens per datum, platoon's
    shape) -> loss and grad_norm, then a second forward -> how far the step moved the batch.

Run as backend.pbs FRONTEND_CMD (platoon venv). Writes --out (json) and --out.npz.
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import tinker
from tinker import types

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--spool", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--max-tokens", type=int, default=131072)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--fresh-sample", type=int, default=0,
                help="N > 0: replace each recorded response by N new tokens sampled (temperature 1) on a lent engine at "
                     "the base, with its logprobs (trainer and sampler then share weights and SGLang version)")
a = ap.parse_args()
MAINLINE = os.environ.get("BACKEND_MILES") == "mainline"
g = json.loads((Path(a.run_dir) / "gateway.json").read_text())
run = json.loads((Path(a.run_dir) / "run.json").read_text())
os.environ.setdefault("TINKER_API_KEY", "tml-local")
os.environ["no_proxy"] = ",".join(x for x in (g.get("ip", ""), "127.0.0.1", os.environ.get("no_proxy", "")) if x)


def log(*x):
    print(f"[lora-parity {time.strftime('%H:%M:%S')}]", *x, flush=True)


# a deterministic batch: the last call of each of the first trials (sorted), aligned ids/logprobs, under the cap
recs = []
for f in sorted(glob.glob(f"{a.spool}/*.jsonl")):
    last = None
    for line in open(f):
        r = json.loads(line)
        if r.get("ids_logprobs_aligned") and r.get("response_token_ids") and \
                len(r["prompt_token_ids"]) + len(r["response_token_ids"]) <= a.max_tokens:
            last = r
    if last is not None:
        recs.append(last)
    if len(recs) >= a.n:
        break
if a.fresh_sample:
    import urllib.request
    lend = json.loads((Path(a.run_dir).parent / "rollout.json").read_text())
    key = Path(lend["api_key_file"]).read_text().strip()
    url = lend["engine_urls"][0].rstrip("/")
    for r in recs:
        req = urllib.request.Request(url + "/generate", data=json.dumps({
            "input_ids": r["prompt_token_ids"], "return_logprob": True,
            "sampling_params": {"temperature": 1.0, "max_new_tokens": a.fresh_sample, "skip_special_tokens": False}}).encode(),
            headers={"content-type": "application/json", "Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=1800) as resp:
            meta = json.loads(resp.read())["meta_info"]
        r["response_token_ids"] = [int(t[1]) for t in meta["output_token_logprobs"]]
        r["response_logprobs"] = [float(t[0]) for t in meta["output_token_logprobs"]]
        r["fresh_weight_version"] = meta.get("weight_version")
    log(f"fresh samples from {url}: {[len(r['response_token_ids']) for r in recs]} tokens, "
        f"engine versions {sorted({str(r.get('fresh_weight_version')) for r in recs})}")
datums, ce, plen = [], [], []
for i, r in enumerate(recs):
    toks = r["prompt_token_ids"] + r["response_token_ids"]
    n_p, n_r = len(r["prompt_token_ids"]), len(r["response_token_ids"])
    mask = [0.0] * (n_p - 1) + [1.0] * n_r
    ce.append(types.Datum(model_input=types.ModelInput.from_ints(toks[:-1]),
                          loss_fn_inputs={"target_tokens": toks[1:], "weights": mask}))
    adv = 1.0 if i % 2 == 0 else -1.0
    inputs = {"target_tokens": toks[1:], "weights": [m / n_r for m in mask],
              "logprobs": [0.0] * (n_p - 1) + [float(x) for x in r["response_logprobs"]],
              "advantages": [adv * m for m in mask]}
    if MAINLINE:   # KL 0: the weights fed only the KL term, and mainline refuses inputs a loss does not read
        inputs.pop("weights")
    datums.append(types.Datum(model_input=types.ModelInput.from_ints(toks[:-1]), loss_fn_inputs=inputs))
    plen.append(n_p)
log(f"{len(recs)} datums, tokens {[len(d.model_input.to_ints()) for d in ce]}")
sc = tinker.ServiceClient(base_url=g["url"])
tc = sc.create_lora_training_client(base_model=run["model"]["name"], rank=int(run["gateway"]["lora"]["rank"]),
                                    **({"train_unembed": False} if MAINLINE else {}))
res = {"fresh_sample": a.fresh_sample, "mainline": MAINLINE, "n": len(recs), "tokens": [len(d.model_input.to_ints()) + 1 for d in ce], "ids": [r["id"] for r in recs]}
arrays = {}


def gap(tag):
    t0 = time.time()
    out = tc.forward(ce, loss_fn="cross_entropy").result()
    d_all, a_all = [], []
    for i, (r, o) in enumerate(zip(recs, out.loss_fn_outputs)):
        lp = np.asarray(o["logprobs"].tolist(), dtype=np.float64)[plen[i] - 1:]
        ref = np.asarray(r["response_logprobs"], dtype=np.float64)
        arrays[f"{tag}_{i}_train"], arrays[f"{i}_rollout"] = lp, ref
        d_all.append(lp - ref)
    d = np.concatenate(d_all)
    res[tag] = {"forward_s": round(time.time() - t0, 1), "tokens": int(d.size), "lp_abs_diff": float(np.abs(d).mean()),
                "lp_diff": float(d.mean()), "ess": float(np.exp(d).mean() ** 2 / np.exp(2 * d).mean()),
                "max_abs": float(np.abs(d).max())}
    log(tag, res[tag])


try:
    gap("init")
    t0 = time.time()
    fb = tc.forward_backward(datums, loss_fn="ppo",
                             loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.28}).result()
    op = tc.optim_step(types.AdamParams(learning_rate=a.lr, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=0.1,
                                        grad_clip_norm=1.0)).result()
    res["step"] = {"s": round(time.time() - t0, 1), "fb": dict(fb.metrics or {}), "optim": dict(op.metrics or {})}
    log("step", res["step"])
    gap("after_step")
    res["ok"] = True
except Exception as e:
    import traceback
    traceback.print_exc()
    res.update(ok=False, error=f"{type(e).__name__}: {str(e)[:2000]}")
finally:
    json.dump(res, open(a.out, "w"), indent=1)
    np.savez_compressed(a.out + ".npz", **arrays)
log("done", res.get("ok"))
