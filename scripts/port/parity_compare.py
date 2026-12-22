"""C3 parity: MILES (--dump-details policy_loss_debug) vs backend (parity_backend.py npz) per-token logprobs, per step.
Samples are matched by their rollout logprobs on the trained tokens (exact float32 equality)."""
import glob, hashlib, json, sys
import numpy as np, torch

dump, bnpz = sys.argv[1], sys.argv[2]
B = np.load(bnpz)
by_roll = {}
for k in B.files:
    if k.endswith("_rollout"):
        base = k[:-len("_rollout")]
        by_roll[hashlib.sha1(B[k].astype(np.float32).tobytes()).hexdigest()] = base
res = {}
seen = set()
for f in sorted(glob.glob(f"{dump}/policy_loss_debug/rank_*_call_*.pt")):
    d = torch.load(f, map_location="cpu", weights_only=False)
    for s in d["samples"]:
        m = s["local_loss_mask"] > 0
        roll = s["rollout_log_probs"][m].numpy().astype(np.float32)
        base = by_roll.get(hashlib.sha1(roll.tobytes()).hexdigest())
        if base is None or base in seen:
            continue
        seen.add(base)
        step = base.split("_")[0]
        tm = s["train_log_probs"][m].numpy()
        tb = B[base + "_train"]
        r = res.setdefault(step, {"n": 0, "tokens": 0, "abs": [], "miles_vs_rollout": [], "backend_vs_rollout": []})
        r["n"] += 1; r["tokens"] += len(tm)
        r["abs"].append(np.abs(tm - tb)); r["miles_vs_rollout"].append(np.abs(tm - roll)); r["backend_vs_rollout"].append(np.abs(tb - roll))
out = {}
for step, r in sorted(res.items()):
    a = np.concatenate(r["abs"]); mr = np.concatenate(r["miles_vs_rollout"]); br = np.concatenate(r["backend_vs_rollout"])
    out[step] = {"matched_samples": r["n"], "tokens": r["tokens"],
                 "miles_vs_backend": {"mean": float(a.mean()), "p50": float(np.median(a)), "p99": float(np.quantile(a, .99)), "max": float(a.max())},
                 "miles_vs_rollout_mean": float(mr.mean()), "backend_vs_rollout_mean": float(br.mean())}
print(json.dumps(out, indent=1))
print("backend samples:", sum(1 for k in B.files if k.endswith("_train")), "matched:", len(seen))
