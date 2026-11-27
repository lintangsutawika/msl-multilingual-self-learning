"""Tensor-by-tensor comparison of a merged HF export with the base snapshot (CPU)."""
import json, sys, collections, re
import torch
from safetensors import safe_open
base, exp = sys.argv[1], sys.argv[2]
bi = json.load(open(f"{base}/model.safetensors.index.json"))["weight_map"]
ei = json.load(open(f"{exp}/model.safetensors.index.json"))["weight_map"]
print("keys base", len(bi), "export", len(ei), "missing in export", sorted(set(bi) - set(ei))[:10], "extra", sorted(set(ei) - set(bi))[:10])
handles = {}
def get(d, f, k):
    h = handles.get((d, f)) or handles.setdefault((d, f), safe_open(f"{d}/{f}", "pt"))
    return h.get_tensor(k)
stats = collections.defaultdict(list)
worst = []
for k in sorted(bi):
    if k not in ei: continue
    a, b = get(base, bi[k], k).float(), get(exp, ei[k], k).float()
    if a.shape != b.shape:
        print("SHAPE", k, a.shape, b.shape); continue
    d = (a - b)
    rel = (d.norm() / (a.norm() + 1e-12)).item()
    cat = re.sub(r"\.\d+\.", ".N.", k)
    stats[cat].append((rel, d.abs().max().item(), bool(torch.equal(a, b))))
    worst.append((rel, k))
for cat, v in sorted(stats.items()):
    print(f"{cat:80s} n={len(v):4d} identical={sum(x[2] for x in v):4d} rel_max={max(x[0] for x in v):.3e} absmax={max(x[1] for x in v):.3e}")
print("worst:", sorted(worst)[-8:])
