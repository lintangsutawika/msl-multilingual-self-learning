"""Stage (a) of LoRA lending (docs/port/lora-lending.md), the Tinker side: the backend's FRONTEND_CMD in
scripts/port/backend.pbs (platoon venv python, MSL repo on PYTHONPATH). Talks to scripts/port/lora_lend_test.py
through files in --dir:

  1. waits for probe.json {"tokens"} (the orchestrator's probe sequence)
  2. LoRA client (rank from run.json), save_weights_for_sampler -> adapter v1 (B = 0: serves like the base);
     forward on the probe (trainer logprobs at v1) -> v1.json; waits for go2
  3. STEPS x (forward_backward cross_entropy on the probe + optim_step at LR) -> the adapter learns the probe;
     forward on the probe -> trainer logprobs; save_weights_for_sampler -> v2; -> v2.json
  4. waits for done (or 40 min), exits (backend.pbs then exports and unlends)
"""
import argparse
import json
import os
import time
from pathlib import Path

import tinker
from tinker import types

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)        # <trainer run>/backend
ap.add_argument("--dir", required=True)            # exchange dir with the orchestrator
ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-4)
a = ap.parse_args()
D = Path(a.dir)


def log(*x):
    print(f"[lora-client {time.strftime('%H:%M:%S')}]", *x, flush=True)


def wait_for(name, timeout=2400):
    t0 = time.time()
    while not (D / name).exists():
        if time.time() - t0 > timeout:
            raise SystemExit(f"timed out waiting for {name}")
        time.sleep(2)


def put(name, obj):
    tmp = D / f".{name}.tmp"
    tmp.write_text(json.dumps(obj))
    tmp.replace(D / name)


g = json.loads((Path(a.run_dir) / "gateway.json").read_text())
run = json.loads((Path(a.run_dir) / "run.json").read_text())
os.environ.setdefault("TINKER_API_KEY", "tml-local")
os.environ["no_proxy"] = ",".join(x for x in (g.get("ip", ""), "127.0.0.1", os.environ.get("no_proxy", "")) if x)
wait_for("probe.json")
toks = json.loads((D / "probe.json").read_text())["tokens"]
datum = types.Datum(model_input=types.ModelInput.from_ints(toks[:-1]),
                    loss_fn_inputs={"target_tokens": toks[1:], "weights": [1.0] * (len(toks) - 1)})
rank = int(run["gateway"]["lora"]["rank"])
sc = tinker.ServiceClient(base_url=g["url"])
tc = sc.create_lora_training_client(base_model=run["model"]["name"], rank=rank)
log(f"LoRA client rank {rank}; probe {len(toks)} tokens")


def trainer_logprobs():
    out = tc.forward([datum], loss_fn="cross_entropy").result()
    return [float(x) for x in out.loss_fn_outputs[0]["logprobs"].tolist()]


t0 = time.time()
s1 = tc.save_weights_for_sampler(name="v1").result()
put("v1.json", {"sampler": str(s1)[:300], "push_s": time.time() - t0, "trainer_logprobs": trainer_logprobs()})
log(f"v1 pushed in {time.time() - t0:.1f}s")
wait_for("go2")
adam = types.AdamParams(learning_rate=a.lr, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)
metrics = []
for i in range(a.steps):
    fb = tc.forward_backward([datum], loss_fn="cross_entropy").result()
    op = tc.optim_step(adam).result()
    metrics.append({"fb": dict(fb.metrics or {}), "optim": dict(op.metrics or {})})
    log(f"step {i}: {metrics[-1]}")
lp = trainer_logprobs()
t0 = time.time()
s2 = tc.save_weights_for_sampler(name="v2").result()
put("v2.json", {"sampler": str(s2)[:300], "push_s": time.time() - t0, "trainer_logprobs": lp, "metrics": metrics})
log(f"v2 pushed in {time.time() - t0:.1f}s")
wait_for("done")
log("done")
