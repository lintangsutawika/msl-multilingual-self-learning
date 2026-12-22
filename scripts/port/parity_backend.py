"""C3 one-batch parity, the backend side (docs/port/platoon-c3.md): the frontend path's datums (SpoolWorkflow claims
with per-experiment normalization, sent as platoon sends them: side channels stripped, weights kept) through the
miles-tinker backend's Tinker API, for the same steps as the MILES run (scripts/port/parity_miles.pbs):

  step s (s = 0, 1): claims of step s (= the MILES adapter's batch of rollout s), forward (cross_entropy: per-token
  logprobs of the current weights), forward_backward(ppo 0.8/1.28; the backend adds 0.01 * low_var_kl), optim_step
  (Adam 0.9/0.98, eps 1e-8, wd 0.1, clip 1.0, lr = LR) -> grad_norm.

The weights are platoon's own (msl_experiment_norm of the patched platoon, over the step's batch).
Also probes the engines' weight-version labels around save_weights_for_sampler (the version map). Writes OUT
(json: metrics, datum digests) and OUT.npz (per datum: the trained tokens' logprobs, the rollout logprobs).
Run with the platoon venv's python, MSL repo on PYTHONPATH, after the backend is ready (backend.pbs FRONTEND_CMD).
"""
import argparse, json, os, sys, time, urllib.request
from pathlib import Path

import numpy as np
import tinker
from tinker import types

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--rollout-json", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=2)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--lr", type=float, default=2e-6)
a = ap.parse_args()

from src.platoon_spool.workflow import SpoolWorkflow  # noqa: E402
from platoon.train.step.step import msl_experiment_norm  # noqa: E402  (platoon-loss-weights.patch)

g = json.loads((Path(a.run_dir) / "gateway.json").read_text())
os.environ.setdefault("TINKER_API_KEY", "tml-local")   # the backend's single-tenant key name (as the frontend sets it)
os.environ["no_proxy"] = ",".join(x for x in (g.get("ip", ""), "127.0.0.1", os.environ.get("no_proxy", "")) if x)
run = json.loads((Path(a.run_dir) / "run.json").read_text())
ro = json.loads(Path(a.rollout_json).read_text())
key = Path(ro["api_key_file"]).read_text().strip()     # sent as a header only; never printed


def engine_versions():
    out = {}
    for e in ro["engines"]:
        req = urllib.request.Request(f"http://{e}/model_info", headers={"Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                out[e] = json.loads(r.read()).get("weight_version")
        except Exception as ex:
            out[e] = f"error {type(ex).__name__}"
    return sorted(set(map(str, out.values())))


SIDE = {"mask", "checkpoint_version", "traj_depth", "traj_start", "norm_group"}


def sendable(d):
    return types.Datum(model_input=d.model_input, loss_fn_inputs={k: v for k, v in d.loss_fn_inputs.items() if k not in SIDE})


res = {"url": g["url"], "steps": [], "versions": {"start": engine_versions()}}
print("engine versions at start", res["versions"]["start"], flush=True)
sc = tinker.ServiceClient(base_url=g["url"])
tc = sc.create_lora_training_client(base_model=run["model"]["name"], rank=32)
wf = SpoolWorkflow(persist=True, datum_form="tinker")
adam = types.AdamParams(learning_rate=a.lr, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=0.1, grad_clip_norm=1.0)
arrays = {}
try:
    s = tc.save_weights_for_sampler(name="parity-launch").result()
    res["versions"]["after_launch_push"] = engine_versions()
    res["launch_push"] = str(s)[:300]
    print("after launch push", res["versions"]["after_launch_push"], flush=True)
    for step in range(a.steps):
        wf.publish_model_binding(None, step)
        claims = [wf.claim_datum() for _ in range(a.batch)]
        claims = [c for c in claims if c is not None]
        datums = [c[2] for c in claims]
        rec = {"step": step, "n": len(datums), "tokens": sum(len(d.model_input.to_ints()) for d in datums),
               "ids": [c[0][0]["id"] for c in claims], "adv": [c[1] for c in claims]}
        ce = [types.Datum(model_input=d.model_input, loss_fn_inputs={
            "target_tokens": d.loss_fn_inputs["target_tokens"], "weights": d.loss_fn_inputs["mask"]}) for d in datums]
        t0 = time.time()
        fwd = tc.forward(ce, loss_fn="cross_entropy").result()
        rec["forward_s"] = round(time.time() - t0, 1)
        for i, (c, d, o) in enumerate(zip(claims, datums, fwd.loss_fn_outputs)):
            m = d.loss_fn_inputs["mask"].to_torch().numpy() > 0
            arrays[f"s{step}_{c[0][0]['id']}_train"] = np.asarray(o["logprobs"].tolist(), dtype=np.float32)[m]
            arrays[f"s{step}_{c[0][0]['id']}_rollout"] = d.loss_fn_inputs["logprobs"].to_torch().numpy()[m]
        t0 = time.time()
        sent = [sendable(d) for d in datums]
        msl_experiment_norm(datums, sent)            # what the patched platoon does to the step's trained batch
        fb = tc.forward_backward(sent, loss_fn="ppo",
                                 loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.28}).result()
        rec["fb_s"] = round(time.time() - t0, 1)
        op = tc.optim_step(adam).result()
        rec["fb_metrics"] = dict(fb.metrics or {})
        rec["optim_metrics"] = dict(op.metrics or {})
        fm = rec["fb_metrics"]
        rec["kl"] = fm.get("kl:sum")
        rec["pg_loss"] = fm.get("loss:sum", 0.0) - float(os.environ.get("KL_COEF", "0.01")) * (fm.get("kl:sum") or 0.0)
        rec["grad_norm"] = rec["optim_metrics"].get("grad_norm")
        rec["weights_sum"] = float(sum(d.loss_fn_inputs["weights"].to_torch().sum().item() for d in sent))
        res["steps"].append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k not in ("ids", "adv")}), flush=True)
        sv = tc.save_weights_for_sampler(name=f"parity-step{step}").result()
        res["versions"][f"after_step{step}_push"] = engine_versions()
        print(f"after step {step} push", res["versions"][f"after_step{step}_push"], flush=True)
    res["ok"] = True
except Exception as e:
    import traceback
    res.update(ok=False, error=f"{type(e).__name__}: {str(e)[:3000]}")
    traceback.print_exc()
finally:
    json.dump(res, open(a.out, "w"), indent=1)
    np.savez_compressed(a.out + ".npz", **arrays)
print("done", res.get("ok"), flush=True)
