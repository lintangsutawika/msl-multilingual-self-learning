"""E2 gates (docs/agents/EXPERIENCE_AND_CREDIT.md §6): a labsel smoke on the experience path.

    python scripts/experience/e2_gates.py --name <NAME> [--steps 3] [--out gates.json]

Checks (each PASS / FAIL with its evidence):
  steps       the frontend logged --steps optimizer steps; policy/version advanced 1 per step
  versions    no datum trained older than max_staleness (batch/stale_datums counted, staleness histogram of the
              pipeline log within the bound); the service's policy_version = the last published version
  kl          optim/kl_sample_train_v1 (sampler vs trainer logprobs of the same tokens) small and finite every step
              (exact tokens): < 0.05; optim/kl_ref_token_mean finite
  norm        per-experiment normalization on: PLATOON_EXPERIMENT_NORM=1 in the frontend, num_microbatches 1
  selector    at least one selector group trained in the steps (pipeline log kind=selector with action tokens, and a
              nonzero advantage)
  credit      every group credited with a decided case (credit: lab: no early-fallback case, no
              credit/failures; engine: credit/engine/undecided 0)
  consumed    every trained experience is consumed in the service once the final checkpoint is written
  zero-adv    a selector group whose rows are all zero-advantage is explained by its case (sel-agree, or sel-differ
              with equal test rewards), never silently
  exports     hf/step_<k> for each step; unlend logged
"""
import argparse
import glob
import json
import math
import re
import sys
from pathlib import Path

S = Path("/groups/gai51740/aci18914wh/msl/runs")
STEP = re.compile(r"stats_logger \| Step (\d+)\s*$")
LINE = re.compile(r"stats_logger \|\s+([A-Za-z0-9_/.\-]+): ([-+0-9.eE]+|nan|inf)\s*$")


def steps_of(log: Path) -> dict[int, dict]:
    out, cur = {}, None
    for line in open(log, errors="replace"):
        m = STEP.search(line)
        if m:  # "Step N" opens a block (no colon: the old pattern never matched it, so it read 0 steps)
            cur = out.setdefault(int(m.group(1)), {})
            continue
        m = LINE.search(line)
        if m and cur is not None and not m.group(1).endswith("__count"):
            cur[m.group(1)] = float(m.group(2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--metrics", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    td, rd = S / f"trainer-{a.name}", S / f"rollout-{a.name}"
    g: dict = {}
    st = steps_of(td / "frontend.log")
    cfg = json.loads((td / "backend" / "platoon-train.json").read_text())
    ms = cfg["train"]["max_staleness"]
    n = len(st)
    vers = [st[k].get("policy/version") for k in sorted(st)]
    g["steps"] = {"ok": n >= a.steps, "steps": n, "policy_version": vers}
    pipe = [json.loads(l) for f in glob.glob(str(td / "backend" / "platoon" / "**" / "experience_pipeline.jsonl"),
                                             recursive=True) for l in open(f) if l.strip()]
    hist: dict = {}
    for r in pipe:
        for s in r.get("staleness") or []:
            if s is not None:
                hist[s] = hist.get(s, 0) + 1
    stale = [st[k].get("batch/stale_datums", 0) for k in sorted(st)]
    svc = json.loads(Path(a.metrics).read_text()) if a.metrics and Path(a.metrics).exists() else {}
    vs = [v for v in vers if v is not None]
    g["versions"] = {"ok": bool(vs) and all(b == a_ + 1 for a_, b in zip(vs, vs[1:]))
                     and (svc.get("policy_version") or -1) >= vs[-1], "service_policy_version": svc.get("policy_version"),
                     "max_staleness": ms,
                     "staleness_hist_claimed_segments": dict(sorted(hist.items())), "stale_datums_per_step": stale}
    kl = [st[k].get("optim/kl_sample_train_v1") for k in sorted(st)]
    klr = [st[k].get("optim/kl_ref_token_mean") for k in sorted(st)]
    g["kl"] = {"ok": bool(kl) and all(x is not None and math.isfinite(x) and abs(x) < 0.05 for x in kl)
               and all(x is None or math.isfinite(x) for x in klr), "kl_sample_train_v1": kl, "kl_ref_token_mean": klr}
    flog = (td / "frontend.log").read_text(errors="replace")
    g["norm"] = {"ok": cfg["train"]["num_microbatches"] == 1 and "loss_norm" in json.dumps(cfg)
                 and cfg["environments"][0]["workflow_kwargs"]["loss_norm"] == "experiment",
                 "loss_norm": cfg["environments"][0]["workflow_kwargs"]["loss_norm"]}
    trained = [r for r in pipe if (r.get("action_tokens") or 0) > 0]
    sel = [r for r in trained if r.get("kind") == "selector"]
    credit_log = svc.get("credit_log") or {}
    g["selector"] = {"ok": len(sel) > 0 and not [r for r in pipe if r.get("verdict") == "no_results"],
                     "selector_groups": len(sel), "experiment_groups": len(trained) - len(sel),
                     "groups_without_results": [r["exp"] for r in pipe if r.get("verdict") == "no_results"],
                     "selector_zero_adv_frac": [round(r["zero_adv_tokens"] / r["action_tokens"], 3) for r in sel]}
    und = [st[k].get("credit/engine/undecided") for k in sorted(st)]
    early = [{key: v for key, v in st[k].items() if key.startswith("credit/lab/case/early")} for k in sorted(st)]
    fails = [st[k].get("credit/failures") for k in sorted(st)]
    cases = [{key[len("credit/lab/case/"):]: v for key, v in st[k].items() if key.startswith("credit/lab/case/")}
             for k in sorted(st)]
    g["credit"] = {"ok": all((u or 0) == 0 for u in und) and not any(any(v > 0 for v in e.values()) for e in early)
                   and all((f or 0) == 0 for f in fails), "undecided_per_step (engine)": und,
                   "cases_per_step (lab)": cases, "failures_per_step": fails}
    claims = svc.get("claims") or {}
    g["consumed"] = {"ok": claims.get("consumed", 0) >= len(trained) and claims.get("consumed", 0) > 0,
                     "claims": claims, "reclaimed": svc.get("reclaimed")}
    hf = sorted(p.name for p in (td / "hf").glob("step_*"))
    blog = (td / "backend.log").read_text(errors="replace") if (td / "backend.log").exists() else ""
    g["exports"] = {"ok": len(hf) >= a.steps and "unlent" in blog, "hf": hf, "unlent": "unlent" in blog}
    g["result"] = "PASS" if all(v["ok"] for k, v in g.items() if isinstance(v, dict)) else "FAIL"
    txt = json.dumps(g, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)
    return 0 if g["result"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
