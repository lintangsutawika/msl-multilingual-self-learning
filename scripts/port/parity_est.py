"""E1 parity: the lab credit as a platoon credit estimator (src/lab_credit/estimator.py) vs today's lab_credit, replayed
on a finished rollout run (read only; docs/agents/EXPERIENCE_AND_CREDIT.md §4.4).

    python parity_est.py --repo R --run RUNDIR --today TODAY.json --out OUT.json --config accum1|labsel
        [--passes claim,ready]

TODAY.json is parity_spool.py --new --datums tinker's output at the same polls (today's path: LabCredit + SpoolQueue
claims; each claimed segment's datum digest with the sha of its per-token advantages). It runs as a separate job (each
path alone holds ~150 GB at accum1's end).

Per pass, one LabCreditEstimator over a LabRunSource (the run's files through LabCredit, i.e. SpoolScan / TrialScan)
whose clock is the poll time. An experience is TAKEN, as one group, at
    claim   the poll at which today's path claimed its first segment (today froze A there)  -> expected: equal, always
    ready   the poll at which today's ready list first held it (= the lab_peers ready policy's first "ready": peers
            decided, a fresh segment)                                                       -> differs only where
            peers that finished between ready and claim change A (today's backlog held it)
Group = the experience's trainable segments (aligned, <= SPOOL_MAX_TOKENS) as platoon datums (segment_data, platoon's
trajectory_to_data), member_rollout / CreditGroup as GroupRolloutWorkflow builds them, assign_credit + settle (platoon's
runtime). Every row today trained is compared token for token: sha of the mask and of the per-token advantages vs
today's datum. Experiences ready but never claimed by today are credited with their rows left out (no comparison).
"""
import argparse, asyncio, hashlib, json, shutil, sys, tempfile, time
from collections import Counter
from datetime import datetime
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--today", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--config", default="accum1", choices=["accum1", "labsel"])
ap.add_argument("--passes", default="claim,ready")
ap.add_argument("--examples", type=int, default=12)
ap.add_argument("--run-config", default="", help="build the estimator options from this run config (credit.options)")
a = ap.parse_args()

run = Path(a.run)
tmp = Path(tempfile.mkdtemp(prefix="parity_est_"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from parity_env import apply_env, parity_env  # noqa: E402

env = parity_env(a.config, run, tmp, new=True)
apply_env(env)
sys.path.insert(0, a.repo)
from src.lab_credit import LabConfig, LabCredit  # noqa: E402
from src.lab_credit.estimator import LabCreditEstimator, options_from_labconfig  # noqa: E402
from src.lab_credit.harness import collection_result, credit, credit_group, trainable_segments  # noqa: E402
from src.lab_credit.peers import LabRunSource  # noqa: E402
from src.platoon_spool.workflow import datum_to_dict  # noqa: E402
from platoon.train.credit.api import ScoringFailed  # noqa: E402


def sha(x) -> str:
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()[:20]


T = json.load(open(a.today))
assert T.get("new") and T.get("datums") == "tinker" and T.get("config") == a.config, "TODAY.json: wrong replay"
polls = [(p["step"], datetime.fromisoformat(p["now"].strip()).timestamp(), p["now"]) for p in T["polls"]]
claim_poll, ready_poll, seg_trial, today_seg = {}, {}, {}, {}
for i, p in enumerate(T["polls"]):
    for r in p["ready"]:
        ready_poll.setdefault(r[0], i)
    for b in p["batch"] or []:
        claim_poll.setdefault(b[0], i)
        seg_trial[b[1]] = b[0]
    for d in (p.get("datums") or {}).get("digest", []):
        if len(d) < 8:
            sys.exit("TODAY.json has no per-token advantage digests (rerun parity_spool.py from this branch)")
        today_seg[d[0]] = {"mask": d[3], "adv": d[7], "a": d[5]}
today_fixed = T["fixed"]
passes = [x for x in a.passes.split(",") if x]
takes = {"claim": claim_poll, "ready": ready_poll}

cfg = LabConfig.from_env()
quiet = lambda m: None
lab = LabCredit(cfg, log=quiet)
opts = options_from_labconfig(cfg, assign_timeout_s=None)
if a.run_config:  # the experience path's options: credit.options of a run config, with this replay's paths
    import dataclasses
    from src.experience import runconfig as RCF
    from src.lab_credit.estimator import LabCreditOptions
    o = dict(RCF.load(a.run_config)["credit"]["options"])
    o.update(score_keys_dir=opts.score_keys_dir, tasks_dir=opts.tasks_dir, directions_file=opts.directions_file,
             reward_backfill=opts.reward_backfill, assign_timeout_s=None, max_staleness=opts.max_staleness)
    from_cfg = LabCreditOptions(**o)
    if dataclasses.replace(from_cfg, source=opts.source, source_options=opts.source_options) != opts:
        raise SystemExit(f"run config {a.run_config}: credit options differ from this replay's environment:\n"
                         f"{from_cfg}\nvs\n{opts}")
    opts = from_cfg
    print(f"options from run config {a.run_config} (equal to the environment's)", flush=True)  # a replay: the source s first view of 16k trials takes minutes
src = {p: LabRunSource(lab) for p in passes}
est = {p: LabCreditEstimator(None, opts, source=src[p]) for p in passes}
by_poll = {p: {} for p in passes}
for p in passes:
    for trial, i in sorted(takes[p].items(), key=lambda kv: kv[1]):
        by_poll[p].setdefault(i, []).append(trial)
for p in passes:  # first-appearance order within a poll (oldest first, as the ready list)
    order = {}
    for i, pp in enumerate(T["polls"]):
        for r in (pp["ready"] if p == "ready" else (pp["batch"] or [])):
            order.setdefault(r[0], len(order))
    for i in by_poll[p]:
        by_poll[p][i].sort(key=lambda t: order[t])

print(f"repo {a.repo} config {a.config} run {run}; {len(claim_poll)} claimed / {len(ready_poll)} ready experiences; "
      f"{len(today_seg)} trained rows; options {opts}", flush=True)
loop = asyncio.new_event_loop()
res = {"config": a.config, "options": opts.__dict__, "passes": {}}
per = {p: {} for p in passes}
t_all = time.time()
for i, (step, now, iso) in enumerate(polls):
    t0 = time.time()
    n = Counter()
    for p in passes:
        src[p].set_clock(now)
        for trial in by_poll[p].get(i, []):
            claimed = trial in claim_poll
            calls = lab.scan.calls(trial) if claimed else None
            segs = trainable_segments(calls, cfg) if calls else []
            task = lab.competition(trial)
            result = collection_result(segs, cfg, step, task, trial)
            group = credit_group(trial, task, result)
            c = loop.run_until_complete(credit(est[p], group))
            rec = {"poll": i, "now": now, "rows": len(segs)}
            if isinstance(c, ScoringFailed):
                rec["failed"] = str(c)
                n[f"{p}_failed"] += 1
            else:
                A, case = est[p]._frozen[trial]
                rec.update(A=repr(A), case=case, today=today_fixed.get(trial))
                cmp = Counter()
                for smp, seg in zip(c.samples, segs):
                    t = today_seg.get(seg[0]["id"])
                    if t is None:
                        cmp["rows_not_trained_today"] += 1
                        continue
                    li = datum_to_dict(smp.datum)["loss_fn_inputs"]
                    cmp["rows_compared"] += 1
                    cmp["tokens_compared"] += int(sum(li["mask"]))
                    if sha(li["mask"]) != t["mask"]:
                        cmp["rows_mask_diff"] += 1
                    elif sha(li["advantages"]) == t["adv"]:
                        cmp["rows_equal"] += 1
                        cmp["tokens_equal"] += int(sum(li["mask"]))
                    else:
                        cmp["rows_adv_diff"] += 1
                rec.update(cmp)
                n[p] += 1
            per[p][trial] = rec
    print(f"poll {i} step {step} {iso}: {round(time.time() - t0, 1)}s credited {dict(n)}", flush=True)
loop.close()

audit = {p: {r["exp_id"]: r for r in src[p].log} for p in passes}
for p in passes:
    s = Counter()
    trained_rows = 0
    for trial, rec in per[p].items():
        s["groups"] += 1
        if "failed" in rec:
            s["failed"] += 1
            continue
        s[f"case:{rec['case']}"] += 1
        for k in ("rows_compared", "rows_equal", "rows_adv_diff", "rows_mask_diff", "rows_not_trained_today",
                  "tokens_compared", "tokens_equal"):
            s[k] += rec.get(k, 0)
        if trial not in claim_poll:
            s["ready_never_claimed_today"] += 1
        elif rec["A"] == rec["today"]:
            s["A_equal"] += 1
        else:
            s["A_diff"] += 1
    s["trained_rows_today"] = len(today_seg)
    s["frontier"] = "estimator-side (each experiment own snapshot)"
    res["passes"][p] = dict(sorted(s.items()))

# Explain the ready-pass differences: what changed between first readiness and today's first claim.
if "ready" in passes:
    why, ex, held = Counter(), [], Counter()
    for trial, rec in per["ready"].items():
        if trial not in claim_poll or "failed" in rec:
            continue
        gap = claim_poll[trial] - ready_poll[trial]
        held["same_poll" if gap == 0 else "held_by_backlog"] += 1
        if rec["A"] == rec["today"]:
            if gap:
                held["held_A_unchanged"] += 1
            continue
        ar = audit["ready"].get(trial, {})
        ac = audit["claim"].get(trial, {}) if "claim" in passes else {}
        pr, pc = set(ar.get("peers", [])), set(ac.get("peers", []))
        kind = f"{ar.get('case')}->{ac.get('case')}"
        kind += ": peers added" if pc > pr else (": peer set changed" if pr != pc else ": same peers")
        why[kind] += 1
        if len(ex) < a.examples:
            ex.append({"trial": trial, "task": ar.get("task"), "t": ar.get("t"), "R": ar.get("R"),
                       "ready_poll": ready_poll[trial], "claim_poll": claim_poll[trial],
                       "held_s": round(polls[claim_poll[trial]][1] - polls[ready_poll[trial]][1]),
                       "A_ready": rec["A"], "A_today": rec["today"], "case_ready": ar.get("case"),
                       "case_claim": ac.get("case"), "n_peers_ready": len(pr), "n_peers_claim": len(pc),
                       "peers_added": sorted(pc - pr)[:8], "peers_dropped": sorted(pr - pc)[:8]})
    res["ready_vs_claim"] = {"held": dict(held), "diff_reasons": dict(why), "examples": ex}
if "claim" in passes:
    res["claim_mismatch_examples"] = [{"trial": t, **r} for t, r in per["claim"].items()
                                      if "failed" in r or r.get("A") != r.get("today") or r.get("rows_adv_diff")
                                      or r.get("rows_mask_diff")][: a.examples]
res["per_experiment"] = {p: per[p] for p in passes}
res["secs"] = round(time.time() - t_all)
json.dump(res, open(a.out, "w"))
print(json.dumps({k: v for k, v in res.items() if k not in ("per_experiment",)}, indent=1), flush=True)
shutil.rmtree(tmp, ignore_errors=True)
