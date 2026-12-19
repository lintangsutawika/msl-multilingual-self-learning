"""Compare two parity_spool.py outputs (old = main's spool_rollout, new = lab_credit + SpoolWorkflow).

    python parity_cmp.py OLD.json NEW.json
    python parity_cmp.py --est EST.json      (E1: parity_est.py's platoon credit estimator vs today's lab_credit)

Everything must be equal except the rewards / advantages of saturated tasks (the old trainer ranked them against its
own runs; the verifier's reward is the leaderboard percentile, and they are no longer trained). Prints the counts.
"""
import json, re, sys


def est_report(path: str) -> None:
    """E1 verdict: pass `claim` (taken where today froze A) must equal today on every experience and every trained
    token; pass `ready` (taken at first readiness) is reported, with the reasons of its differences."""
    E = json.load(open(path))
    ok = True
    print(f"config {E['config']}  ({E.get('secs')} s)")
    print(f"{'pass':6} {'groups':>7} {'A equal':>8} {'A diff':>7} {'failed':>6} {'rows cmp':>9} {'rows eq':>8} "
          f"{'rows diff':>9} {'tokens cmp':>11} {'tokens eq':>11} {'ready only':>10}")
    for p, s in E["passes"].items():
        diff_rows = s.get("rows_adv_diff", 0) + s.get("rows_mask_diff", 0)
        print(f"{p:6} {s.get('groups', 0):>7} {s.get('A_equal', 0):>8} {s.get('A_diff', 0):>7} {s.get('failed', 0):>6} "
              f"{s.get('rows_compared', 0):>9} {s.get('rows_equal', 0):>8} {diff_rows:>9} "
              f"{s.get('tokens_compared', 0):>11} {s.get('tokens_equal', 0):>11} "
              f"{s.get('ready_never_claimed_today', 0):>10}")
        print("       cases: " + ", ".join(f"{k[5:]} {v}" for k, v in s.items() if k.startswith("case:"))
              + f"; trained rows today {s.get('trained_rows_today')}; frontier conflicts {s.get('frontier_conflicts')}")
        if p == "claim":
            ok &= (s.get("A_diff", 0) == 0 and diff_rows == 0 and s.get("failed", 0) == 0
                   and s.get("rows_compared", 0) == s.get("trained_rows_today"))
    rc = E.get("ready_vs_claim")
    if rc:
        print(f"ready vs claim: {rc['held']}")
        for k, v in sorted(rc["diff_reasons"].items(), key=lambda kv: -kv[1]):
            print(f"   {v:6}  {k}")
        for x in rc["examples"]:
            print("   ", json.dumps(x))
    for x in E.get("claim_mismatch_examples") or []:
        print("   claim mismatch:", json.dumps(x)[:400])
    print("E1 PARITY OK (claim pass equal on every experience and token)" if ok else "E1 PARITY MISMATCH")


if sys.argv[1] == "--est":
    est_report(sys.argv[2])
    sys.exit(0)

A, B = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
sat = set(A.get("saturated") or {})
seed = {k for k, v in (A.get("saturated") or {}).items() if v == "seed"}
task = lambda trial: (trial or "").split("__")[0]
ok = True
tot = {"polls": 0, "ready": 0, "ready_adv_equal": 0, "ready_adv_diff_sat": 0, "ready_adv_diff_other": 0,
       "batch": 0, "batch_equal": 0, "batch_diff_sat_reward_only": 0, "batch_diff_other": 0, "stale_equal": 0,
       "lines_equal_nonsat": 0, "lines_diff_nonsat": 0, "lines_diff_sat": 0, "datums": 0, "datum_errors": 0,
       "datum_tokens": 0, "max_abs_adv_diff_nonsat": 0.0}
other_examples = []
for pa, pb in zip(A["polls"], B["polls"]):
    tot["polls"] += 1
    ra, rb = pa["ready"], pb["ready"]
    if [r[:4] for r in ra] != [r[:4] for r in rb]:
        ok = False
        other_examples.append(f"step {pa['step']}: ready segments differ ({len(ra)} vs {len(rb)})")
        continue
    tot["ready"] += len(ra)
    for x, y in zip(ra, rb):
        if x[4] == y[4]:
            tot["ready_adv_equal"] += 1
        elif task(x[0]) in sat:
            tot["ready_adv_diff_sat"] += 1
        else:
            tot["ready_adv_diff_other"] += 1
            tot["max_abs_adv_diff_nonsat"] = max(tot["max_abs_adv_diff_nonsat"], abs(float(x[4]) - float(y[4])))
            if len(other_examples) < 10:
                other_examples.append(f"step {pa['step']} {x[0]} {x[1]}: A {x[4]} vs {y[4]}")
    tot["stale_equal"] += pa["stale"] == pb["stale"]
    ok &= pa["stale"] == pb["stale"]
    if (pa["batch"] is None) != (pb["batch"] is None):
        ok = False
        other_examples.append(f"step {pa['step']}: batch formed in one path only")
        continue
    for x, y in zip(pa["batch"] or [], pb["batch"] or []):
        tot["batch"] += 1
        if x == y:
            tot["batch_equal"] += 1
        elif x[:8] == y[:8] and x[9:] == y[9:] and task(x[0]) in sat:
            tot["batch_diff_sat_reward_only"] += 1
        else:
            tot["batch_diff_other"] += 1
            if len(other_examples) < 10:
                other_examples.append(f"step {pa['step']} sample {x[1]}: {x} vs {y}")
    la = {l.split("] ", 1)[-1].split("  [cases")[0] for l in pa["lines"]}
    lb = {l.split("] ", 1)[-1].split("  [cases")[0] for l in pb["lines"]}
    for l in la ^ lb:
        m = re.search(r"accum (?:exp|sel) (\S+)", l) or re.search(r"accum (\S+):", l)
        t = task(m.group(1)) if m else ""
        if t in sat:
            tot["lines_diff_sat"] += 1
        else:
            tot["lines_diff_nonsat"] += 1
            if len(other_examples) < 10:
                other_examples.append(f"step {pa['step']} line only in {'old' if l in la else 'new'}: {l[:300]}")
    tot["lines_equal_nonsat"] += sum(1 for l in la & lb)
    d = pb.get("datums")
    if d:
        tot["datums"] += d["n"]; tot["datum_errors"] += d["n_errors"]; tot["datum_tokens"] += d["tokens"]
        if d["n_errors"]:
            other_examples += d["errors"][:3]
fa, fb = A["fixed"], B["fixed"]
fix_sat = sum(1 for k in fa if fa[k] != fb.get(k) and task(k) in sat)
fix_other = [k for k in fa if fa[k] != fb.get(k) and task(k) not in sat]
ok &= tot["ready_adv_diff_other"] == 0 and tot["batch_diff_other"] == 0 and tot["lines_diff_nonsat"] == 0
ok &= tot["datum_errors"] == 0 and not fix_other and set(fa) == set(fb) and A["consumed"] == B["consumed"]
print(json.dumps(tot, indent=1))
print(f"saturated tasks (old trainer): {len(sat)} ({len(seed)} seed, {len(sat - seed)} found online: "
      f"{sorted(sat - seed)})")
print(f"frozen advantages: {len(fa)} old / {len(fb)} new; differ on saturated tasks {fix_sat}, others {len(fix_other)}")
print(f"consumed: {len(A['consumed'])} old / {len(B['consumed'])} new, equal={A['consumed'] == B['consumed']}")
for e in other_examples[:15]:
    print("  ", e)
print("PARITY OK (only saturated tasks differ)" if ok else "PARITY MISMATCH")
