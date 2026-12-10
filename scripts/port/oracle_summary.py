"""Per-task table of an oracle-suite run: python3 scripts/port/oracle_summary.py <run dir> [--tsv]"""
import glob, json, os, sys
run = sys.argv[1]
times = {}
for l in open(f"{run}/times.tsv") if os.path.exists(f"{run}/times.tsv") else []:
    tier, n, rc, s = l.rstrip("\n").split("\t"); times[n] = (tier, rc, int(s))
rows = []
for n, (tier, rc, secs) in sorted(times.items(), key=lambda x: (["low", "medium", "high"].index(x[1][0]), x[0])):
    trials = [d for d in glob.glob(f"{run}/jobs/oracle-{n}/*/") if os.path.exists(d + "result.json")]
    r = json.load(open(trials[0] + "result.json")) if trials else {}
    g = {}
    if trials and os.path.exists(trials[0] + "verifier/grade.json"):
        g = json.load(open(trials[0] + "verifier/grade.json"))
    exc = (r.get("exception_info") or {})
    err = (exc.get("exception_type", "") + ": " + exc.get("exception_message", "")[:160]) if exc else ""
    if not trials:
        err = err or f"no trial result (harbor rc={rc})"
    if g.get("error") and not err:
        err = "grade: " + g["error"].strip().splitlines()[-1][:160] if g["error"].strip() else "grade error"
    # oracle step: solve.sh output
    olog = (glob.glob(trials[0] + "agent/oracle.txt") or glob.glob(trials[0] + "agent/*.txt")) if trials else []
    otxt = open(olog[0], errors="replace").read() if olog else ""
    oracle_ok = ("oracle: submitted" in otxt) if otxt else None
    vfail = "validate failed" in otxt
    vs = None
    vf = trials[0] + "verifier/validation_scores.jsonl" if trials else ""
    if vf and os.path.exists(vf):
        ls = [json.loads(x) for x in open(vf) if x.strip()]
        vs = ls[-1]["submission_score"] if ls else None
    ex = r.get("agent_execution") or {}
    rows.append(dict(tier=tier, task=n, oracle_ok=oracle_ok, validate=("fail" if vfail else vs), grade=bool(g),
                     score=g.get("score"), valid=g.get("valid_submission"), medal=g.get("medal"),
                     above_median=g.get("above_median"), val_score=g.get("val_score"), wall_s=secs, rc=rc, error=err))
if "--tsv" in sys.argv:
    keys = list(rows[0]) if rows else []
    print("\t".join(keys))
    for x in rows: print("\t".join(str(x[k]) for k in keys))
else:
    print(json.dumps(rows, indent=1))
