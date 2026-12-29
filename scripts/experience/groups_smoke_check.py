"""Check a task-groups smoke (scripts/port/run_groups_smoke.sh) from its experience store (read on a copy: the live
store is the service's, opened with an exclusive lock) and its record store / pipeline log.

    python scripts/experience/groups_smoke_check.py --store <store dir> --run rollout-<NAME> --records <rollout>/records \
        [--pipeline <...>/experience_pipeline.jsonl]

PASS needs: >= 2 closed groups, >= 1 claimed whole; members carry wave / slot / visit, and waves >= 1 exist (slots run
on within their visit); >= 1 straggler cancelled whose records are not in the record store and which was never claimed
nor anyone's peer; >= 1 credit-log record of a group case, none with the episode in its own baseline (leave-one-out);
with --pipeline, >= 1 line of kind group."""
import argparse
import json
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--pipeline", default="")
    a = ap.parse_args(argv)
    tmp = Path(tempfile.mkdtemp(prefix="grpcheck-"))
    for f in Path(a.store).glob("experience.sqlite*"):
        shutil.copy(f, tmp / f.name)
    db = sqlite3.connect(str(tmp / "experience.sqlite"))
    ok, out = True, []

    def check(cond, what):
        nonlocal ok
        ok &= bool(cond)
        out.append(f"{'ok  ' if cond else 'FAIL'} {what}")

    groups = db.execute("SELECT grp, task, state, opened_at, closed_at, reason, kept FROM groups WHERE run=?",
                        (a.run,)).fetchall()
    closed = [g for g in groups if g[2] == "closed"]
    check(len(closed) >= 2, f"groups: {len(groups)} registered, {len(closed)} closed, "
                            f"{sum(g[2] == 'dropped' for g in groups)} dropped")
    mem = db.execute("SELECT grp, exp, wave, slot, visit, state FROM group_members WHERE run=?", (a.run,)).fetchall()
    check(all(m[2] is not None and m[3] is not None and m[4] is not None for m in mem),
          f"{len(mem)} members, every one with wave / slot / visit; waves seen {sorted({m[2] for m in mem})}")
    check(any((m[2] or 0) >= 1 for m in mem), "slots ran more than one wave within their visit")
    claimed = {x for (x,) in db.execute("SELECT exp FROM claims WHERE run=?", (a.run,))}
    first = [g for g in closed if any(m[1] in claimed for m in mem if m[0] == g[0])]
    check(len(first) >= 1, f"{len(first)} closed group(s) claimed by the trainer")
    strag = [m for m in mem if m[5] in ("straggler", "cancelled")]
    cancelled = [m for m in mem if m[5] == "cancelled"]
    check(len(cancelled) >= 1, f"stragglers: {len(strag)} ({len(cancelled)} cancelled and acknowledged)")
    in_record = []
    for m in strag:
        task = m[1].split("__")[0]
        for r in Path(a.records, task).glob("*/record.json"):
            try:
                if json.loads(r.read_text()).get("trial") == m[1]:
                    in_record.append(m[1])
            except Exception:
                pass
    check(not in_record, f"no straggler record in the lab record store ({in_record or 'none'})")
    check(not {m[1] for m in strag} & claimed, "no straggler was claimed")
    recs = [json.loads(r) for (r,) in db.execute("SELECT rec FROM credit_log WHERE run=?", (a.run,))]
    grp = [r for r in recs if str(r.get("case", "")).startswith("group")]
    check(all(r.get("exp_id") not in (r.get("peers") or []) for r in grp), "leave-one-out: no episode in its own baseline")
    check(len(grp) >= 1, f"credit log: {len(recs)} records, {len(grp)} group cases; baseline members "
                         f"{sorted({len(r.get('group_members') or []) for r in grp})}, "
                         f"{sum(len(r.get('group_members') or []) >= 2 for r in grp)} with >= 2 group members")
    peers = {p for r in recs for p in (r.get("peers") or [])}
    check(not {m[1] for m in strag} & peers, "no straggler is any credited episode's peer")
    if a.pipeline:
        lines = [json.loads(x) for x in Path(a.pipeline).read_text().splitlines() if x.strip()]
        gl = [x for x in lines if x.get("kind") == "group"]
        check(len(gl) >= 1, f"pipeline: {len(gl)} group line(s); members {[len(x['members']) for x in gl][:8]}, fill s "
                            f"{[round(x['group_fill_s'] or 0) for x in gl][:8]}, start spread s "
                            f"{[round(x['group_start_spread_s'] or 0) for x in gl][:8]}")
    print("\n".join(out))
    print("PASS" if ok else "FAIL")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
