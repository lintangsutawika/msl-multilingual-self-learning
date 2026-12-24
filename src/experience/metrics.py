"""Service-side pipeline metrics (docs/agents/EXPERIENCE_AND_CREDIT.md §3.9): experiments finished per hour, finished
-> ready and ready -> claimed latencies, and the ready-queue length over time (sampled by the service every
QUEUE_SAMPLE_S into queue_samples). The frontend's side (claim round trip, staleness, stale drops, zero-advantage
tokens) is in <log_path>/experience_pipeline.jsonl; the Trainer's (busy fraction, weight-push pauses) in its logs
(scripts/experience/pipeline_report.py joins them)."""
from __future__ import annotations

import time

QUEUE_SAMPLE_S = 60.0


def _q(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    xs = sorted(xs)
    pick = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]
    return {"n": len(xs), "p50": pick(0.5), "p90": pick(0.9), "max": xs[-1], "mean": sum(xs) / len(xs)}


def ensure_table(store) -> None:
    with store.lock:
        store.db.execute("CREATE TABLE IF NOT EXISTS queue_samples (run TEXT, consumer TEXT, at REAL, ready INTEGER, "
                         "claimed_live INTEGER, policy_version INTEGER)")


def sample_queue(store, run: str, now: float | None = None) -> list[tuple]:
    """One sample per consumer that has claimed anything (else 'platoon'): ready-queue length and live leases."""
    ensure_table(store)
    now = time.time() if now is None else now
    with store.lock:
        pv = store.run_view(run)["policy_version"]
        consumers = [c for (c,) in store.db.execute("SELECT DISTINCT consumer FROM claims WHERE run=?", (run,))] or ["platoon"]
        rows = []
        for c in consumers:
            ready = len(store.ready(run, c, policy_version=pv, now=now))
            live = store.db.execute("SELECT COUNT(*) FROM claims WHERE run=? AND consumer=? AND status='claimed' AND "
                                    "lease_until>?", (run, c, now)).fetchone()[0]
            rows.append((run, c, now, ready, live, pv))
        with store._tx() as db:
            db.executemany("INSERT INTO queue_samples VALUES (?,?,?,?,?,?)", rows)
    return rows


def run_metrics(store, run: str) -> dict:
    ensure_table(store)
    db = store.db
    fin = [f for (f,) in db.execute("SELECT finished_at FROM experiences WHERE run=? AND finished_at IS NOT NULL", (run,))]
    per_hour: dict[int, int] = {}
    for f in fin:
        per_hour[int(f // 3600)] = per_hour.get(int(f // 3600), 0) + 1
    by_status = dict(db.execute("SELECT outcome_status, COUNT(*) FROM experiences WHERE run=? GROUP BY outcome_status",
                                (run,)).fetchall())
    f2r = [r - f for f, r in db.execute("SELECT finished_at, ready_at FROM experiences WHERE run=? AND ready_at IS NOT "
                                        "NULL AND finished_at IS NOT NULL", (run,))]
    r2c = [t - r for r, t in db.execute("SELECT e.ready_at, c.taken_at FROM claims c JOIN experiences e ON e.run=c.run "
                                        "AND e.exp=c.exp WHERE c.run=? AND e.ready_at IS NOT NULL", (run,))]
    claims = dict(db.execute("SELECT status, COUNT(*) FROM claims WHERE run=? GROUP BY status", (run,)).fetchall())
    reclaimed = db.execute("SELECT COUNT(*) FROM claims WHERE run=? AND n_claims>1", (run,)).fetchone()[0]
    queue = [dict(zip(("consumer", "at", "ready", "claimed_live", "policy_version"), r)) for r in db.execute(
        "SELECT consumer, at, ready, claimed_live, policy_version FROM queue_samples WHERE run=? ORDER BY at", (run,))]
    return {"run": run, "policy_version": store.run_view(run)["policy_version"], "experiences_by_status": by_status,
            "finished_per_hour": [{"hour": h * 3600, "n": n} for h, n in sorted(per_hour.items())],
            "finished_to_ready_s": _q(f2r), "ready_to_claimed_s": _q(r2c), "claims": claims,
            "reclaimed": reclaimed, "queue": queue, **({"groups": group_metrics(store, run)}
                                                       if store._has_groups(run) else {})}


def group_metrics(store, run: str) -> dict:
    """Task groups (src/experience/groups.py): group fill time (open -> close), group size at close (trainable
    finished members kept), the start-time spread within a group, close reasons, dropped groups, and the stragglers
    cancelled per task."""
    store.tick_groups(run)
    db = store.db
    rows = db.execute("SELECT grp, task, state, opened_at, closed_at, reason, kept FROM groups WHERE run=?",
                      (run,)).fetchall()
    closed = [r for r in rows if r[2] != "open"]
    spread = []
    for (grp,) in db.execute("SELECT grp FROM groups WHERE run=?", (run,)).fetchall():
        st = [t for (t,) in db.execute("SELECT launched_at FROM group_members WHERE run=? AND grp=? AND state!='skipped' "
                                       "AND launched_at IS NOT NULL", (run, grp)).fetchall()]
        if len(st) > 1:
            spread.append(max(st) - min(st))
    strag: dict[str, int] = {}
    for task, n in db.execute("SELECT g.task, COUNT(*) FROM group_members m JOIN groups g ON g.run=m.run AND "
                              "g.grp=m.grp WHERE m.run=? AND m.state IN ('straggler','cancelled') GROUP BY g.task",
                              (run,)).fetchall():
        strag[task] = n
    reasons: dict[str, int] = {}
    for r in closed:
        reasons[r[5]] = reasons.get(r[5], 0) + 1
    sizes: dict[int, int] = {}
    for r in closed:
        if r[2] == "closed":
            sizes[r[6]] = sizes.get(r[6], 0) + 1
    return {"n": len(rows), "open": len(rows) - len(closed), "closed": sum(r[2] == "closed" for r in closed),
            "dropped": sum(r[2] == "dropped" for r in closed),
            "fill_s": _q([r[4] - r[3] for r in closed]), "size_at_close": {str(k): v for k, v in sorted(sizes.items())},
            "start_spread_s": _q(spread), "close_reasons": reasons,
            "stragglers_cancelled": sum(strag.values()), "stragglers_by_task": strag}
