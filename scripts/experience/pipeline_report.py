"""Pipeline instrumentation report (docs/agents/EXPERIENCE_AND_CREDIT.md §3.9) for a run on the experience path
(E2; E3 arm B logs the same; arm A's frontend gives the Trainer-side rows).

    python scripts/experience/pipeline_report.py --trainer-dir <runs>/trainer-X [--store DIR --run RUN]
        [--rollout-dir <runs>/rollout-X] [--out report.json]

Rows:
  service   experiments finished per hour; finished -> ready, ready -> claimed (p50/p90/max); ready-queue length over
            time; claims and re-claims                                          (store: src/experience/metrics.py)
  frontend  claim round trip; claims per round trip (claim_many); staleness histogram of segments; fraction of
            segments dropped as stale; zero-advantage action-token share        (<platoon log>/experience_pipeline.jsonl)
  Trainer   busy fraction per step = (actor_train_time + kl_ref time) / wall between optimizer steps
                                                                                (<trainer>/backend/tinker/perf.jsonl)
  push      weight-push pause per step on the lent engines (Timer update_weights start/end)
                                                                                (<trainer>/backend/logs/gateway.head.log)
            agent call latency during pushes vs outside them                    (trial ATIF steps: ts, latency_s)
"""
import argparse
import collections
import glob
import json
import re
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def q(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {"n": 0}
    p = lambda f: xs[min(len(xs) - 1, int(f * (len(xs) - 1) + 0.5))]
    return {"n": len(xs), "p50": round(p(0.5), 4), "p90": round(p(0.9), 4), "max": round(xs[-1], 4),
            "mean": round(sum(xs) / len(xs), 4)}


def frontend_rows(trainer_dir: Path) -> dict:
    files = glob.glob(str(trainer_dir / "backend" / "platoon" / "**" / "experience_pipeline.jsonl"), recursive=True)
    recs = [json.loads(l) for f in files for l in open(f) if l.strip()]
    if not recs:
        return {"groups": 0}
    st = [s for r in recs for s in (r.get("staleness") or []) if s is not None]
    segs = sum(r.get("segments") or 0 for r in recs)
    stale = sum((r.get("dropped") or {}).get("stale", 0) for r in recs)
    act = sum(r.get("action_tokens") or 0 for r in recs)
    zero = sum(r.get("zero_adv_tokens") or 0 for r in recs)
    by_kind = collections.Counter(r.get("kind") for r in recs)
    return {"groups": len(recs), "by_kind": dict(by_kind), "claim_rtt_s": q([r.get("claim_rtt_s") for r in recs]),
            "claims_per_round_trip": q([r.get("claim_batch") for r in recs]),
            "staleness_hist": dict(sorted(collections.Counter(st).items())),
            "segments": segs, "stale_dropped": stale, "stale_dropped_frac": stale / segs if segs else 0.0,
            "action_tokens": act, "zero_adv_token_frac": zero / act if act else 0.0,
            "finished_to_claimed_s": q([(r["taken_at"] - r["finished_at"]) for r in recs
                                        if r.get("taken_at") and r.get("finished_at")])}


def trainer_rows(trainer_dir: Path) -> dict:
    f = trainer_dir / "backend" / "tinker" / "perf.jsonl"
    if not f.exists():
        return {}
    rows = [json.loads(l) for l in open(f) if l.strip()]
    out = []
    for prev, cur in zip(rows, rows[1:]):
        wall = cur["time"] - prev["time"]
        busy = cur.get("actor_train_time", 0) + cur.get("kl_ref/time_s", 0)
        out.append({"update": cur.get("num_updates"), "wall_s": round(wall, 1), "busy_s": round(busy, 1),
                    "busy_frac": round(busy / wall, 3) if wall > 0 else None, "datums": cur.get("num_datums"),
                    "tokens": cur.get("num_tokens")})
    return {"steps": out, "busy_frac": q([r["busy_frac"] for r in out])}


TS = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) [^\]]*\] timer\.py:\d+ - Timer update_weights (start|end)")


def push_windows(trainer_dir: Path) -> list[tuple[float, float]]:
    f = trainer_dir / "backend" / "logs" / "gateway.head.log"
    if not f.exists():
        return []
    wins, start = [], None
    for line in open(f, errors="replace"):
        m = TS.search(line)
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").timestamp()
        if m.group(2) == "start":
            start = t
        elif start is not None:
            wins.append((start, t))
            start = None
    return wins


def call_latencies(rollout_dir: Path) -> list[tuple[float, float]]:
    """(start, latency) of every captured agent call of the run's trials (ATIF: ts = completion, latency_s)."""
    out = []
    for f in glob.glob(str(rollout_dir / "trials" / "*" / "*" / "agent" / "trajectories" / "*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        for st in d.get("steps") or []:
            ex = ((st.get("metrics") or {}).get("extra") or {})
            if ex.get("ts") and ex.get("latency_s") is not None:
                out.append((ex["ts"] - ex["latency_s"], ex["latency_s"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trainer-dir", required=True)
    ap.add_argument("--rollout-dir", default="")
    ap.add_argument("--store", default="")
    ap.add_argument("--run", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    td = Path(a.trainer_dir)
    rep: dict = {"trainer_dir": str(td)}
    if a.store and a.run:
        from src.experience.metrics import run_metrics
        from src.experience.store import Store

        s = Store(a.store)  # the service must be stopped (one writer) -- or read service /v1/runs/<run>/metrics
        m = run_metrics(s, a.run)
        s.close()
        m["queue_len"] = q([x["ready"] for x in m.pop("queue")])
        rep["service"] = m
    rep["frontend"] = frontend_rows(td)
    rep["trainer"] = trainer_rows(td)
    wins = push_windows(td)
    rep["push"] = {"n": len(wins), "pause_s": q([b - a_ for a_, b in wins])}
    if a.rollout_dir and wins:
        lat = call_latencies(Path(a.rollout_dir))
        inside = [l for s, l in lat if any(a_ <= s <= b for a_, b in wins)]
        rep["push"]["call_latency_during_push_s"] = q(inside)
        rep["push"]["call_latency_otherwise_s"] = q([l for s, l in lat if not any(a_ <= s <= b for a_, b in wins)])
    txt = json.dumps(rep, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
