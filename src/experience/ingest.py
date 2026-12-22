"""Ingest a finished rollout run into an experience store (replays and parity: E0, E1 of
docs/agents/EXPERIENCE_AND_CREDIT.md §6), through the same paths as live ingest: steps as the agent streams them,
outcomes as the Harbor plugin decides them (outcomes.lab_outcome).

    python -m src.experience.ingest --store DIR --run RUN --env ENV.json [--create-config CFG.json] [--limit N]

ENV.json: the lab credit layer's SPOOL_* / LAB_* settings for the run (SPOOL_SOURCE spool: the forwarder's spool and
lab_index; trials: the external agent's trajectories). Every experiment of the index (wanted by the run's filters) and
every selector of selections/ is ingested; experiences that exist are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def run_calls(lab, trial: str) -> list[dict] | None:
    """A trial's calls in ts order (the spool's or the trajectories'), [] without calls, None with a capture gap."""
    if lab.source == "trials":
        from src.lab_credit.trials import episode_files, trajectory_calls
        recs = []
        for f in episode_files(lab.cfg.trials_dir, trial):
            recs += trajectory_calls(json.loads(f.read_text()))
    else:
        from src.lab_credit.spool import read_calls
        f = lab.cfg.spool_dir / f"{trial}.jsonl"
        recs = read_calls(f) if f.is_file() else []
    if any(r.get("capture_gap") for r in recs):
        return None
    return sorted(recs, key=lambda r: r.get("ts", 0))


def ingest_steps(client, lab, trial: str) -> int:
    """The trial's calls as steps (as the agent streams them), then end. Idempotent."""
    from .outcomes import step_from_call

    have = client.experience(trial, facts=False)
    if have.get("end") is not None:
        return 0
    calls = run_calls(lab, trial)
    steps = [step_from_call(c, i) for i, c in enumerate(calls or [])]
    for i in range(have.get("n_steps", 0), len(steps), 64):
        client.add_steps(trial, steps[i:i + 64])
    client.end(trial, len(steps), ended_by="ingest", capture_gap=calls is None)
    return len(steps)


def ingest_trial(client, lab, trial: str, kind: str, index_file: Path | None = None, steps: bool = True) -> str:
    """One finished trial: its outcome (the plugin's decision) and, with steps, its calls. steps=False ingests the
    outcome only (a peer; replays add steps later with ingest_steps)."""
    from .outcomes import lab_outcome

    got = lab_outcome(lab, trial, index_file=index_file)
    if got is None:
        return "running"
    meta, outcome = got
    try:
        have = client.experience(trial, facts=False)
    except Exception:
        have = None
    if have is None:
        client.open(trial, **meta)
    if steps:
        ingest_steps(client, lab, trial)
    if have is not None and have.get("outcome") is not None:
        return "exists"
    client.outcome(trial, outcome, meta)
    return outcome["status"]


def ingest_run(client, lab, limit: int | None = None, log=print, steps: bool = True) -> dict:
    counts: dict[str, int] = {}
    t0 = time.time()
    jobs = [(f.stem, "experiment", f) for f in sorted(lab.cfg.index_dir.glob("*.json")) if lab.wanted(f.stem)]
    if lab.cfg.sel_dir.is_dir():
        jobs += [(f.stem, "selector", None) for f in sorted(lab.cfg.sel_dir.glob("*.json")) if lab.wanted(f.stem)]
    for i, (trial, kind, f) in enumerate(jobs[:limit]):
        st = ingest_trial(client, lab, trial, kind, f, steps=steps)
        counts[f"{kind}:{st}"] = counts.get(f"{kind}:{st}", 0) + 1
        if i % 500 == 0:
            log(f"[ingest] {i}/{len(jobs)} {time.time() - t0:.0f}s {counts}")
    log(f"[ingest] done {len(jobs[:limit])} in {time.time() - t0:.0f}s {counts}")
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--env", required=True)
    ap.add_argument("--create-config", default="")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    from src.lab_credit import LabConfig, LabCredit
    from .client import LocalClient
    from .store import Store

    env = json.loads(Path(a.env).read_text())
    lab = LabCredit(LabConfig.from_env(env), log=lambda m: None)
    store = Store(a.store)
    if a.run not in [r[0] for r in store.db.execute("SELECT run FROM runs").fetchall()]:
        store.create_run(a.run, json.loads(Path(a.create_config).read_text()) if a.create_config else {})
    ingest_run(LocalClient(store, a.run), lab, a.limit)
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
