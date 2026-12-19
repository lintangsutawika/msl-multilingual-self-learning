"""Summarize an opcd oracle/nop smoke run (scripts/opcd/oracle_job.sh): per trial the agent, task, reward, exception
type (first line, truncated) and phase timings, from each trial's result.json. Prints no verifier output.

    python scripts/opcd/oracle_summary.py <run dir>
"""
import json
import sys
from datetime import datetime
from pathlib import Path


def secs(t):
    try:
        return round((datetime.fromisoformat(t["finished_at"]) - datetime.fromisoformat(t["started_at"])).total_seconds())
    except Exception:  # noqa: BLE001
        return None


root = Path(sys.argv[1])
rows = []
for res in sorted(root.glob("jobs/*/*/result.json")):
    r = json.loads(res.read_text())
    job = res.parent.parent.name
    agent, task = job.split("-", 1)
    vr = r.get("verifier_result") or {}
    exc = r.get("exception_info") or {}
    rows.append({
        "agent": agent, "task": task[-40:], "reward": (vr.get("rewards") or {}).get("reward"),
        "exception": (f"{exc.get('exception_type')}: {(exc.get('exception_message') or '').splitlines()[0][:160]}"
                      if exc else None),
        "env_s": secs(r.get("environment_setup") or {}), "agent_setup_s": secs(r.get("agent_setup") or {}),
        "agent_s": secs(r.get("agent_execution") or {}), "verifier_s": secs(r.get("verifier") or {}),
        "total_s": secs(r),
    })
for x in rows:
    print(json.dumps(x))
(root / "summary.json").write_text(json.dumps(rows, indent=1))
