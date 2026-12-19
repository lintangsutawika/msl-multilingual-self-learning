"""The external lab agent's trajectories as training segments (docs/agents/EXTERNAL_LAB_AGENT.md §10).

The agent writes every model call's exact tokens into the trial dir (src/agents/atif.py):

    <trials>/<trial>/<harbor trial>/agent/trajectories/<tag>.json    one ATIF trajectory per conversation; each agent
                                                                      step = one call: metrics.prompt_token_ids,
                                                                      completion_token_ids, logprobs, extra.{call_id,
                                                                      ts, aligned, weight_version, finish_reason}
    <trials>/<trial>/<harbor trial>/agent/trajectory.json             the root; extra.lab = the runner's dict

TrialScan is SpoolScan (same facts, segments, cache and index file) over these files instead of <spool>/<trial>.jsonl:
it yields the calls in the spool's shape (id, ts, prompt_token_ids, response_token_ids, response_logprobs,
ids_logprobs_aligned, weight_version, finish_reason, trial), so segments(), seq_len(), aligned(), min_version() and
everything downstream are untouched. An episode key is the conversation's forwarder session: the trial id for a
training experiment / selector (one conversation per trial, as the spool), <trial>.<tag> for the continuous lab's
conversations (one spool file each).

private_from_trials: the archived records' test scores and verifier rewards (what records/<task>/private.json holds
today), joined from record.trial -> that trial's verifier/grade.json (§6: no private.json).

to_trajectory (the converter): spool records -> a conversation trajectory with the same calls (Stage 0's byte-equality
check of the trainer's output on an existing run, tests/extagent/c3plat1_parity.py).
"""
from __future__ import annotations

import json
from pathlib import Path

from .spool import SpoolScan


def trajectory_calls(traj: dict) -> list[dict]:
    """A conversation trajectory's calls in the spool's shape, in step order ([{"capture_gap": True}] if it has a
    capture gap)."""
    ex0 = traj.get("extra") or {}
    if ex0.get("capture_gap"):
        return [{"capture_gap": True}]
    sess = ex0.get("session")
    out = []
    for st in traj.get("steps") or []:
        if st.get("source") != "agent" or st.get("llm_call_count") != 1:
            continue
        m = st.get("metrics") or {}
        ex = m.get("extra") or {}
        out.append({"id": ex.get("call_id"), "ts": ex.get("ts"), "trial": sess,
                    "prompt_token_ids": m.get("prompt_token_ids"),
                    "response_token_ids": m.get("completion_token_ids"),
                    "response_logprobs": m.get("logprobs") if m.get("logprobs") is not None else [],
                    "ids_logprobs_aligned": ex.get("aligned"), "weight_version": ex.get("weight_version"),
                    "finish_reason": ex.get("finish_reason")})
    return out


def episode_files(trials_dir: Path, key: str) -> list[Path]:
    """The trajectory files of one episode: <trial>.<tag> -> that conversation; <trial> -> the trial's conversations."""
    trial, _, tag = key.partition(".")
    d = trials_dir / trial
    if tag:
        return sorted(d.glob(f"*/agent/trajectories/{tag}.json"))
    return sorted(d.glob("*/agent/trajectories/*.json"))


def all_episodes(trials_dir: Path) -> dict[str, list[Path]]:
    """Every episode key in a trials dir -> its files (the session each trajectory records, else the trial id)."""
    out: dict[str, list[Path]] = {}
    for f in sorted(trials_dir.glob("*/*/agent/trajectories/*.json")):
        trial = f.parents[3].name
        try:
            with open(f) as fh:
                head = fh.read(4096)
            sess = None
            i = head.find('"session_id"')
            if i >= 0:
                sess = json.loads("{" + head[i:].split(",", 1)[0] + "}").get("session_id")
        except Exception:
            sess = None
        key = sess or trial
        out.setdefault(key, []).append(f)
    return out


class TrialScan(SpoolScan):
    """SpoolScan over the trial dirs' trajectories (spool_dir is the trials dir)."""

    def __init__(self, trials_dir: Path, index: Path | None, seg_ok, log=print, cap: int | None = None):
        super().__init__(Path(trials_dir), index, seg_ok, log=log, cap=cap)

    def source(self, trial: str):
        files = episode_files(self.spool_dir, trial)
        if not files:
            return None
        key = []
        for f in files:
            try:
                st = f.stat()
            except OSError:
                return None
            key += [st.st_size, st.st_mtime_ns]
        return tuple(key), files

    def load(self, files) -> list[dict]:
        out: list[dict] = []
        for f in files:
            try:
                out += trajectory_calls(json.loads(Path(f).read_text()))
            except Exception:
                continue  # being written (atomic renames: only a crash mid-write)
        return out


def _grades(trials_dir: Path, trial: str) -> dict:
    for g in (trials_dir / trial).glob("*/verifier/grade.json"):
        try:
            return json.loads(g.read_text()).get("experiments") or {}
        except Exception:
            return {}
    return {}


def private_from_trials(trials_dir: Path, task_records: Path) -> dict:
    """{record id: {trial, t, seq, status, test_score, test_valid, val_score, sha256[, reward, verifier_val_score,
    verifier_val_valid]}} for the task's record store, as src/rollout/lab_record.merge writes private.json."""
    out: dict = {}
    for f in sorted(task_records.glob("*/record.json")):
        if f.parent.name.startswith("."):
            continue
        try:
            rec = json.loads(f.read_text())
        except Exception:
            continue
        rid = rec.get("id") or f.parent.name
        g = _grades(trials_dir, rec.get("trial") or "").get(rec.get("tag") or "") if rec.get("status") == "submitted" \
            else None
        out[rid] = {"trial": rec.get("trial"), "t": rec.get("t"), "seq": rec.get("seq"), "status": rec.get("status"),
                    "test_score": (g or {}).get("score"), "test_valid": bool((g or {}).get("valid")),
                    "val_score": rec.get("score"), "sha256": rec.get("sha256")}
        if g is not None and "reward" in g:
            out[rid].update(reward=g["reward"], verifier_val_score=g.get("val_score"),
                            verifier_val_valid=bool(g.get("val_valid")))
    return out


def to_trajectory(recs: list[dict], session: str, tag: str, kind: str = "experiment") -> dict:
    """Spool records (one trial's file, in file order) -> the conversation trajectory the external agent would have
    written for the same calls (src/agents/atif.py's field names). A capture gap is kept as extra.capture_gap."""
    gap = any(r.get("capture_gap") for r in recs)
    steps = []
    for r in recs:
        if r.get("capture_gap"):
            continue
        ex = {"call_id": r.get("id"), "ts": r.get("ts"), "aligned": r.get("ids_logprobs_aligned"),
              "weight_version": r.get("weight_version"), "finish_reason": r.get("finish_reason")}
        u = r.get("usage") or {}
        steps.append({"step_id": len(steps) + 1, "source": "agent", "llm_call_count": 1,
                      "message": r.get("assistant_content") or "" if isinstance(r.get("assistant_content"), str) else "",
                      "metrics": {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                                  "prompt_token_ids": r.get("prompt_token_ids"),
                                  "completion_token_ids": r.get("response_token_ids"),
                                  "logprobs": r.get("response_logprobs"), "extra": ex}})
    return {"schema_version": "ATIF-v1.8", "session_id": session, "trajectory_id": f"{session}/{tag}",
            "agent": {"name": "msl-lab-openhands", "version": "1.62.0"}, "steps": steps,
            "extra": {"kind": kind, "tag": tag, "session": session, "converted_from": "spool",
                      **({"capture_gap": True} if gap else {})}}
