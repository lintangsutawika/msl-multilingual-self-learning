"""ATIF trajectories of the external lab agent (docs/agents/EXTERNAL_LAB_AGENT.md §5.3).

    <trial>/agent/trajectories/<tag>.json   one Trajectory per conversation (exp01..., selector, or exp in training):
                                            system / user steps (prompt, nudges) and ONE agent step per model call
                                            (llm_call_count 1) in call order, with the call's exact tokens in metrics
                                            (prompt_token_ids, completion_token_ids, logprobs; extra: weight_version,
                                            call_id, ts, aligned, usage_id, ...) and the tool results the model saw
    <trial>/agent/trajectory.json           the lab's root Trajectory: deterministic dispatch steps (llm_call_count 0)
                                            whose observation results reference the conversations
                                            (subagent_trajectory_ref); extra.lab = the in-sandbox runner's
                                            trajectory dict (mode, t, store, archive, experiments, final, selection)

Written atomically (temp file + rename); conversation trajectories are also checkpointed while they run.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .capture import tool_args

AGENT_NAME = "msl-lab-openhands"


def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _text(x) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return "".join(_text(c) for c in x)
    t = getattr(x, "text", None)
    if isinstance(t, str):
        return t
    if isinstance(x, dict):
        return str(x.get("text") or "")
    return str(x)


def event_rows(events) -> tuple[list[dict], dict[str, str]]:
    """(system / user messages in order: {source, ts, text}, tool_call_id -> the result text the model saw)."""
    msgs, results = [], {}
    for ev in events or []:
        name = type(ev).__name__
        try:
            ts = ev.timestamp
            ts = datetime.fromisoformat(ts).timestamp() if isinstance(ts, str) else float(ts)
        except Exception:
            ts = None
        if name == "SystemPromptEvent":
            msgs.append({"source": "system", "ts": ts, "text": _text(getattr(ev, "system_prompt", None))})
        elif name == "MessageEvent" and getattr(ev, "source", None) == "user":
            m = getattr(ev, "llm_message", None)
            msgs.append({"source": "user", "ts": ts, "text": _text(getattr(m, "content", None))})
        elif getattr(ev, "tool_call_id", None) and getattr(ev, "source", None) == "environment":
            text = None
            try:
                text = _text(ev.to_llm_message().content)
            except Exception:
                text = _text(getattr(getattr(ev, "observation", None), "content", None)) or _text(
                    getattr(ev, "error", None))
            results[ev.tool_call_id] = text
    return msgs, results


def agent_step(i: int, c: dict, results: dict, model: str | None, tokens: bool) -> dict:
    u = c.get("usage") or {}
    extra = {k: c.get(k) for k in ("weight_version", "weight_version_source", "weight_version_floor",
                                    "weight_version_end", "upstream", "lora_path", "finish_reason", "sampling",
                                    "ts", "t0", "latency_s", "usage_id", "n_prompt_ids", "n_response_ids",
                                    "capture_error", "tito") if c.get(k) is not None}
    extra["call_id"] = c.get("id")
    extra["aligned"] = bool(c.get("ids_logprobs_aligned"))
    metrics = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
               "cached_tokens": u.get("cached_tokens"), "extra": extra}
    if tokens:
        metrics.update(prompt_token_ids=c.get("prompt_token_ids"), completion_token_ids=c.get("response_token_ids"),
                       logprobs=c.get("response_logprobs"))
    tcs = [{"tool_call_id": tc.get("id") or f"call_{i}_{k}", "function_name": (tc.get("function") or {}).get("name") or "",
            "arguments": tool_args((tc.get("function") or {}).get("arguments"))}
           for k, tc in enumerate(c.get("tool_calls") or [])]
    step = {"step_id": i, "timestamp": _iso(c.get("ts")), "source": "agent", "model_name": model,
            "message": _text(c.get("assistant_content")), "llm_call_count": 1, "metrics": metrics}
    if c.get("reasoning_content"):
        step["reasoning_content"] = c["reasoning_content"]
    if tcs:
        step["tool_calls"] = tcs
        res = [{"source_call_id": tc["tool_call_id"], "content": results[tc["tool_call_id"]]}
               for tc in tcs if tc["tool_call_id"] in results]
        if res:
            step["observation"] = {"results": res}
    return step


def conversation_trajectory(trajectory_id: str, calls: list[dict], events, extra: dict, model: str | None,
                            tokens: bool, version: str = "1.62.0") -> dict:
    """The ATIF dict of one conversation: its system / user messages and one agent step per call, in call order."""
    msgs, results = event_rows(events)
    steps: list[dict] = []
    mi = 0

    def add_msgs(until: float | None):
        nonlocal mi
        while mi < len(msgs) and (until is None or msgs[mi]["ts"] is None or msgs[mi]["ts"] <= until):
            m = msgs[mi]
            steps.append({"step_id": len(steps) + 1, "timestamp": _iso(m["ts"]), "source": m["source"],
                          "message": m["text"]})
            mi += 1

    tot = {"p": 0, "c": 0, "k": 0}
    for c in calls:
        add_msgs(c.get("t0") or c.get("ts"))
        steps.append(agent_step(len(steps) + 1, c, results, model, tokens))
        u = c.get("usage") or {}
        tot["p"] += u.get("prompt_tokens") or 0
        tot["c"] += u.get("completion_tokens") or 0
        tot["k"] += u.get("cached_tokens") or 0
    add_msgs(None)
    return {"schema_version": "ATIF-v1.8", "session_id": extra.get("session"), "trajectory_id": trajectory_id,
            "agent": {"name": AGENT_NAME, "version": version, "model_name": model}, "steps": steps,
            "final_metrics": {"total_prompt_tokens": tot["p"], "total_completion_tokens": tot["c"],
                              "total_cached_tokens": tot["k"], "total_steps": len(steps)},
            "extra": {**extra, "calls": len(calls), "tokens": tokens}}


def root_trajectory(trial: str, instruction: str, convs: list[dict], lab: dict, model: str | None,
                    version: str = "1.62.0") -> dict:
    """The lab's root trajectory. convs: [{tag, kind, path ('trajectories/<tag>.json'), trajectory_id, ts, summary}]."""
    steps = [{"step_id": 1, "source": "user", "message": instruction}]
    for c in convs:
        steps.append({"step_id": len(steps) + 1, "timestamp": _iso(c.get("ts")), "source": "agent",
                      "model_name": model, "llm_call_count": 0,
                      "message": f"{c['kind']} {c['tag']}: {c.get('summary') or ''}".strip(),
                      "observation": {"results": [{"content": json.dumps(c.get("result") or {}, default=str),
                                                   "subagent_trajectory_ref": [
                                                       {"trajectory_id": c["trajectory_id"],
                                                        "trajectory_path": c["path"]}]}]}})
    return {"schema_version": "ATIF-v1.8", "session_id": trial, "trajectory_id": trial,
            "agent": {"name": AGENT_NAME, "version": version, "model_name": model}, "steps": steps,
            "extra": {"lab": lab}}


def write_json(path: Path, obj: dict, validate: bool = True) -> None:
    """Atomic write; validated as an ATIF Trajectory first when harbor is importable (an invalid one is still
    written, with extra.atif_error)."""
    if validate:
        try:
            from harbor.models.trajectories import Trajectory
            Trajectory.model_validate(obj)
        except ImportError:
            pass
        except Exception as e:
            obj = {**obj, "extra": {**(obj.get("extra") or {}), "atif_error": str(e)[:2000]}}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, default=str)
    os.replace(tmp, path)
