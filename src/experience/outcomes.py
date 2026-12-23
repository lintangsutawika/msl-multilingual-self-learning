"""Outcomes and steps as the experience service stores them (docs/agents/EXPERIENCE_AND_CREDIT.md §3.4).

lab_outcome: one finished lab trial's outcome, decided by LabCredit's own rule (trial_facts / selector_facts, the
code experiments() and selector_eligible() run), so the service's peer set is today's experiments() set:

    trainable facts               -> scored   (no submission / copy / invalid file are scored: R = noval is the policy's)
    infrastructure failure        -> error    failure_kind sandbox_lost
    no trajectory / no grades     -> error    failure_kind agent_crash
    unreadable lab_index          -> error    failure_kind no_index
    no metric direction           -> invalid  reason no_metric_direction
    no verifier rewards (grade)   -> invalid  reason no_verifier_reward
    missing verifier reward       -> invalid  reason missing_verifier_reward
    selector skips                -> invalid  reason as the runner / credit layer said

Steps: the spool's call shape (lab_credit's segment functions) <-> the service's step shape (the ATIF agent step's
metric names).
"""
from __future__ import annotations

import json
from pathlib import Path

SKIP_MAP = (  # (prefix of LabCredit's skip reason, status, failure_kind, reason)
    ("infrastructure failure", "error", "sandbox_lost", "infrastructure failure"),
    ("no trajectory or no test grades", "error", "agent_crash", "no trajectory or no test grades"),
    ("unreadable lab_index", "error", "no_index", "unreadable lab_index"),
    ("no metric direction", "invalid", None, "no_metric_direction"),
    ("grade.json has no verifier rewards", "invalid", None, "no_verifier_reward"),
    ("missing verifier reward", "invalid", None, "missing_verifier_reward"),
)


def _skip_outcome(reason: str) -> dict:
    for prefix, status, kind, short in SKIP_MAP:
        if reason.startswith(prefix):
            return {"status": status, "failure_kind": kind, "reason": short, "detail": reason}
    return {"status": "invalid", "failure_kind": None, "reason": "skipped", "detail": reason}


def is_selector(trial: str) -> bool:
    return "sel" in trial.split("__")[-1]


def find_selection(lab, trial: str) -> dict | None:
    """A selector trial's selection: the dispatcher's selections/<trial>.json, else the trial's own selection.json
    with t from its root trajectory (the plugin runs before the dispatcher stores it)."""
    f = lab.cfg.sel_dir / f"{trial}.json"
    if f.is_file():
        return json.loads(f.read_text())
    d = lab.cfg.trials_dir / trial
    sel = None
    for p in sorted([*d.glob("*/agent/selection.json"), *d.glob("*/agent/lab/selection.json")]):
        try:
            sel = json.loads(p.read_text())
        except Exception:
            pass
    if sel is None:
        return None
    t = None
    for p in d.glob("*/agent/trajectory.json"):
        try:
            root = json.loads(p.read_text())
            t = ((root.get("extra") or {}).get("lab") or root).get("t")
        except Exception:
            pass
    return {**sel, "t": sel.get("t", t)}


def lab_outcome(lab, trial: str, t: int | None = None, index_file: Path | None = None) -> tuple[dict, dict] | None:
    """(meta, outcome) of a finished lab trial, or None while it runs. lab: a src.lab_credit.LabCredit."""
    task = lab.competition(trial)
    if is_selector(trial):
        res = next(iter((lab.cfg.trials_dir / trial).glob("*/result.json")), None)
        if res is None:
            return None
        sel = find_selection(lab, trial)
        facts = {"skip": "no selection came back"} if sel is None else lab.selector_facts(trial, sel)
        meta = {"task": task, "kind": "selector", "t": (sel or {}).get("t")}
        o = {"finished_at": res.stat().st_mtime}
        if "skip" in facts:
            o.update(_skip_outcome(facts["skip"]))
            o["facts"] = {}
        else:
            o.update(status="scored", facts={"selector": facts})
        return meta, o
    inputs: dict = {}
    raw = lab.trial_facts(trial, index_file=index_file, t=t, inputs=inputs)
    if raw is None:
        return None
    meta = {"task": task, "kind": "experiment", "t": raw.get("t")}
    o = {"finished_at": raw["finished"]}
    if "skip" in raw:
        o.update(_skip_outcome(raw["skip"]))
        o["facts"] = {}
    else:
        o.update(status="scored", facts={**inputs, "raw": raw}, reward=raw.get("r"))
        meta["record_ids"] = [r.get("id") for r in inputs["lab"].get("archive") or []]
    return meta, o


# ---- steps ------------------------------------------------------------------------------------------------------------
STEP_EXTRA = ("usage_id", "weight_version_source", "weight_version_floor", "upstream", "lora_path", "latency_s")


def step_from_call(c: dict, seq: int) -> dict:
    """A spool / capture call record as a service step."""
    s = {"seq": seq, "call_id": c.get("id"), "ts": c.get("ts"), "prompt_token_ids": c.get("prompt_token_ids"),
         "completion_token_ids": c.get("response_token_ids"), "logprobs": c.get("response_logprobs"),
         "aligned": bool(c.get("ids_logprobs_aligned")), "weight_version": c.get("weight_version"),
         "finish_reason": c.get("finish_reason")}
    for k in STEP_EXTRA:
        if c.get(k) is not None:
            s[k] = c[k]
    return s


def call_from_step(s: dict, trial: str | None = None) -> dict:
    """A service step in the spool's call shape (what lab_credit.spool's segments / aligned / seq_len read)."""
    return {"id": s.get("call_id"), "ts": s.get("ts"), "trial": trial, "prompt_token_ids": s.get("prompt_token_ids"),
            "response_token_ids": s.get("completion_token_ids"),
            "response_logprobs": s.get("logprobs") if s.get("logprobs") is not None else [],
            "ids_logprobs_aligned": s.get("aligned"), "weight_version": s.get("weight_version"),
            "finish_reason": s.get("finish_reason")}
