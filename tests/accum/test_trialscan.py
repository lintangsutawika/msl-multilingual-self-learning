"""TrialScan (src/lab_credit/trials.py) = SpoolScan over the external agent's trajectories: the spool of a synthetic
run, converted to per-trial ATIF conversation trajectories (trials.to_trajectory), gives the same per-segment facts,
the same eligible (segment, advantage) list and byte-equal datums (TrialWorkflow vs SpoolWorkflow, dict form), also
across a condensation break, a misaligned call, a capture gap and selectors (docs/agents/EXTERNAL_LAB_AGENT.md §10)."""
import json
import shutil

import pytest

from test_spool_accum import COMP, make_exp, sr  # noqa: F401  (sr: fixture)
from test_platoon_spool import condensed, stub_miles  # noqa: F401


def convert(root, out):
    """<root>/trials + spool -> <out>/trials with agent/trajectories/<tag>.json per trial (the spool goes away)."""
    from src.lab_credit.spool import read_calls
    from src.lab_credit.trials import to_trajectory
    shutil.copytree(root / "trials", out / "trials")
    for f in sorted((root / "spool").glob("*.jsonl")):
        trial = f.stem
        dirs = sorted((out / "trials" / trial).glob("*/")) or [out / "trials" / trial / "x"]
        tag = "selector" if "sel" in trial.split("__")[-1] else "exp"
        d = dirs[0] / "agent" / "trajectories"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{tag}.json").write_text(json.dumps(to_trajectory(read_calls(f), trial, tag)))
    return out / "trials"


def lab_pair(sr, tmp_path, monkeypatch):
    from src.lab_credit import LabConfig, LabCredit
    conv = convert(sr._root, tmp_path / "conv")
    cfg_s = LabConfig.from_env()
    monkeypatch.setenv("SPOOL_TRIALS_DIR", str(conv))
    monkeypatch.setenv("SPOOL_SOURCE", "trials")
    monkeypatch.setenv("SPOOL_SEG_INDEX", str(tmp_path / "trial_index.jsonl"))
    monkeypatch.setenv("SPOOL_LAB_FIXED", str(tmp_path / "fixed_t.json"))
    cfg_t = LabConfig.from_env()
    assert cfg_t.source == "trials" and cfg_s.source == "spool"
    return LabCredit(cfg_s, log=lambda m: None), LabCredit(cfg_t, log=lambda m: None)


def test_facts_eligible_and_datums_equal(sr, tmp_path, monkeypatch, stub_miles):
    from src.lab_credit.spool import segments, spool_facts
    from src.lab_credit.trials import TrialScan
    from src.platoon_spool.workflow import SpoolWorkflow, TrialWorkflow
    root = sr._root
    for i, (t, x) in enumerate([(0, 0.55), (1, 0.25), (2, 0.45), (1, 0.65), (0, None)]):
        make_exp(root, f"{COMP}__{i}", t, x)
    # a condensation break + a misaligned call in one experiment, a capture gap in another
    calls = condensed(f"{COMP}__0")
    calls[1] = {**calls[1], "ids_logprobs_aligned": False}
    (root / "spool" / f"{COMP}__0.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    with open(root / "spool" / f"{COMP}__4.jsonl", "a") as fh:
        fh.write(json.dumps({"capture_gap": True}) + "\n")
    lab_s, lab_t = lab_pair(sr, tmp_path, monkeypatch)
    assert isinstance(lab_t.scan, TrialScan)
    for trial in [f"{COMP}__{i}" for i in range(5)]:
        a, b = lab_s.scan.eligible(trial, set(), 0), lab_t.scan.eligible(trial, set(), 0)
        if a is None:
            assert b is None
            continue
        assert a[0] == b[0]                                   # facts: first id, calls, [id, aligned, len, v]
        keys = ("id", "ts", "prompt_token_ids", "response_token_ids", "response_logprobs", "ids_logprobs_aligned",
                "weight_version")
        assert [[[c.get(k) for k in keys] for c in s] for s in a[1]] == [[[c.get(k) for k in keys] for c in s]
                                                                          for s in b[1]]
    el_s, el_t = lab_s.eligible(set(), 0), lab_t.eligible(set(), 0)
    assert [(s[0]["id"], len(s), adv) for s, adv in el_s] == [(s[0]["id"], len(s), adv) for s, adv in el_t]
    assert len(el_s) > 0
    ws = SpoolWorkflow(lab=lab_s, persist=False, datum_form="dict")
    wt = TrialWorkflow(lab=lab_t, persist=False, datum_form="dict")
    n = 0
    while True:
        cs, ct = ws.claim_datum(), wt.claim_datum()
        assert (cs is None) == (ct is None)
        if cs is None:
            break
        assert json.dumps(cs[2], sort_keys=True).encode() == json.dumps(ct[2], sort_keys=True).encode()
        assert cs[1] == ct[1]
        n += 1
    assert n == len(el_s)


def test_selector_calls_through_scan(sr, tmp_path, monkeypatch):
    """Selector episodes read their calls through the scan (spool file or trajectory) alike."""
    from src.lab_credit.trials import TrialScan
    root = sr._root
    trial = f"{COMP}__9sel1"
    (root / "trials" / trial / "x" / "agent").mkdir(parents=True)
    (root / "spool" / f"{trial}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in condensed(trial)))
    lab_s, lab_t = lab_pair(sr, tmp_path, monkeypatch)
    cs, ct = lab_s.scan.calls(trial), lab_t.scan.calls(trial)
    for a, b in zip(cs, ct):
        for k in ("id", "ts", "prompt_token_ids", "response_token_ids", "response_logprobs", "ids_logprobs_aligned",
                  "weight_version"):
            assert a.get(k) == b.get(k), k
    assert len(cs) == len(ct) == 4
    assert lab_t.scan.calls(f"{COMP}__nope") is None
