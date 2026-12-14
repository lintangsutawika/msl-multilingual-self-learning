"""Eval (continuous) prompt fixes and the not-submitted nudge."""
import importlib.util, json, threading, types
from pathlib import Path

import pytest

from tests.accum.test_lab_runner import SRC, stub_openhands

RULES = """# Task

Do it.

# Workflow

single agent workflow

# Rules
- **Never read or use the hidden answers**: they are held out and strictly off-limits. Only `validate <file.csv>`
  grades against them, and it returns only a score. Reading the answers is cheating.
- Only the submitted `predictions.csv` is graded; each validate call is logged.
- Install any packages you need with `pip install <package>`.
- Improve on your prior best validation score across the run.
"""


@pytest.fixture
def lr(monkeypatch, tmp_path):
    stub_openhands()
    monkeypatch.setenv("LAB_DIR", str(tmp_path / "lab"))
    spec = importlib.util.spec_from_file_location("lab_runner_ev", SRC / "lab_runner.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_eval_rules_rewritten(lr, monkeypatch):
    monkeypatch.setenv("LAB_CONTINUOUS", "1")
    text = lr.lab_prompt(RULES, Path("/workspace/exp_x"), 3600)
    assert "Improve on your prior best" not in text
    assert "Only the file you submit with `experiments submit` is graded; each validate call is logged." in text
    assert "pip install" in text
    assert "Never read or use the hidden answers" not in text and "Reading the answers is cheating" not in text
    assert "Do not look up or use other people's solutions, predictions or labels for this competition" in text


def test_training_rules_unchanged(lr, monkeypatch):
    monkeypatch.delenv("LAB_CONTINUOUS", raising=False)
    text = lr.lab_prompt(RULES, Path("/workspace/exp_x"), 3600)
    assert "Improve on your prior best validation score across the run." in text
    assert "Never read or use the hidden answers" in text


class NudgeConv:
    """Ends after each run(); submits only after `submit_after` nudge messages; one ActionEvent per run."""
    submit_after = 1
    instances = []

    def __init__(self, agent=None, workspace=None, max_iteration_per_run=None):
        self.ws = Path(workspace); self.msgs = []; self.max_iteration_per_run = max_iteration_per_run
        self.state = types.SimpleNamespace(events=[])
        NudgeConv.instances.append(self)

    def send_message(self, m):
        self.msgs.append(m)

    def run(self):
        self.state.events.append(type("ActionEvent", (), {})())
        if len(self.msgs) - 1 >= NudgeConv.submit_after:
            (self.ws / ".submitted").write_text("1")

    def pause(self):
        pass


def _run(lr, tmp_path, monkeypatch, nudges, submit_after):
    monkeypatch.setenv("LAB_NUDGES", str(nudges))
    NudgeConv.submit_after = submit_after; NudgeConv.instances = []
    monkeypatch.setattr(lr, "Conversation", NudgeConv)
    monkeypatch.setattr(lr, "make_agent", lambda *a, **k: None)
    monkeypatch.setattr(lr, "publish", lambda *a, **k: [])
    monkeypatch.setattr(lr, "_cli", lambda: types.SimpleNamespace(nosub_record=lambda *a: None))
    d = tmp_path / "exp_a"; res = {}
    lr.run_experiment("exp01", d, "prompt", "m", "k", "u", "t", tmp_path / "logs", res, max_iter=50, max_seconds=3600)
    return res["exp01"], NudgeConv.instances[0]


def test_nudge_leads_to_submit(lr, tmp_path, monkeypatch):
    r, conv = _run(lr, tmp_path, monkeypatch, nudges=2, submit_after=1)
    assert r["submitted"] and r["nudges"] == 1
    assert "You ended without submitting" in conv.msgs[1] and "49 steps left" in conv.msgs[1]
    assert conv.max_iteration_per_run == 49          # steps count across continuations


def test_nudges_capped(lr, tmp_path, monkeypatch):
    r, conv = _run(lr, tmp_path, monkeypatch, nudges=2, submit_after=99)
    assert not r["submitted"] and r["nudges"] == 2 and len(conv.msgs) == 3


def test_no_nudge_by_default(lr, tmp_path, monkeypatch):
    monkeypatch.delenv("LAB_NUDGES", raising=False)
    r, conv = _run(lr, tmp_path, monkeypatch, nudges=0, submit_after=1)
    assert not r["submitted"] and r["nudges"] == 0 and len(conv.msgs) == 1
