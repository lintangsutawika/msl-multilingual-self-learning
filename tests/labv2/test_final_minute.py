"""Lab v2: the last-90-seconds note is distinct and blunt, for experiments and the selector."""
import importlib.util

import pytest

from tests.accum.test_lab_runner import SRC, stub_openhands


@pytest.fixture
def lr(tmp_path, monkeypatch):
    stub_openhands()
    monkeypatch.setenv("LAB_DIR", str(tmp_path / "lab"))
    monkeypatch.setenv("LAB_TIME_WARN_SECONDS", "600")
    spec = importlib.util.spec_from_file_location("lab_runner_fm", SRC / "lab_runner.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_final_minute_note_experiment(lr, tmp_path):
    d = tmp_path / "exp_a"; d.mkdir()
    (d / ".validations.jsonl").write_text('{"score": 0.8}\n')
    info = {"t_end": 1000.0, "dir": str(d), "kind": "exp", "auto": True, "warn": 600}
    early = lr.time_note(info, 1000.0 - 300)
    assert early and "TIME IS UP" not in early and "minute" in early
    final = lr.time_note(info, 1000.0 - 45)
    assert "TIME IS UP" in final and "45 seconds" in final and "experiments submit" in final
    assert "Do not start another command" in final


def test_final_minute_note_selector(lr):
    info = {"t_end": 1000.0, "kind": "sel", "warn": 600}
    assert "TIME IS UP" not in lr.time_note(info, 700.0)
    final = lr.time_note(info, 950.0)
    assert "TIME IS UP" in final and "experiments nominate" in final
