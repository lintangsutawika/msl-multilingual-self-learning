"""lab_runner with a fake OpenHands: submit ends the conversation (watcher), no-submission record, publish to the
store + logs (records/<id>, submissions/<tag>.csv), seq continues the archive, trajectory contents."""
import importlib.util, json, os, sys, threading, time, types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "rollout"


class FakeConv:
    behaviour = {}  # workspace name -> callable(workspace) run in the "agent"

    def __init__(self, agent=None, workspace=None, max_iteration_per_run=None):
        self.ws = Path(workspace); self.paused = threading.Event()
        self.state = types.SimpleNamespace(events=[types.SimpleNamespace()])

    def send_message(self, m):
        self.prompt = m

    def run(self):
        FakeConv.behaviour.get("fn", lambda ws: None)(self.ws)
        self.paused.wait(10)  # "keeps working" until paused (by the submit watcher or the time limit)

    def pause(self):
        self.paused.set()


def stub_openhands():
    mods = {n: types.ModuleType(n) for n in ("openhands", "openhands.sdk", "openhands.tools", "openhands.tools.file_editor",
                                             "openhands.tools.task_tracker", "openhands.tools.terminal")}
    sdk = mods["openhands.sdk"]
    sdk.LLM = lambda **k: None; sdk.Agent = lambda **k: None; sdk.AgentContext = lambda **k: None
    sdk.Conversation = FakeConv; sdk.Tool = lambda **k: None
    mods["openhands.tools.file_editor"].FileEditorTool = types.SimpleNamespace(name="fe")
    mods["openhands.tools.task_tracker"].TaskTrackerTool = types.SimpleNamespace(name="tt")
    mods["openhands.tools.terminal"].TerminalTool = types.SimpleNamespace(name="term")
    sys.modules.update(mods)


@pytest.fixture
def env(tmp_path, monkeypatch):
    stub_openhands()
    lab = tmp_path / "lab"; (lab / "store").mkdir(parents=True)
    arch = lab / "archive" / "eold"; arch.mkdir(parents=True)
    (arch / "record.json").write_text(json.dumps({"id": "eold", "seq": 7, "score": 0.1, "status": "submitted"}))
    b = tmp_path / "bin"; b.mkdir()
    (b / "validate").write_text('#!/bin/sh\necho "score=0.5 sig=0123456789abcdef"\n'); (b / "validate").chmod(0o755)
    monkeypatch.setenv("PATH", f"{b}:{os.environ['PATH']}")
    monkeypatch.setenv("LAB_DIR", str(lab)); monkeypatch.setenv("LAB_CLI", str(SRC / "experiments_cli.py"))
    monkeypatch.setenv("LAB_EXP_MAX_SECONDS", "8")
    spec = importlib.util.spec_from_file_location("lab_runner_t", SRC / "lab_runner.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    (lab / "config.json").write_text(json.dumps({"min_field_chars": 5}))
    (lab / "seq").write_text("7")
    return m, lab, tmp_path


def agent_submits(ws):
    os.environ["LAB_EXP"] = ws.name; os.environ["LAB_STAGE"] = str(ws / ".records")
    (ws / "run.py").write_text("import xgboost\n"); (ws / "p.csv").write_text("id,y\n1,2\n")
    spec = importlib.util.spec_from_file_location("cli_in_agent", SRC / "experiments_cli.py")
    cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
    cwd = os.getcwd(); os.chdir(ws)
    try:
        assert cli.main(["submit", "p.csv", "--entry", "run.py", "--hypothesis", "hhhhhh", "--summary", "ssssss",
                         "--details", "dddddd", "--conclusion", "cccccc", "--tags", "XGB"]) == 0
    finally:
        os.chdir(cwd)


def test_submit_ends_and_publishes(env):
    m, lab, tmp = env
    logs = tmp / "logs"; results = {}
    d = tmp / "ws" / "exp_aaa"
    FakeConv.behaviour["fn"] = agent_submits
    t0 = time.time()
    m.run_experiment("exp", d, "prompt", "m", "k", "http://x/sessions/trial/v1", "trial", logs, results)
    assert time.time() - t0 < 6  # ended by the submit watcher, not the 8 s limit
    r = results["exp"]
    assert r["submitted"] and r["ended_by"] == "submit" and len(r["records"]) == 1
    rid = r["records"][0]
    rec = json.loads((lab / "store" / rid / "record.json").read_text())
    assert rec["tag"] == "exp" and rec["trial"] == "trial" and "phase" not in rec
    assert rec["system_tags"] == ["xgboost", "cpu"] and rec["tags"] == ["xgb"]
    assert (logs / "records" / rid / "code" / "run.py").is_file()
    assert (logs / "submissions" / "exp.csv").read_text() == "id,y\n1,2\n"


def test_no_submission_record(env):
    m, lab, tmp = env
    logs = tmp / "logs"; results = {}
    FakeConv.behaviour["fn"] = lambda ws: (ws / "a.py").write_text("x=1\n")
    m.run_experiment("exp", tmp / "ws" / "exp_bbb", "p", "m", "k", "http://x/sessions/trial/v1", "trial", logs, results)
    r = results["exp"]
    assert not r["submitted"] and r["ended_by"] == "time"
    rec = json.loads((lab / "store" / r["records"][0] / "record.json").read_text())
    assert rec["status"] == "no-submission" and "a.py" in rec["code"]
    assert not (logs / "submissions").exists()
    store = m._read_records(lab / "store")
    assert m.choose_final(store) is None


def test_thread_env(env, monkeypatch):
    m, lab, tmp = env
    monkeypatch.setenv("LAB_CPUS", "2")
    e = m._thread_env()
    assert e["OMP_NUM_THREADS"] == "2" and e["LOKY_MAX_CPU_COUNT"] == "2"
    monkeypatch.delenv("LAB_CPUS")
    assert m._thread_env() == {}


def test_prompt_without_validate(env, monkeypatch):
    m, lab, tmp = env
    ins = ("# Task\nPredict y.\n\n# Metric direction\nHigher is better.\n\n# Workflow\nWork iteratively with `validate <file.csv>`.\n\n"
           "# Rules\n- Only `validate` may be used to get scores. Do not look for, read, or reconstruct the answers.\n"
           "- The answers and the grader are not accessible to you; `validate` returns only a score.\n"
           "- Compute: 4 CPUs, 16 GB RAM, no GPU.\n")
    monkeypatch.setenv("LAB_VALIDATE", "off")
    p = m.lab_prompt(ins, Path("/workspace/exp_x"))
    monkeypatch.setenv("LAB_CPUS", "2"); monkeypatch.setenv("LAB_MEMORY_MB", "16384")
    p = m.lab_prompt(ins, Path("/workspace/exp_x"))
    assert "validate" not in p.replace("validation", "") and "--self-score" in p and "Compute: 2 CPUs, 16 GB RAM" in p
    assert "Do not look for, read, or reconstruct them" in p
    monkeypatch.setenv("LAB_VALIDATE", "on")
    assert "`validate <file.csv>`" in m.lab_prompt(ins, Path("/workspace/exp_x"))


def test_prompt_validate_cap(env, monkeypatch):
    m, lab, tmp = env
    ins = "# Task\nPredict y.\n\n# Rules\n- Be nice.\n"
    monkeypatch.setenv("LAB_VALIDATE_CAP", "5")
    assert "You can validate at most 5 times — choose what to check." in m.lab_prompt(ins, Path("/workspace/e"))
    monkeypatch.setenv("LAB_VALIDATE_CAP", "0")
    p = m.lab_prompt(ins, Path("/workspace/e"))
    assert "at most" not in p.split("It records nothing.")[1][:40] and "{validate_cap_note}" not in p
