"""Lab format v2 (docs/labsel/LAB_V2.md): auto-submit, time warning + command caps, watchdog + run-level guard,
isolation (jail argv; a real PID-namespace kill test where `unshare -r` works), keep de-duplication, fork, the wider
selector pool, the spool's auto-submit R factor, prompt text and presets."""
import importlib.util, json, os, shutil, subprocess, sys, threading, time, types
from pathlib import Path

import pytest

from tests.accum.test_lab_runner import SRC, FakeConv, stub_openhands

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _restore_process_state():
    saved, cwd = dict(os.environ), os.getcwd()
    yield
    os.chdir(cwd)
    os.environ.clear(); os.environ.update(saved)


@pytest.fixture
def env(tmp_path, monkeypatch):
    stub_openhands()
    lab = tmp_path / "lab"; (lab / "store").mkdir(parents=True)
    b = tmp_path / "bin"; b.mkdir()
    # the fake grader signs the score written on the file's last line
    (b / "validate").write_text('#!/bin/sh\necho "score=$(tail -n 1 "$1" | cut -d, -f2) sig=0123456789abcdef"\n')
    (b / "validate").chmod(0o755)
    monkeypatch.setenv("PATH", f"{b}:{os.environ['PATH']}")
    monkeypatch.setenv("LAB_DIR", str(lab)); monkeypatch.setenv("LAB_CLI", str(SRC / "experiments_cli.py"))
    monkeypatch.setenv("LAB_EXP_MAX_SECONDS", "4")
    for k in ("LAB_CONTINUOUS", "LAB_EXP", "LAB_STAGE", "LAB_SEL_DIR", "LAB_AUTO_SUBMIT", "LAB_TEST_KILLALL",
              "LAB_TIME_WARN_SECONDS", "LAB_LOG_KEEP_MAX_MB", "TERMINAL_MAX_TIMEOUT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LAB_ISOLATE", "0")
    spec = importlib.util.spec_from_file_location("lab_runner_v2", SRC / "lab_runner.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    (lab / "config.json").write_text(json.dumps({"min_field_chars": 5}))
    FakeConv.behaviour.clear()
    return m, lab, tmp_path


def cli_in(ws, sel=False):
    if sel:
        os.environ.pop("LAB_EXP", None); os.environ.pop("LAB_STAGE", None); os.environ["LAB_SEL_DIR"] = str(ws)
    else:
        os.environ.pop("LAB_SEL_DIR", None)
        os.environ["LAB_EXP"] = ws.name; os.environ["LAB_STAGE"] = str(ws / ".records")
    spec = importlib.util.spec_from_file_location(f"cli_{time.time_ns()}", SRC / "experiments_cli.py")
    cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
    return cli


def validates(*scores, keep_last_file=True):
    def fn(ws):
        cli = cli_in(ws)
        (ws / "train.py").write_text("import lightgbm\n")
        for i, s in enumerate(scores):
            (ws / "sub.csv").write_text(f"id,y\n1,{s}\n")  # the same file, overwritten after each validate
            assert cli.main(["validate", str(ws / "sub.csv")]) == 0
        if not keep_last_file:
            (ws / "sub.csv").unlink()
    return fn


# --- 1. auto-submit -------------------------------------------------------------------------------------------------
def test_auto_submit_best_validated_file(env):
    m, lab, tmp = env
    logs = tmp / "logs"; res = {}
    FakeConv.behaviour["fn"] = validates(0.5, 0.9, 0.7)
    m.run_experiment("exp", tmp / "ws" / "exp_a", "p", "m", "k", "http://x/sessions/t/v1", "t", logs, res)
    r = res["exp"]
    assert not r["submitted"] and r["auto_submitted"] and r["ended_by"] == "time"
    rec = json.loads((lab / "store" / r["records"][0] / "record.json").read_text())
    assert rec["status"] == "submitted" and rec["auto_submitted"] and rec["score"] == 0.9
    assert rec["signed"] == "score=0.9 sig=0123456789abcdef" and rec["entry"] == "train.py"
    # the exact validated bytes, although sub.csv was overwritten afterwards
    assert (lab / "store" / rec["id"] / "sub.csv").read_text() == "id,y\n1,0.9\n"
    assert "Auto-submitted by the lab at the time cap" in rec["summary"] and rec["hypothesis"] == ""
    assert (logs / "submissions" / "exp.csv").read_text() == "id,y\n1,0.9\n"  # graded like a normal submission
    assert m.choose_final(m._read_records(lab / "store"), dest=str(tmp / "final.csv"))["id"] == rec["id"]


def test_auto_submit_respects_lower_is_better(env):
    m, lab, tmp = env
    (lab / "config.json").write_text(json.dumps({"min_field_chars": 5, "lower_is_better": True}))
    res = {}
    FakeConv.behaviour["fn"] = validates(0.5, 0.2, 0.7, keep_last_file=False)
    m.run_experiment("exp", tmp / "ws" / "exp_b", "p", "m", "k", "http://x/sessions/t/v1", "t", tmp / "logs", res)
    rec = json.loads((lab / "store" / res["exp"]["records"][0] / "record.json").read_text())
    assert rec["auto_submitted"] and rec["score"] == 0.2


def test_no_validation_means_no_submission_record(env, monkeypatch):
    m, lab, tmp = env
    res = {}
    FakeConv.behaviour["fn"] = lambda ws: (ws / "a.py").write_text("x=1\n")
    m.run_experiment("exp", tmp / "ws" / "exp_c", "p", "m", "k", "http://x/sessions/t/v1", "t", tmp / "logs", res)
    rec = json.loads((lab / "store" / res["exp"]["records"][0] / "record.json").read_text())
    assert rec["status"] == "no-submission" and not res["exp"]["auto_submitted"]


def test_auto_submit_off(env, monkeypatch):
    m, lab, tmp = env
    monkeypatch.setenv("LAB_AUTO_SUBMIT", "0")
    res = {}
    FakeConv.behaviour["fn"] = validates(0.5)
    m.run_experiment("exp", tmp / "ws" / "exp_d", "p", "m", "k", "http://x/sessions/t/v1", "t", tmp / "logs", res)
    rec = json.loads((lab / "store" / res["exp"]["records"][0] / "record.json").read_text())
    assert rec["status"] == "no-submission"


def test_auto_submitted_shown_in_list_and_show(env, capsys):
    m, lab, tmp = env
    res = {}
    FakeConv.behaviour["fn"] = validates(0.6)
    m.run_experiment("exp", tmp / "ws" / "exp_e", "p", "m", "k", "http://x/sessions/t/v1", "t", tmp / "logs", res)
    rid = res["exp"]["records"][0]
    cli = cli_in(tmp / "ws" / "exp_new")
    capsys.readouterr()
    cli.main(["list"]); out = capsys.readouterr().out
    assert "[auto-submitted]" in out and "Auto-submitted by the lab" in out
    cli.main(["show", rid]); out = capsys.readouterr().out
    assert '"auto_submitted": true' in out and "sig=" not in out


def test_last_notes(env):
    m, _, _ = env
    TC = lambda t: types.SimpleNamespace(text=t)
    evs = [types.SimpleNamespace(thought=[TC("first idea")]), types.SimpleNamespace(thought=[TC("<think>train resnet</think>")]),
           types.SimpleNamespace(source="agent", llm_message=types.SimpleNamespace(content=[TC("final words")]))]
    assert m._last_notes(evs) == "train resnet / final words"


# --- 2. time warning and command caps ------------------------------------------------------------------------------
def test_command_limits(env):
    m, _, _ = env
    info = {"t_end": 1000.0, "warn": 600}
    assert m.command_limits(1800, 0, None, 1800) == (1800, None)          # v1: only the terminal cap
    assert m.command_limits(None, 0, None, None) == (None, None)
    assert m.command_limits(1800, 0, info, 1800) == (405.0, None)          # returns at the warning (400 s) + 5
    assert m.command_limits(60, 0, info, 1800) == (60, None)
    assert m.command_limits(1800, 500, info, 1800) == (440.0, None)       # after the warning: by the deadline - 60
    assert m.command_limits(1800, 990, info, 1800) == (10.0, None)        # floor
    assert m.command_limits(None, 0, info, 1800) == (None, 405.0)         # no timeout: interrupt only if it never returns
    assert m.command_limits(None, 0, None, 1800) == (None, 1800.0)


def test_time_note(env, tmp_path):
    m, _, _ = env
    d = tmp_path / "exp_x"; d.mkdir()
    info = {"t_end": 1000.0, "warn": 600, "dir": str(d), "auto": True, "kind": "exp"}
    assert m.time_note(info, 100) is None
    n = m.time_note(info, 450)
    assert "About 9 minute(s) left" in n and "no validated file yet" in n
    (d / ".validations.jsonl").write_text(json.dumps({"score": 0.5}) + "\n")
    n2 = m.time_note(info, 700)
    assert n2.startswith("[lab] About 5 minute(s) left in this experiment: submit now") and "submits your best validated" in n2
    assert "nominate" in m.time_note({"t_end": 100.0, "warn": 60, "kind": "selector"}, 50)


class FakeExecutor:
    def __init__(self, env): self._env = env; self.seen = []; self.interrupted = 0
    def __call__(self, action, conversation=None):
        self.seen.append(action)
        obs = types.SimpleNamespace(content=["out"])
        obs.model_copy = lambda update: types.SimpleNamespace(content=update["content"])
        return obs
    def interrupt(self): self.interrupted += 1


class Act:
    def __init__(self, command, timeout=None): self.command, self.timeout, self.is_input = command, timeout, False
    def model_copy(self, update):
        a = Act(self.command, self.timeout); a.__dict__.update(update); return a


def test_cap_terminal_wrapper(env, monkeypatch):
    m, _, tmp = env
    term = types.ModuleType("openhands.tools.terminal.impl"); term.TerminalExecutor = FakeExecutor
    llm = types.ModuleType("openhands.sdk.llm"); llm.TextContent = lambda text: text
    monkeypatch.setitem(sys.modules, "openhands.tools.terminal.impl", term)
    monkeypatch.setitem(sys.modules, "openhands.sdk.llm", llm)
    monkeypatch.setenv("TERMINAL_MAX_TIMEOUT", "1800")
    m.cap_terminal()
    now = time.time()
    m.DEADLINES["exp_q"] = {"t_end": now + 300, "warn": 600, "dir": str(tmp), "auto": True, "kind": "exp",
                            "killall": True, "tag": "exp02"}
    ex = FakeExecutor({"LAB_EXP": "exp_q"})
    obs = FakeExecutor.__call__(ex, Act("python train.py", 3600))
    a = ex.seen[0]
    assert a.timeout <= 241 and a.command.startswith(m.KILLALL)           # capped by the deadline; test hook once
    assert any("minute(s) left" in c for c in obs.content)
    FakeExecutor.__call__(ex, Act("ls", 5))
    assert not ex.seen[1].command.startswith("kill")
    other = FakeExecutor({"LAB_EXP": "exp_other"})
    FakeExecutor.__call__(other, Act("x", 3600))
    assert other.seen[0].timeout == 1800                                    # no deadline registered: terminal cap only


# --- 6. watchdog ----------------------------------------------------------------------------------------------------
class StuckConv(FakeConv):
    def run(self):
        FakeConv.behaviour.get("fn", lambda ws: None)(self.ws)
        time.sleep(30)  # ignores pause (a runaway command / hung LLM call)


def test_watchdog_moves_on(env, monkeypatch):
    m, lab, tmp = env
    monkeypatch.setattr(m, "Conversation", StuckConv)
    monkeypatch.setenv("LAB_EXP_MAX_SECONDS", "2"); monkeypatch.setenv("LAB_EXP_GRACE_SECONDS", "1")
    monkeypatch.setenv("LAB_FORCE_JOIN_SECONDS", "1")
    FakeConv.behaviour["fn"] = validates(0.4)
    res = {}; t0 = time.time()
    m.run_experiment("exp", tmp / "ws" / "exp_s", "p", "m", "k", "http://x/sessions/t/v1", "t", tmp / "logs", res)
    assert time.time() - t0 < 8
    r = res["exp"]
    assert r["watchdog"] == "abandoned" and r["auto_submitted"] and "exp" in m.ABANDONED


def test_run_level_guard(env, monkeypatch):
    m, _, tmp = env
    monkeypatch.setattr(m, "lab_prompt", lambda i, d, s=None: "p")
    stop = threading.Event()
    clock = [0.0]
    def runner(tag, d, *a, **k):
        stop.wait(30)
    cfg = dict(parallel=2, total_seconds=100.0, total_steps=500, exp_seconds=50.0, exp_iter=10, min_start_seconds=1000.0,
               min_start_steps=1, stagger=0.0)
    cfg["min_start_seconds"] = 10.0
    def sleep(s): clock[0] += 60
    t0 = time.time()
    order = m.run_continuous("i", "m", "k", "u", "t", tmp, {}, cfg=cfg, runner=runner, clock=lambda: clock[0], sleep=sleep)
    stop.set()
    assert len(order) == 2 and time.time() - t0 < 5 and set(order) <= set(m.ABANDONED)


# --- 5. isolation ---------------------------------------------------------------------------------------------------
def test_jail_argv(env):
    m, _, _ = env
    assert m.jail_argv({}) == []
    assert m.jail_argv({"LAB_JAIL_PID1": "42", "LAB_JAIL_USER": "0:0:root:/root"}) == \
        ["nsenter", "--target", "42", "--pid", "--mount", "--"]
    a = m.jail_argv({"LAB_JAIL_PID1": "42", "LAB_JAIL_USER": "1000:1000:agent:/home/agent"})
    assert a[6:13] == ["setpriv", "--reuid", "1000", "--regid", "1000", "--init-groups", "env"] and "HOME=/home/agent" in a


def _userns_ok():
    if not (shutil.which("unshare") and shutil.which("nsenter")):
        return False
    r = subprocess.run(["unshare", "-r", "--fork", "--pid", "--mount-proc", "true"], capture_output=True)
    return r.returncode == 0


KILL_TEST = r'''
import importlib.util, os, subprocess, sys, time, types
sys.path.insert(0, sys.argv[2])
for n in ("openhands", "openhands.sdk", "openhands.tools", "openhands.tools.file_editor", "openhands.tools.task_tracker",
          "openhands.tools.terminal"):
    sys.modules[n] = types.ModuleType(n)
s = sys.modules["openhands.sdk"]; s.LLM = s.Agent = s.AgentContext = s.Conversation = s.Tool = None
sys.modules["openhands.tools.file_editor"].FileEditorTool = sys.modules["openhands.tools.task_tracker"].TaskTrackerTool = None
sys.modules["openhands.tools.terminal"].TerminalTool = None
spec = importlib.util.spec_from_file_location("lr", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
os.environ["LAB_ISOLATE"] = "1"
a, b = m.Jail.make("exp_a"), m.Jail.make("exp_b")
assert a and b, "no jail"
sib = subprocess.Popen(m.jail_argv(b.env()) + ["python3", "-c", "import time; time.sleep(60)"])
time.sleep(0.5)
bg = subprocess.Popen(m.jail_argv(a.env()) + ["bash", "-c", "nohup python3 -c 'import time; time.sleep(60)' >/dev/null 2>&1 & sleep 60"])
time.sleep(0.5)
k = subprocess.run(m.jail_argv(a.env()) + ["bash", "-c",
    "kill -9 -1; for p in /proc/[0-9]*; do head -c 6 $p/cmdline 2>/dev/null | grep -q python && kill -9 ${p#/proc/}; done; "
    "pkill -9 python 2>/dev/null; echo inside-survived"], capture_output=True, text=True, timeout=30)
time.sleep(0.5)
print("killer:", k.stdout.strip())
print("sibling alive:", sib.poll() is None)
print("jail a holder alive:", a.alive(), "jail b holder alive:", b.alive())
print("a's background job gone:", bg.wait(5) is not None)
a.kill(); b.kill(); sib.wait(5)
print("runner alive: True")
'''


@pytest.mark.skipif(not _userns_ok(), reason="needs `unshare -r` (user namespaces) to act as root")
def test_broad_kill_reaches_only_its_own_experiment(tmp_path):
    f = tmp_path / "kt.py"; f.write_text(KILL_TEST)
    r = subprocess.run(["unshare", "-r", "--fork", "--pid", "--mount-proc", sys.executable, str(f), str(SRC / "lab_runner.py"),
                        str(ROOT)], capture_output=True, text=True, timeout=120)
    out = r.stdout
    assert r.returncode == 0, r.stderr[-2000:]
    assert "killer: inside-survived" in out and "sibling alive: True" in out and "runner alive: True" in out
    assert "jail a holder alive: True" in out and "a's background job gone: True" in out


# --- 8. keep / fork -------------------------------------------------------------------------------------------------
def test_keep_skips_code_and_submission(env, capsys):
    m, lab, tmp = env
    ws = tmp / "ws" / "exp_k"; (ws / ".records").mkdir(parents=True)
    cli = cli_in(ws)
    (ws / "train.py").write_text("import torch\n"); (ws / "p.csv").write_text("id,y\n1,0.5\n")
    (ws / "p_copy.csv").write_text("id,y\n1,0.5\n"); (ws / "model.pt").write_bytes(b"\0" * 1000)
    (ws / "ck").mkdir(); (ws / "ck" / "a.pt").write_bytes(b"1" * 10); (ws / "ck" / "util.py").write_text("x=1\n")
    os.chdir(ws)
    assert cli.main(["submit", "p.csv", "--entry", "train.py", "--hypothesis", "hhhhhh", "--summary", "ssssss",
                     "--details", "dddddd", "--conclusion", "cccccc", "--keep", "train.py", "--keep", "p_copy.csv",
                     "--keep", "model.pt", "--keep", "ck"]) == 0
    out = capsys.readouterr().out
    assert "skipped train.py: code" in out and "skipped p_copy.csv: the submitted file" in out
    rid = next((ws / ".records").iterdir()).name
    rec = json.loads((ws / ".records" / rid / "record.json").read_text())
    assert rec["kept"] == ["ck", "model.pt"]
    assert (ws / ".records" / rid / "keep" / "ck" / "a.pt").is_file()
    assert not (ws / ".records" / rid / "keep" / "ck" / "util.py").exists()
    assert (ws / ".records" / rid / "code" / "ck" / "util.py").is_file()


def test_fork_copies_code_and_checkpoints(env, capsys):
    m, lab, tmp = env
    r = lab / "store" / "eabc"; (r / "code").mkdir(parents=True); (r / "keep" / "ck").mkdir(parents=True)
    (r / "code" / "train.py").write_text("print(1)\n"); (r / "keep" / "ck" / "m.pt").write_bytes(b"w" * 100)
    (r / "p.csv").write_text("id,y\n")
    (r / "record.json").write_text(json.dumps({"id": "eabc", "status": "submitted", "score": 0.7, "code": ["train.py"],
                                               "kept": ["ck"], "entry": "train.py", "submission": "p.csv",
                                               "experiment": "exp_old"}))
    ws = tmp / "ws" / "exp_f"; ws.mkdir(parents=True)
    cli = cli_in(ws)
    assert cli.main(["fork", "eabc"]) == 0
    out = capsys.readouterr().out
    assert (ws / "fork_eabc" / "train.py").read_text() == "print(1)\n" and (ws / "fork_eabc" / "ck" / "m.pt").stat().st_size == 100
    assert not (ws / "fork_eabc" / "p.csv").exists() and "Forked eabc" in out and "0.7" in out
    (ws / "fork_eabc" / "ck" / "m.pt").write_bytes(b"x")                  # rewriting the fork leaves the record intact
    assert (r / "keep" / "ck" / "m.pt").stat().st_size == 100
    assert cli.main(["fork", "eabc"]) == 2 and cli.main(["fork", "enope"]) == 1
    sel = cli_in(tmp / "sel_x", sel=True)
    assert sel.main(["fork", "eabc"]) == 2
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli_in(ws).main(["--help"])
    assert "fork" in capsys.readouterr().out


def test_publish_keeps_big_keep_out_of_logs(env, monkeypatch):
    m, lab, tmp = env
    monkeypatch.setenv("LAB_CONTINUOUS", "1"); monkeypatch.setenv("LAB_LOG_KEEP_MAX_MB", "0.0001")
    d = tmp / "exp_p"; st = d / ".records" / "e1"; (st / "keep").mkdir(parents=True)
    (st / "keep" / "m.pt").write_bytes(b"z" * 1000); (st / "record.json").write_text(json.dumps({"id": "e1", "status": "x"}))
    assert m.publish(d, "exp01", "t", tmp / "logs") == ["e1"]
    assert (lab / "store" / "e1" / "keep" / "m.pt").is_file()
    assert not (tmp / "logs" / "records" / "e1" / "keep").exists()
    assert json.loads((tmp / "logs" / "records" / "e1" / "keep_manifest.json").read_text())["files"][0]["path"] == "m.pt"


# --- 7. selector pool -----------------------------------------------------------------------------------------------
def _recs(lab, n):
    for i in range(n):
        d = lab / "store" / f"e{i:02d}"; d.mkdir(parents=True)
        (d / "record.json").write_text(json.dumps({"id": f"e{i:02d}", "seq": i + 1, "status": "submitted", "score": i / 100,
                                                   "tags": ["gbdt"] if i < 9 else ["nn"], "hypothesis": "h" * 1000,
                                                   "summary": "s", "details": "d", "conclusion": "c"}))


def test_candidates_top8_concise_and_tagsets(env, capsys):
    m, lab, tmp = env
    _recs(lab, 12)
    (lab / "config.json").write_text(json.dumps({"min_field_chars": 5}))
    sel = cli_in(tmp / "sel_a", sel=True)
    assert [r["id"] for r in sel.candidates()] == [f"e{i:02d}" for i in range(11, 3, -1)]   # default 8
    capsys.readouterr(); sel.main(["candidates"]); out = capsys.readouterr().out
    assert out.count("hypothesis:") == 8 and " …" in out and "h" * 401 not in out
    # 12 records: e09-e11 tagged nn, e00-e08 gbdt; top 3 -> e11,e10,e09 (all nn): tag sets add the best gbdt, e08
    (lab / "config.json").write_text(json.dumps({"min_field_chars": 5, "sel_top_m": 3, "sel_tagsets": True}))
    cs = cli_in(tmp / "sel_a", sel=True).candidates()
    assert [r["id"] for r in cs] == ["e11", "e10", "e09", "e08"] and cs[-1]["_tagset_best"]


# --- 1b. the spool --------------------------------------------------------------------------------------------------
def test_spool_auto_submit(monkeypatch):
    monkeypatch.setenv("SPOOL_LAB_AUTO_SUBMIT_R_FACTOR", "0.5")
    import importlib
    sys.modules.pop("src.trainer.spool_rollout", None)
    sp = importlib.import_module("src.trainer.spool_rollout")
    assert sp.auto_discount(0.9, 1.0) == pytest.approx(0.9)
    assert sp.auto_discount(0.9, 0.5) == pytest.approx(sp.LAB_NOVAL_R + 0.5 * (0.9 - sp.LAB_NOVAL_R))
    traj = {"store": [{"id": "e1", "status": "submitted", "auto_submitted": True, "tag": "exp", "score": 0.5,
                       "signed": None, "sha256": "x"}], "archive": []}
    raw = sp.accum_raw("comp", traj, {"experiments": {"exp": {"valid": True, "score": 0.4}}}, {}, split="test", validate=False)
    assert raw["auto"] is True and raw["test"] == 0.4


# --- 3/4. prompt, presets -------------------------------------------------------------------------------------------
def test_workflow_text(env, monkeypatch):
    m, _, _ = env
    ins = "# Task\nPredict y.\n\n# Rules\n- Be nice.\n"
    p = m.lab_prompt(ins, Path("/workspace/e"), 3600)
    assert "nohup python train.py > train.log 2>&1 &" in p and "always keep a validated predictions file ready" in p
    assert "the lab submits your best validated file for you" in p and "experiments fork ID" in p
    assert "model checkpoints, cached features/embeddings, out-of-fold predictions" in p
    monkeypatch.setenv("LAB_AUTO_SUBMIT", "0")
    assert "your work is lost to the lab" in m.lab_prompt(ins, Path("/workspace/e"), 3600)
    monkeypatch.setenv("LAB_VALIDATE", "off")
    p = m.lab_prompt(ins, Path("/workspace/e"), 3600)
    assert "nohup python train.py" in p and "{lost_note}" not in p


def test_lite_variant_name_follows_parallel():
    src = (ROOT / "scripts/port/make_lite_tasks.py").read_text()
    assert 'f"-par{a.parallel}" if a.accum and a.parallel != 4' in src
    sh = (ROOT / "scripts/port/eval_lite_lab.sh").read_text()
    assert "deep) P_PAR=2; P_EXP_S=9000; P_ITER=500" in sh and "wide) P_PAR=4; P_EXP_S=3600; P_ITER=200" in sh
    disp = (ROOT / "src/rollout/dispatch.py").read_text()
    for k in ("LAB_AUTO_SUBMIT", "LAB_TIME_WARN_SECONDS", "LAB_EXP_GRACE_SECONDS", "LAB_ISOLATE"):
        assert f'"{k}"' in disp
