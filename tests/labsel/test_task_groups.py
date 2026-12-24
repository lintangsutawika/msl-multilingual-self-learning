"""Task groups on the dispatcher (src/rollout/task_groups.py, src/rollout/dispatch.py): continuous visits with
position-based waves (G slots per active task, group n = the n-th experiment of each slot), the member arguments, the
record retraction of a straggler, and end to end against a live experience service with a fake harbor: groups form,
a straggler is cancelled (its trial stopped, its record retracted, its slot moved on), a closed wave is skipped."""
import importlib
import json
import os
import random
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.rollout.task_groups import GroupScheduler  # noqa: E402


def test_slots_waves_and_group_ids():
    s = GroupScheduler(["a", "b", "c"], inflight=8, group_size=4, visit_parallel=2, waves=2, rng=random.Random(0),
                       clock=lambda: "1224000000")
    assert (s.V, s.n_active) == (2, 2)
    free = s.free_slots()
    assert len(free) == 8 and {x.task for x in free} == set(s.active)
    t = free[0].task
    slots = [x for x in free if x.task == t]
    assert [x.visit for x in slots] == [0, 0, 1, 1]
    mem = [s.start(x, f"{t}__x{i}") for i, x in enumerate(slots)]
    assert {m["group"] for m in mem} == {f"{t}__{s.active[t].epoch}w0"} and s.active[t].epoch.startswith("1224000000v")
    assert [(m["wave"], m["slot"], m["visit"]) for m in mem] == [(0, 0, 0), (0, 1, 0), (0, 2, 1), (0, 3, 1)]
    # slots are not synchronized: slot 0 moves on to wave 1 at once, the others are still in wave 0
    s.ended(f"{t}__x0")
    nxt = [x for x in s.free_slots() if x.task == t]
    assert [(x.index, x.wave) for x in nxt] == [(0, 1)]
    assert s.start(nxt[0], f"{t}__x4")["group"].endswith("w1")


def test_visits_retire_for_selectors_and_tasks_rotate():
    s = GroupScheduler(["a", "b"], inflight=4, group_size=4, visit_parallel=2, waves=1, rng=random.Random(1),
                       clock=lambda: "1")
    t = next(iter(s.free_slots())).task
    trials = {}
    for x in [x for x in s.free_slots() if x.task == t]:
        trials[x.index] = f"{t}__{x.index}"
        s.start(x, trials[x.index])
    s.ended(trials[0])
    assert s.pop_retired() == []                 # visit 0 has slot 1 still running
    s.ended(trials[1])
    assert s.pop_retired() == [(t, [trials[0], trials[1]])]   # one selector for visit 0
    s.ended(trials[2])
    s.ended(trials[3])
    assert s.pop_retired() == [(t, [trials[2], trials[3]])]
    assert t not in s.active                     # all slots done: the next task takes its place
    s.free_slots()
    assert len(s.active) == 1


def test_skip_moves_the_slot_on():
    s = GroupScheduler(["a"], inflight=2, group_size=2, visit_parallel=2, waves=3, rng=random.Random(0),
                       clock=lambda: "1")
    x = s.free_slots()[0]
    g0 = s.group_id(x)
    assert s.skip(x) == g0 and x.wave == 1 and s.group_id(x).endswith("w1")
    with pytest.raises(ValueError):
        GroupScheduler(["a"], 2, 1, 2, 1)


def test_external_cmd_carries_the_member(monkeypatch, tmp_path):
    monkeypatch.setenv("DISPATCH_LAB", "1")
    monkeypatch.setenv("DISPATCH_AGENT_KIND", "external")
    sys.modules.pop("src.rollout.dispatch", None)
    d = importlib.import_module("src.rollout.dispatch")
    a = type("A", (), {"model": "m", "condenser_max_events": 0, "terminal_max_timeout": 0, "llm_timeout": 0,
                       "agent_timeout_multiplier": 0, "jobs_dir": tmp_path, "run_dir": tmp_path})()
    ep = {"RELAY_URL": "http://r"}
    cmd = d.external_cmd("T", "T__1x1", ep, a, False, tmp_path, {}, [], {"group": "T__1v1w0", "wave": 0, "slot": 1,
                                                                        "visit": 0})
    s = " ".join(cmd)
    assert "--ak group=T__1v1w0 --ak wave=0 --ak slot=1 --ak visit=0" in s
    assert "group=" not in " ".join(d.external_cmd("T", "T__1x1", ep, a, False, tmp_path, {}, []))


def test_retract_removes_only_that_trials_records(tmp_path):
    from src.agents.record_store import RecordStore

    rs = RecordStore(tmp_path / "records")
    for rid, trial in (("r1", "T__a"), ("r2", "T__b"), ("r3", "T__a")):
        src = tmp_path / "src" / rid
        src.mkdir(parents=True)
        (src / "record.json").write_text(json.dumps({"id": rid}))
        rs.append("T", src, trial, 0)
    assert sorted(rs.retract("T", "T__a")) == ["r1", "r3"]
    assert rs.load("T")[1] == ["r2"] and rs.retract("T", "T__zz") == [] and rs.retract("U", "x") == []


# --- end to end: dispatcher + live service + fake harbor -------------------------------------------------------------
FAKE_HARBOR = r'''#!{py}
import json, os, signal, sys, time, urllib.request
args = sys.argv[1:]
ak = {{}}
for i, x in enumerate(args):
    if x == "--ak":
        k, v = args[i + 1].split("=", 1); ak[k] = v
job = args[args.index("--job-name") + 1]
plan = json.load(open(os.environ["FAKE_PLAN"]))
dur = plan.get(f"{{ak.get('slot')}}/{{ak.get('wave')}}", 1.0)
tok = open(ak["experience_token_file"]).read().strip()
def call(path, body):
    r = urllib.request.Request(ak["experience_url"] + f"/v1/runs/{{ak['experience_run']}}" + path,
                               data=json.dumps(body).encode(), method="POST",
                               headers={{"Authorization": "Bearer " + tok, "Content-Type": "application/json"}})
    urllib.request.build_opener(urllib.request.ProxyHandler({{}})).open(r, timeout=10).read()
signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
call("/experiences", {{"exp_id": job, "task": ak["task"], "kind": "experiment", "t": 0, "group": ak.get("group"),
                       "wave": int(ak.get("wave", 0)), "slot": int(ak.get("slot", 0))}})
call(f"/experiences/{{job}}/steps", {{"steps": [{{"seq": 0, "call_id": job + "-0", "ts": time.time(),
      "prompt_token_ids": [1], "completion_token_ids": [2], "logprobs": [-0.1], "aligned": True,
      "weight_version": 0}}]}})
if dur > 5:   # a straggler: it appends a record into the task's lab record before it is cancelled
    d = os.path.join(ak["record_store"], ak["task"], "rec-" + job); os.makedirs(d)
    json.dump({{"id": "rec-" + job, "trial": job}}, open(os.path.join(d, "record.json"), "w"))
time.sleep(dur)
call(f"/experiences/{{job}}/end", {{"n_steps": 1}})
call(f"/experiences/{{job}}/outcome", {{"outcome": {{"status": "scored", "finished_at": time.time(), "reward": 0.5,
                                                     "facts": {{}}}}}})
'''


class _Health(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"bridge_connected": true}')

    def log_message(self, *a):
        pass


def _port():
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


def test_dispatcher_cancels_stragglers_end_to_end(tmp_path):
    pytest.importorskip("uvicorn")
    pytest.importorskip("fastapi")
    import subprocess

    import uvicorn

    from src.experience.client import LocalClient
    from src.experience.service import create_app
    from src.experience.store import Store

    store = Store(tmp_path / "store", fsync=False)
    store.create_run("r", {"group_options": {"size": 2, "min_finished": 1, "straggler_grace_s": 2.0, "max_s": 300.0}})
    tokf = tmp_path / "store" / "runs" / "r" / "token"
    port = _port()
    server = uvicorn.Server(uvicorn.Config(create_app(store), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    hport = _port()
    health = HTTPServer(("127.0.0.1", hport), _Health)
    threading.Thread(target=health.serve_forever, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    ext = tmp_path / "ext" / "bin"
    ext.mkdir(parents=True)
    (ext / "harbor").write_text(FAKE_HARBOR.format(py=sys.executable))
    (ext / "harbor").chmod(0o755)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"1/0": 120.0}))      # slot 1's first experiment straggles; everything else takes 1 s
    run = tmp_path / "run"
    run.mkdir()
    (run / "endpoint.env").write_text(f"RELAY_URL=http://127.0.0.1:{hport}\nRELAY_SECRET=x\n")
    tasks = tmp_path / "tasks"
    (tasks / "T" / "environment" / "public").mkdir(parents=True)
    (tasks / "T" / "task.toml").write_text("[metadata]\n")
    env = {**os.environ, "DISPATCH_LAB": "1", "DISPATCH_AGENT_KIND": "external", "DISPATCH_LAB_RECORD": "1",
           "DISPATCH_GROUP_SIZE": "2", "DISPATCH_VISIT_PARALLEL": "2", "DISPATCH_GROUP_WAVES": "2",
           "DISPATCH_EXPERIENCE_URL": f"http://127.0.0.1:{port}", "DISPATCH_EXPERIENCE_RUN": "r",
           "DISPATCH_EXPERIENCE_TOKEN_FILE": str(tokf), "MSL_EXT_VENV": str(tmp_path / "ext"), "FAKE_PLAN": str(plan),
           "SAIL_API_KEY": "x", "MSL_DOTENV": str(tmp_path / "none.env"), "DISPATCH_TICK": "0.5",
           "DISPATCH_STOP_GRACE": "5", "PYTHONPATH": str(REPO), "no_proxy": "127.0.0.1"}
    env.pop("SANDBOX", None)
    log = open(tmp_path / "dispatch.log", "w")
    p = subprocess.Popen([sys.executable, str(REPO / "src/rollout/dispatch.py"), "--run-dir", str(run), "--tasks", "T",
                          "--tasks-dir", str(tasks), "--max-concurrent", "2", "--rounds", "0", "--fast-fail-run", "0"], env=env, stdout=log,
                         stderr=subprocess.STDOUT, cwd=REPO)
    c = LocalClient(store, "r")
    try:
        deadline = time.time() + 90
        seen = None
        while time.time() < deadline:
            gs = c.groups()
            cancelled = [m for g in gs for m in g["members"] if m["state"] == "cancelled"]
            skipped = [m for g in gs for m in g["members"] if m["state"] == "skipped"]
            if cancelled and skipped:
                seen = gs
                break
            time.sleep(0.5)
        (run / "STOP").touch()
        p.wait(60)
    finally:
        if p.poll() is None:
            p.kill()
        server.should_exit = True
        health.shutdown()
    text = (tmp_path / "dispatch.log").read_text()
    assert seen is not None, text[-3000:]
    g0 = seen[0]
    assert g0["state"] == "closed" and g0["kept"] == 1 and g0["reason"] == "min_finished"
    st = {m["slot"]: m["state"] for m in g0["members"]}
    assert st[1] == "cancelled"                          # the straggler: stopped, acknowledged
    strag = next(m["exp"] for m in g0["members"] if m["slot"] == 1)
    assert "straggler" in text and "retracted" in text
    assert not list((run / "records" / "T").glob(f"rec-{strag}"))   # out of the task's lab record
    assert all(m["wave"] == 0 for m in g0["members"])
    g1 = next(g for g in seen if g["grp"].endswith("w1") and g["grp"].startswith(g0["grp"][:-2]))
    assert {m["state"] for m in g1["members"]} >= {"skipped"}  # the cancelled slot reached wave 1 after it closed
    assert store.view("r", strag)["group"]["state"] == "cancelled"
    store.close()
