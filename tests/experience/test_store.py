"""E0 unit tests of the experience service's store, API and payloads (docs/agents/EXPERIENCE_AND_CREDIT.md §6)."""
import json
import os
import random
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.experience import payload as P  # noqa: E402
from src.experience.client import LocalClient, manifest_steps  # noqa: E402
from src.experience.store import Conflict, NotFound, Store, StoreError  # noqa: E402


def mk_steps(n, seed=0, break_every=5, start=0):
    """A conversation of n calls whose prompts extend each other except every break_every-th (a condensation)."""
    rng = random.Random(seed)
    out, full = [], []
    for i in range(start, start + n):
        if i % break_every == 0 or not full:
            prompt = [rng.randrange(1000) for _ in range(rng.randrange(5, 40))]
        else:
            prompt = full + [rng.randrange(1000) for _ in range(rng.randrange(1, 20))]
        resp = [rng.randrange(1000) for _ in range(rng.randrange(1, 15))]
        out.append({"seq": i, "call_id": f"c{seed}-{i}", "ts": 1000.0 + i, "prompt_token_ids": prompt,
                    "completion_token_ids": resp, "logprobs": [-0.5] * len(resp), "aligned": True,
                    "weight_version": i // 3, "finish_reason": "stop"})
        full = prompt + resp
    return out


def norm(s):
    return json.dumps({k: s[k] for k in sorted(s)}, sort_keys=True)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "store", fsync=False)
    s.create_run("r1", {"version_shift": -1, "max_staleness": 4, "ready_policy": "immediate"})
    yield s
    s.close()


@pytest.mark.parametrize("codec", ["zlib", "zstd"])
def test_payload_roundtrip_exact(codec):
    if codec == "zstd" and P._zstd is None:
        pytest.skip("zstandard not importable")
    steps = mk_steps(80, seed=3)
    steps[7]["prompt_token_ids"] = None   # a call without ids (tokens off)
    steps[8]["prompt_token_ids"] = []
    prev, frames = None, []
    for s in steps:
        f, prev = P.encode(s, prev, s["seq"] % P.KEYFRAME == 0, codec)
        frames.append(f)
    prev = None
    for s, f in zip(steps, frames):
        got, prev = P.decode(f, prev)
        assert norm(got) == norm(s)
    # deltas really are deltas: an extending prompt stores only its suffix
    f2, _ = P.encode(steps[2], steps[1]["prompt_token_ids"] + steps[1]["completion_token_ids"], False, codec)
    assert len(json.loads(P._decompress(f2))["p_suffix"]) < len(steps[2]["prompt_token_ids"])


def test_ingest_read_exact_and_idempotent(store):
    c = LocalClient(store, "r1")
    c.open("e1", task="t", kind="experiment", t=3)
    steps = mk_steps(70, seed=1)
    assert c.add_steps("e1", steps[:30])["n"] == 30
    assert c.add_steps("e1", steps[20:50])["added"] == 20      # a retry overlapping what was acknowledged
    with pytest.raises(Conflict):
        c.add_steps("e1", steps[55:60])                           # a gap
    bad = dict(steps[10], call_id="other")
    with pytest.raises(Conflict):
        c.add_steps("e1", [bad])
    c.add_steps("e1", steps[50:])
    assert [norm(s) for s in store.read_steps("r1", "e1")] == [norm(s) for s in steps]
    c.end("e1", 70)
    with pytest.raises(Conflict):
        c.add_steps("e1", mk_steps(1, start=70))
    assert store.view("r1", "e1")["end"]["capture_gap"] is False


def test_outcome_first_wins(store):
    c = LocalClient(store, "r1")
    o = {"status": "scored", "finished_at": 5.0, "reward": 0.5, "facts": {"x": 1}}
    assert c.outcome("e9", o, {"task": "t", "kind": "experiment", "t": 0})["created"]   # opens it
    assert not c.outcome("e9", o)["created"]
    with pytest.raises(Conflict):
        c.outcome("e9", {**o, "reward": 0.7})
    with pytest.raises(StoreError):
        c.outcome("e8", {"status": "great", "finished_at": 1.0})


def test_concurrent_ingest(tmp_path):
    s = Store(tmp_path / "s", fsync=True)
    s.create_run("r", {})
    data = {f"e{i}": mk_steps(40, seed=i) for i in range(12)}
    errors = []

    def writer(exp, steps):
        try:
            c = LocalClient(s, "r")
            c.open(exp, task="t", kind="experiment", t=0)
            rng = random.Random(exp)
            i = 0
            while i < len(steps):
                k = rng.randrange(1, 6)
                c.add_steps(exp, steps[i:i + k])
                if rng.random() < 0.3:                      # retries of acknowledged batches
                    c.add_steps(exp, steps[max(0, i - 2):i + k])
                i += k
            c.end(exp, len(steps))
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    ths = [threading.Thread(target=writer, args=kv) for kv in data.items() for _ in range(2)]  # 2 writers per exp
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert not [e for e in errors if "has ended" not in e and "ended with" not in e]
    for exp, steps in data.items():
        assert [norm(x) for x in s.read_steps("r", exp)] == [norm(x) for x in steps]
    s.close()
    s2 = Store(tmp_path / "s")
    for exp, steps in data.items():
        assert [norm(x) for x in s2.read_steps("r", exp)] == [norm(x) for x in steps]
    s2.close()


WRITER = textwrap.dedent("""
    import json, sys
    sys.path.insert(0, {repo!r})
    sys.path.insert(0, {repo!r} + "/tests/experience")
    from test_store import mk_steps
    from src.experience.store import Store
    s = Store({root!r}, fsync=True)
    if "r" not in [r[0] for r in s.db.execute("SELECT run FROM runs")]:
        s.create_run("r", {{}})
        s.open_exp("r", "e", {{"task": "t"}})
    steps = mk_steps(400, seed=9)
    n = s.view("r", "e")["n_steps"]
    for i in range(n, 400):
        s.add_steps("r", "e", [steps[i]])
        print(i, flush=True)   # acknowledged
""")


def test_crash_durability(tmp_path):
    root = tmp_path / "s"
    code = WRITER.format(repo=str(REPO), root=str(root))
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    acked = -1
    for line in p.stdout:
        acked = int(line)
        if acked >= 60:
            break
    p.send_signal(signal.SIGKILL)
    p.wait()
    s = Store(root)
    got = s.read_steps("r", "e")
    steps = mk_steps(400, seed=9)
    assert len(got) >= acked + 1                                   # nothing acknowledged is lost
    assert [norm(x) for x in got] == [norm(x) for x in steps[:len(got)]]
    pay = s.payload_path("r", "e")
    with open(pay, "ab") as fh:                                    # torn, unacknowledged bytes past the index
        fh.write(b"zgarbage")
    s.close()
    s = Store(root)
    n = len(s.read_steps("r", "e"))
    s.add_steps("r", "e", steps[n:n + 5])                          # the retry after the crash
    assert [norm(x) for x in s.read_steps("r", "e")] == [norm(x) for x in steps[:n + 5]]
    s.close()
    # the writer itself resumes where the store stands
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    s = Store(root)
    assert [norm(x) for x in s.read_steps("r", "e")] == [norm(x) for x in steps]
    s.close()


def test_second_service_refused(tmp_path):
    s = Store(tmp_path / "s")
    p = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(REPO)!r}); "
                        f"from src.experience.store import Store; Store({str(tmp_path / 's')!r})"],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode != 0 and "locked" in p.stderr
    s.close()


def _exp(c, exp, task, t, fin, n=3, kind="experiment", status="scored", wv=0):
    c.open(exp, task=task, kind=kind, t=t)
    st = mk_steps(n, seed=hash(exp) % 1000)
    for s in st:
        s["weight_version"] = wv
    c.add_steps(exp, st)
    c.end(exp, n)
    c.outcome(exp, {"status": status, "finished_at": fin, "facts": {"id": exp}})


def test_lab_ready_rule_matches_accum_advantages(tmp_path):
    from src.lab_credit.credit import accum_advantages

    s = Store(tmp_path / "s", fsync=False)
    s.create_run("r", {"ready_policy": "lab_peers", "clock": "client",
                       "ready_options": {"window": 2, "min_peers": 2, "peer_timeout": 100}})
    c = LocalClient(s, "r")
    rng = random.Random(4)
    exps = []
    for i in range(40):
        e = {"trial": f"e{i}", "task": f"T{i % 3}", "t": rng.randrange(8), "finished": 1000.0 + rng.randrange(300)}
        exps.append(e)
        _exp(c, e["trial"], e["task"], e["t"], e["finished"])
    _exp(c, "bad", "T0", 3, 1000.0, status="error")            # not a peer
    for now in (1050.0, 1150.0, 1250.0, 1400.0):
        want = set(accum_advantages([e for e in exps], now, {e["trial"]: 0.0 for e in exps}, 2, 2, 100, 8))
        assert set(s.ready("r", "nobody", now=now)) == want
    s.close()


def test_leases_claim_release_consume(tmp_path):
    s = Store(tmp_path / "s", fsync=False)
    s.create_run("r", {"max_staleness": 2, "version_shift": 0})
    c = LocalClient(s, "r")
    for i in range(6):
        _exp(c, f"e{i}", "t", 0, 10.0 + i)
    _exp(c, "old", "t", 0, 1.0, wv=0)
    got = c.take("A", n=3, policy_version=3, lease_s=60)            # "old" (and all, wv 0) are stale at 3
    assert got == []
    got = c.take("A", n=3, policy_version=1, lease_s=60)
    ids = [m["exp"] for m in got]
    assert len(ids) == 3 and "payload" in got[0] and "steps" not in got[0]
    assert manifest_steps(c, got[0]) == s.read_steps("r", got[0]["exp"])           # shared-filesystem read
    assert manifest_steps(c, got[0], shared=False) == s.read_steps("r", got[0]["exp"])  # the service fallback
    again = [m["exp"] for m in c.take("A", n=10, policy_version=1, lease_s=60)]
    assert not set(again) & set(ids) and len(again) == 4          # a live lease is never claimed twice
    assert [m["exp"] for m in c.take("B", n=10, policy_version=1)] != []   # another consumer has its own claims
    c.consumed("A", ids[:2])
    assert c.release("A")["n"] == 5                                # the restarted frontend's other claims
    back = [m["exp"] for m in c.take("A", n=10, policy_version=1, lease_s=0.01)]
    assert set(back) == set(ids[2:]) | set(again)                  # released ones are ready again, consumed never
    time.sleep(0.05)
    expired = [m["exp"] for m in c.take("A", n=10, policy_version=1)]
    assert set(expired) == set(back)                               # an expired lease returns to ready
    assert s.claim("r", "A", expired[0])["n_claims"] == 3
    with pytest.raises(NotFound):
        c.consumed("A", ["nope"])
    s.close()


def test_http_api_and_auth(tmp_path):
    from fastapi.testclient import TestClient
    from src.experience.client import ExperienceClient
    from src.experience.service import create_app

    s = Store(tmp_path / "s", fsync=False)
    app = TestClient(create_app(s))
    h = {"Authorization": f"Bearer {s.admin_token}"}
    assert app.post("/v1/runs", json={"run": "r"}, headers={"Authorization": "Bearer x"}).status_code == 401
    r = app.post("/v1/runs", json={"run": "r", "config": {"version_shift": -1}}, headers=h)
    assert r.status_code == 200 and "token" not in r.json()
    tok = Path(r.json()["token_file"]).read_text().strip()
    assert oct(Path(r.json()["token_file"]).stat().st_mode & 0o777) == "0o600"
    app.post("/v1/runs", json={"run": "other"}, headers=h)
    cl = ExperienceClient.__new__(ExperienceClient)
    cl.url, cl.run, cl.retries, cl.http = "", "r", 1, app
    app.headers.update({"Authorization": f"Bearer {tok}"})
    cl.open("e", task="t", kind="experiment", t=0)
    cl.add_steps("e", mk_steps(5))
    cl.end("e", 5)
    cl.outcome("e", {"status": "scored", "finished_at": time.time() - 1})
    assert cl.run_info()["config"]["version_shift"] == -1
    m = cl.take("c", n=1)
    assert m[0]["exp"] == "e"
    assert app.get("/v1/runs/other").status_code == 401             # its token covers its run only
    assert app.get("/v1/runs/r/peers/e").status_code == 200
    assert app.get("/v1/runs/r/peers/e", params={"as_of": 1.0}).status_code == 400   # server clock run
    s.close()


def test_attempts_cancel_rerun_and_orphans(tmp_path):
    """A cancelled trial's attempt (no outcome) is replaced by its rerun's; a graded experience refuses another
    attempt; an experience without an outcome (SIGKILL before result.json: no END hook) or with an error outcome is
    never ready and never a peer."""
    s = Store(tmp_path / "s", fsync=False)
    s.create_run("r", {"ready_policy": "lab_peers", "ready_options": {"window": 9, "min_peers": 1, "peer_timeout": 1e9}})
    c = LocalClient(s, "r")
    c.open("x", task="T", kind="experiment", t=0, attempt="a1")
    c.add_steps("x", mk_steps(6, seed=1))                       # the cancelled attempt, never graded
    assert c.open("x", task="T", kind="experiment", t=0, attempt="a2").get("reset")
    assert c.experience("x")["n_steps"] == 0
    rerun = mk_steps(4, seed=2)
    c.add_steps("x", rerun)
    c.end("x", 4)
    c.outcome("x", {"status": "scored", "finished_at": 10.0})
    assert [norm(z) for z in s.read_steps("r", "x")] == [norm(z) for z in rerun]
    with pytest.raises(Conflict):
        c.open("x", task="T", kind="experiment", t=0, attempt="a3")
    c.open("orphan", task="T", kind="experiment", t=0, attempt="o1")   # streamed, then SIGKILLed: no outcome
    c.add_steps("orphan", mk_steps(3, seed=3))
    c.end("orphan", 3)
    _exp(c, "cancelled", "T", 0, 11.0, status="error")
    _exp(c, "peer", "T", 0, 12.0)
    ready = s.ready("r", "A", now=100.0)
    assert "orphan" not in ready and "cancelled" not in ready and {"x", "peer"} <= set(ready)
    assert {p["exp"] for p in s.peers("r", "x", as_of=100.0)["peers"]} == {"peer"}
    s.close()


def test_concurrent_decode_threads(tmp_path):
    """Several claims decoded at once (the frontend's to_thread per group): a shared zstd decompressor corrupted
    frames in E2 run 4; one per thread does not."""
    from concurrent.futures import ThreadPoolExecutor

    if P._zstd is None:
        pytest.skip("zstandard not importable")
    s = Store(tmp_path / "s", fsync=False)
    s.create_run("r", {"codec": "zstd"})
    c = LocalClient(s, "r")
    want = {}
    for i in range(16):
        st = mk_steps(40, seed=100 + i)
        c.open(f"e{i}", task="t")
        c.add_steps(f"e{i}", st)
        c.end(f"e{i}", 40)
        want[f"e{i}"] = [norm(x) for x in st]
    rows = {x: s.manifest("r", x)["payload"] for x in want}
    with ThreadPoolExecutor(16) as ex:
        for _ in range(5):
            got = dict(zip(rows, ex.map(lambda x: [norm(z) for z in P.read_frames(rows[x]["path"],
                                                                                 rows[x]["frames"])], rows)))
            assert got == want
    s.close()
