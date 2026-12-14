"""lab_accum incremental spool scan (perf): the cached per-segment facts give exactly the full re-scan's segments
(consumed, alignment, SPOOL_MAX_TOKENS, staleness, capture gaps, missing files, changed files, a lower step again),
files are parsed only when new / changed / needed, the facts index survives a restart; the dispatcher deletes record
snapshots in the background."""
import importlib, json, sys
from types import SimpleNamespace

import pytest

from test_spool_accum import COMP, make_exp, q, sr  # noqa: F401  (sr: fixture)


def old_scan(m, trials, consumed, step):
    """The full re-scan as it was (accum1): every trainable trial's spool file re-read and re-segmented."""
    out = []
    for trial in trials:
        f = m.SPOOL_DIR / f"{trial}.jsonl"
        if not f.is_file():
            continue
        recs = []
        for line in f.read_text().splitlines():
            try:
                recs.append(json.loads(line))
            except Exception:
                continue
        if not recs or any(r.get("capture_gap") for r in recs):
            continue
        calls = sorted(recs, key=lambda r: r.get("ts", 0))
        for seg in m._segments(calls):
            if seg[0]["id"] in consumed:
                continue
            if not all(c.get("ids_logprobs_aligned") and c.get("response_token_ids") for c in seg):
                continue
            if m._seq_len(seg) > m.MAX_TOKENS:
                continue
            if m.MAX_STALENESS:
                steps = [m._eff_version(c["weight_version"]) for c in seg if c.get("weight_version") is not None]
                if steps and step - min(steps) > int(m.MAX_STALENESS):
                    continue
            out.append((trial, [c["id"] for c in seg]))
    return sorted(out)


def new_scan(m, consumed, step):
    out = m._lab_accum_eligible(consumed, step)
    assert [s[0].get("ts", 0) for s, _ in out] == sorted(s[0].get("ts", 0) for s, _ in out)
    return sorted((m._ACCUM_SEG_TRIAL[s[0]["id"]], [c["id"] for c in s]) for s, _ in out), out


def write_spool(m, trial, calls):
    with open(m.SPOOL_DIR / f"{trial}.jsonl", "w") as fh:
        for c in calls:
            fh.write(json.dumps(c) + "\n")


def two_segments(trial, v1=0, v2=3, aligned2=True, n2=2):
    """A trial whose history was condensed once: two runs of extending calls (two training sequences)."""
    out, prompt = [], [1, 2, 3]
    for i in range(3):
        out.append({"id": f"{trial}-{i}", "trial": trial, "ts": i, "prompt_token_ids": list(prompt),
                    "response_token_ids": [10 + i], "response_logprobs": [-0.1], "ids_logprobs_aligned": True,
                    "weight_version": v1})
        prompt = prompt + [10 + i, 99]
    prompt = [7, 7]
    for i in range(3, 3 + n2):
        out.append({"id": f"{trial}-{i}", "trial": trial, "ts": i, "prompt_token_ids": list(prompt),
                    "response_token_ids": [10 + i], "response_logprobs": [-0.1], "ids_logprobs_aligned": aligned2,
                    "weight_version": v2 if i > 3 else None})
        prompt = prompt + [10 + i, 99]
    return out


@pytest.fixture
def world(sr, monkeypatch):
    root = sr._root
    trials = [f"{COMP}__{i}" for i in range(1, 8)]
    for i, t in enumerate(trials):
        make_exp(root, t, i % 3, 0.1 * (i + 1))                        # all within the window: everyone has peers
    write_spool(sr, trials[1], two_segments(trials[1]))                  # 2 segments, versions 0 and 3
    write_spool(sr, trials[2], two_segments(trials[2], aligned2=False))  # 2nd segment not aligned
    gap = two_segments(trials[3]); gap[1]["capture_gap"] = True
    write_spool(sr, trials[3], gap)                                      # lost calls: never trained
    (root / "spool" / f"{trials[4]}.jsonl").unlink()                     # no spool file
    write_spool(sr, trials[5], two_segments(trials[5], n2=6))            # long 2nd segment (> MAX_TOKENS below)
    with open(root / "spool" / f"{trials[6]}.jsonl", "a") as fh:
        fh.write('{"id": "half-writ')                                    # a partly written last line
    monkeypatch.setattr(sr, "MAX_STALENESS", "2")
    monkeypatch.setattr(sr, "MAX_TOKENS", 12)
    return sr, trials


def test_same_segments_as_full_scan(world):
    m, trials = world
    reads = []
    orig = m._accum_read
    m._accum_read = lambda *x: (reads.append(x[0]), orig(*x))[1]
    consumed = set()
    for step, add in [(0, []), (1, [f"{trials[0]}-0"]), (2, [f"{trials[1]}-0"]), (5, []), (0, []), (3, [])]:
        consumed |= set(add)
        got, out = new_scan(m, consumed, step)
        assert got == old_scan(m, trials, consumed, step), (step, consumed)
        assert {a for _, a in out} and all(isinstance(a, float) for _, a in out)
    # every file was parsed on the first poll; later polls re-read only files whose segments became eligible again
    # after being dropped (step 0 after step 5: every v0 segment is fresh again)
    first = 6  # trials[4] has no spool file
    assert reads[:first] and len(set(reads[:first])) == first
    assert len(reads) < first * 6


def test_changed_file_is_reparsed(world):
    m, trials = world
    got, _ = new_scan(m, set(), 0)
    assert got == old_scan(m, trials, set(), 0)
    calls = [json.loads(x) for x in (m.SPOOL_DIR / f"{trials[0]}.jsonl").read_text().splitlines()]
    calls.append({**calls[-1], "id": f"{trials[0]}-new", "ts": 99, "prompt_token_ids": [5],
                  "response_token_ids": [6], "weight_version": 1})
    write_spool(m, trials[0], calls)                                    # grew (size and mtime change)
    got, _ = new_scan(m, set(), 0)
    assert got == old_scan(m, trials, set(), 0) and (trials[0], [f"{trials[0]}-new"]) in got
    gap = calls[:1] + [{**calls[1], "capture_gap": True}]
    write_spool(m, trials[0], gap)                                      # now with a gap: dropped
    got, _ = new_scan(m, set(), 0)
    assert got == old_scan(m, trials, set(), 0) and trials[0] not in {t for t, _ in got}


def test_same_advantages_stats_and_log(world, capsys):
    m, trials = world
    out = m._lab_accum_eligible(set(), 0)
    adv = {m._ACCUM_SEG_TRIAL[s[0]["id"]]: a for s, a in out}
    st = {k: v["calls"] for k, v in m._STATS.items()}
    log = capsys.readouterr().out
    # a second, cached poll gives the same advantages, the same per-experiment stats, and logs nothing new
    out2 = m._lab_accum_eligible(set(), 0)
    assert {m._ACCUM_SEG_TRIAL[s[0]["id"]]: a for s, a in out2} == adv
    assert {k: v["calls"] for k, v in m._STATS.items()} == st and capsys.readouterr().out == ""
    assert st[f"{trials[1]}-0"] == 5 and f"{trials[3]}-0" not in st      # capture gap: no stats, no line
    assert f"accum exp {trials[1]} " in log and "segments=1" in log and f"accum exp {trials[3]} " not in log
    R = [q(0.1 * (i + 1)) for i in range(7)]                         # all 7 finished, all within the window
    assert adv[trials[0]] == pytest.approx(R[0] - sum(R[1:]) / 6)


def test_index_restart_skips_parsing(world, monkeypatch):
    m, trials = world
    got, _ = new_scan(m, set(), 0)
    index = m._SEG_INDEX
    assert index is not None and index.is_file()
    rows = [json.loads(x) for x in index.read_text().splitlines()]
    assert {r["trial"] for r in rows} == set(trials) - {trials[4]}
    every = {sid for r in rows if r["meta"] for sid, *_ in r["meta"]["segs"]}
    with open(index, "a") as fh:
        fh.write('{"v": 1, "trial": "x", "ke')                           # a torn last line is ignored
    sys.modules.pop("src.trainer.spool_rollout", None)                  # restart
    m2 = importlib.import_module("src.trainer.spool_rollout")
    monkeypatch.setattr(m2, "MAX_STALENESS", "2"); monkeypatch.setattr(m2, "MAX_TOKENS", 12)
    assert set(m2._SEG_META) == set(trials) - {trials[4]}
    reads = []
    orig = m2._accum_read
    m2._accum_read = lambda *x: (reads.append(x[0]), orig(*x))[1]
    got2, _ = new_scan(m2, every, 0)                                    # all consumed: nothing to read
    assert got2 == [] and reads == []
    got3, _ = new_scan(m2, set(), 0)                                    # all eligible again: read on demand
    assert got3 == got and set(reads) == {t for t, _ in got}


def test_index_off(sr, monkeypatch):
    monkeypatch.setenv("SPOOL_SEG_INDEX", "off")
    sys.modules.pop("src.trainer.spool_rollout", None)
    m = importlib.import_module("src.trainer.spool_rollout")
    assert m._SEG_INDEX is None
    make_exp(sr._root, f"{COMP}__1", 0, 0.5); make_exp(sr._root, f"{COMP}__2", 0, 0.4)
    make_exp(sr._root, f"{COMP}__3", 1, 0.3)
    assert len(m._lab_accum_eligible(set(), 0)) == 3
    assert not list(sr._root.parent.glob("accum_seg_index*"))


def test_merge_record_deletes_snapshot_in_background(tmp_path):
    from src.rollout import dispatch
    run = tmp_path / "run"
    (run / "records" / "toy").mkdir(parents=True)
    (run / "trials" / "toy__1").mkdir(parents=True)
    snap = run / "record_snapshots" / "toy__1" / "e1"
    snap.mkdir(parents=True); (snap / "f").write_text("x")
    (run / "endpoint.env").write_text("")
    fut = dispatch.merge_record("toy__1", SimpleNamespace(run_dir=run, jobs_dir=run / "trials"))
    fut.result(timeout=30)
    assert not (run / "record_snapshots" / "toy__1").exists()
