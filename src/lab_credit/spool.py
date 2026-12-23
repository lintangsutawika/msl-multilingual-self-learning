"""The forwarder's spool (one jsonl record per model call; src/relay/node_forwarder.py) as training segments.

A segment is a run of calls whose token streams extend each other (the next prompt is the previous prompt + response
+ tool output); it becomes one training sequence (a MILES Sample, a Tinker datum). A break (e.g. the agent condensed
its history) starts a new one. Same rule as platoon's trajectory_to_data (_is_prefix on the accumulated sequence).

SpoolScan is the incremental scan for lab_accum (accum1: every poll re-read and re-parsed EVERY trainable experiment's
spool file -- 16k files / 199 GB by the end -- although only the few with an unconsumed, fresh segment can be trained;
perf/rollout_time grew linearly to ~2,800 s per step). A finished experiment's spool file does not change, so each file
is parsed once per (size, mtime) and reduced to per-segment facts: first call id, aligned (all calls have aligned
logprobs and response tokens), sequence length, lowest weight_version. Each poll filters these facts (consumed,
alignment, SPOOL_MAX_TOKENS, staleness) and holds the parsed calls only of experiments that still have an eligible
segment (re-read when one becomes eligible again, e.g. a lower step). The facts are also appended to the index file
(SPOOL_SEG_INDEX, default <SPOOL_STATE dir>/accum_seg_index.jsonl; "off" = memory only), so a restarted trainer does not
re-read the whole spool.
"""
from __future__ import annotations

import json
import os
import stat as stat_mod
from pathlib import Path

SEG_INDEX_V = 1


def extends(prev: dict, nxt: dict) -> bool:
    """True if nxt's prompt is prev's prompt + response + (tool output ...)."""
    head = list(prev["prompt_token_ids"]) + list(prev["response_token_ids"])
    return nxt["prompt_token_ids"][: len(head)] == head


def segments(calls: list[dict], cap: int | None = None) -> list[list[dict]]:
    """Split calls (sorted by ts) into runs whose token streams extend each other.

    cap (SPOOL_SEG_CAP_SPLIT=1: SPOOL_MAX_TOKENS): a call that extends its segment but would take the segment's
    sequence past cap starts a new segment instead. A segment's sequence is its LAST call's prompt + response, so
    without this a long TITO stream (one segment per experiment) loses ALL its calls to the SPOOL_MAX_TOKENS filter
    once it crosses the cap; with it the calls up to the cap stay one trainable segment and only the calls whose own
    context is over the cap (untrainable without context parallelism) are left over."""
    segs: list[list[dict]] = []
    for c in calls:
        if segs and extends(segs[-1][-1], c) and (cap is None or len(c["prompt_token_ids"]) +
                                                 len(c["response_token_ids"] or []) <= cap):
            segs[-1].append(c)
        else:
            segs.append([c])
    return segs


def seq_len(seg: list[dict]) -> int:
    return len(seg[-1]["prompt_token_ids"]) + len(seg[-1]["response_token_ids"])


def aligned(seg: list[dict]) -> bool:
    """Every call has its response tokens and logprobs aligned to them (trainable)."""
    return all(c.get("ids_logprobs_aligned") and c.get("response_token_ids") for c in seg)


def min_version(seg: list[dict]) -> int | None:
    vs = [c["weight_version"] for c in seg if c.get("weight_version") is not None]
    return min(vs) if vs else None


def read_calls(f: Path) -> list[dict]:
    """A spool file's records (a partly written last line is skipped)."""
    recs = []
    for line in f.read_text().splitlines():
        try:
            recs.append(json.loads(line))
        except Exception:
            continue
    return recs


def spool_facts(calls: list[dict], cap: int | None = None) -> tuple[dict, list[list[dict]]]:
    """(facts, segments) of a trial's calls (sorted by ts). Facts: first call id, call count and per segment
    [first call id, aligned, sequence length (None unless aligned), lowest weight_version (None if none)]. Pure."""
    segs = segments(calls, cap)
    rows = []
    for s in segs:
        ok = aligned(s)
        rows.append([s[0]["id"], ok, seq_len(s) if ok else None, min_version(s)])
    return {"first": calls[0]["id"], "calls": len(calls), "segs": rows}, segs


class SpoolScan:
    """Cached per-trial segment facts and, while one of a trial's segments is eligible, its parsed segments."""

    def __init__(self, spool_dir: Path, index: Path | None, seg_ok, log=print, cap: int | None = None):
        """seg_ok(row, consumed, step) -> bool: the segment filter on a facts row. cap: see segments()."""
        self.spool_dir, self.index, self.seg_ok, self.log, self.cap = spool_dir, index, seg_ok, log, cap
        self.meta: dict[str, tuple] = {}   # trial -> ((size, mtime_ns), facts or None = skip: empty / capture_gap)
        self.recs: dict[str, tuple] = {}   # trial -> ((size, mtime_ns), [segments]) while a segment is eligible
        if index is not None:
            try:
                with open(index) as fh:
                    for line in fh:
                        try:
                            x = json.loads(line)
                            if x.get("v") == SEG_INDEX_V:
                                self.meta[x["trial"]] = (tuple(x["key"]), x["meta"])
                        except Exception:
                            continue  # a partly written last line
            except OSError:
                pass

    # --- the source: one spool file per trial (TrialScan, src/lab_credit/trials.py, overrides these two) -------------
    def source(self, trial: str):
        """(cache key, handle) of the trial's calls, or None if there are none (no file)."""
        f = self.spool_dir / f"{trial}.jsonl"
        try:
            st = f.stat()
        except OSError:
            return None
        if not stat_mod.S_ISREG(st.st_mode):
            return None
        return (st.st_size, st.st_mtime_ns), f

    def load(self, handle) -> list[dict]:
        """The trial's call records, in file order (a capture gap is a {"capture_gap": true} record)."""
        return read_calls(handle)

    def calls(self, trial: str) -> list[dict] | None:
        """All of a trial's calls sorted by ts, or None if it has none or a capture gap (selectors)."""
        src = self.source(trial)
        if src is None:
            return None
        recs = self.load(src[1])
        if not recs or any(r.get("capture_gap") for r in recs):
            return None
        return sorted(recs, key=lambda r: r.get("ts", 0))

    def read(self, trial: str, f, key: tuple):
        """Parse a trial's calls; record its facts (memory + index). Returns (facts or None, segments or None)."""
        recs = self.load(f)
        meta = segs = None
        if recs and not any(r.get("capture_gap") for r in recs):
            meta, segs = spool_facts(sorted(recs, key=lambda r: r.get("ts", 0)), self.cap)
        if self.meta.get(trial) != (key, meta):
            self.meta[trial] = (key, meta)
            if self.index is not None:
                try:
                    with open(self.index, "a") as fh:
                        fh.write(json.dumps({"v": SEG_INDEX_V, "trial": trial, "key": list(key), "meta": meta}) + "\n")
                except OSError as e:
                    self.log(f"accum: cannot append to {self.index}: {e}")
        return meta, segs

    def eligible(self, trial: str, consumed: set[str], step: int):
        """(facts, eligible segments in trial order) of a trial, or None if its spool file is missing, empty or has a
        capture gap. Parses the file only if it is new or changed, or if a segment is eligible and its calls are not
        held from an earlier poll."""
        src = self.source(trial)
        if src is None:
            return None
        key, f = src
        segs = None
        cached = self.meta.get(trial)
        if cached is None or tuple(cached[0]) != key:
            meta, segs = self.read(trial, f, key)
        else:
            meta = cached[1]
        if meta is None:
            self.recs.pop(trial, None)
            return None
        want = [i for i, row in enumerate(meta["segs"]) if self.seg_ok(row, consumed, step)]
        if not want:
            self.recs.pop(trial, None)  # nothing trainable now: keep the facts only
            return meta, []
        if segs is None:
            held = self.recs.get(trial)
            if held is not None and held[0] == key:
                segs = held[1]
            else:
                meta, segs = self.read(trial, f, key)
                if meta is None:
                    self.recs.pop(trial, None)
                    return None
                want = [i for i, row in enumerate(meta["segs"]) if self.seg_ok(row, consumed, step)]
                if not want:
                    self.recs.pop(trial, None)
                    return meta, []
        self.recs[trial] = (key, segs)
        return meta, [segs[i] for i in want]


def load_consumed(path: Path) -> set[str]:
    try:
        return set(json.loads(path.read_text()))
    except Exception:
        return set()


def save_consumed(path: Path, consumed: set[str]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(consumed)))
    os.replace(tmp, path)
