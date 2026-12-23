"""The credit layer's pure functions (docs/accum/DESIGN.md §3, docs/labsel/DESIGN.md): an experiment's facts, the
peer / frontier advantage terms, the selector's advantage. Rewards are the task verifier's (rewards.py); nothing here
maps a score to a reward.

Experiment e (one trial on one task, started from a snapshot of the task's record holding t(e) records):
  R(e) = the verifier's reward of e's SUBMITTED file on the reward split (SPOOL_LAB_REWARD_SPLIT: val | test), or the
         no-submission value SPOOL_LAB_NOVAL_R (no submission, an unverified record, a file invalid on test, or a COPY:
         sha256 equal to a record of e's snapshot, or validation AND test score both equal to one; with LAB_VALIDATE=off
         sha256 or an equal test score). Optional bonus SPOOL_LAB_FRONTIER_BONUS if R(e) beats its snapshot's best R.
  A(e) = (1 - alpha) * peer + alpha * F   (normalized terms when SPOOL_LAB_NORMALIZE; alpha 0 = accum1)
  peer = R(e) - mean R of e's PEERS = the task's other FINISHED experiments with |t(e') - t(e)| <= W (SPOOL_LAB_WINDOW,
         default SPOOL_MAX_STALENESS); trainable once it has >= SPOOL_LAB_MIN_PEERS peers, or SPOOL_LAB_PEER_TIMEOUT
         after it finished with fewer (baseline: mean R of the task's last SPOOL_LAB_FALLBACK_N finished experiments).
  F    = max(0, R(e) - R_frontier) (normalized: / (1 - R_frontier)), R_frontier from the rewards of e's snapshot.
Selector trial: A_sel = SPOOL_SEL_WEIGHT * [R_test(nominee) - R_test(best-validation candidate)], no nomination
SPOOL_SEL_NONOM_A.
"""
from __future__ import annotations

import hashlib
import hmac
import re

from src.rollout.accum_verifier.grade_experiments import to_score

EXP_TAG = "exp"
_SIGNED = re.compile(r"score=(\S+)\s+sig=([0-9a-f]{16})$")


def verify_signed(comp: str, line: str | None, key: bytes | None) -> float | None:
    """The score of a `validate` line if its HMAC signature verifies against the task's score key, else None."""
    m = _SIGNED.match(line or "")
    if not m or key is None:
        return None
    want = hmac.new(key, f"{comp}:{m.group(1)}".encode(), hashlib.sha256).hexdigest()[:16]
    return to_score(m.group(1)) if hmac.compare_digest(m.group(2), want) else None


def accum_raw(comp: str, traj: dict, grade: dict, private: dict, split: str, validate: bool, verify, rewards) -> dict:
    """Facts about one finished experiment. verify(comp, signed line) -> score | None; rewards: rewards.VerifierRewards.

    test        the raw score on `split` that earns a reward (None if it earns the no-submission value; the key keeps
                its historical name), why = the reason
    r           the verifier's reward on `split` (None if it earns the no-submission value, or the grade has none)
    snap_tests  raw scores of the snapshot's records on `split`; snap_r their verifier rewards
    mon_val, mon_test, r_val, r_test   the submitted file's raw scores and rewards per split (overfitting monitor)
    missing     why a needed reward is missing (a grade written before the verifier wrote rewards), else None
    """
    tests = grade.get("experiments") or {}
    store = [r for r in traj.get("store") or [] if r.get("status") == "submitted"]
    rec = store[0] if store else None
    out = {"test": None, "r": None, "why": "", "snap_tests": [], "snap_r": [], "split": split, "missing": None,
           "auto": bool(rec and rec.get("auto_submitted"))}
    earlier = []
    for r in traj.get("archive") or []:
        p = private.get(r.get("id")) or {}
        x2 = to_score(p.get("test_score")) if p.get("test_valid") else None
        earlier.append((r.get("sha256"), to_score(r.get("score")), x2))
        v2 = x2 if split == "test" else (to_score(r.get("score")) if r.get("status") == "submitted" else None)
        if v2 is not None:
            out["snap_tests"].append(v2)
            rr = rewards.record(comp, p, val_score=r.get("score"))
            if rr is None:
                out["missing"] = out["missing"] or f"snapshot record {r.get('id')} has no verifier reward"
            else:
                out["snap_r"].append(rr[split])
    t = tests.get((rec or {}).get("tag") or EXP_TAG) or {}
    # Overfitting monitor (host-side only): the submitted file's validation and test scores, whatever the reward split.
    out["mon_val"] = verify(comp, rec.get("signed")) if rec is not None and validate else None
    out["mon_test"] = to_score(t.get("score")) if rec is not None and t.get("valid") else None
    er = rewards.experiment(comp, {**t, "_val": out["mon_val"]}) if rec is not None else None
    out["r_val"] = er["val"] if er and out["mon_val"] is not None else None
    out["r_test"] = er["test"] if er and out["mon_test"] is not None else None
    if rec is None:
        out["why"] = "no submission"
    elif validate and verify(comp, rec.get("signed")) is None:
        out["why"] = "unverified signature"
    elif not t.get("valid") or to_score(t.get("score")) is None:
        out["why"] = "invalid on test"
    else:
        x, val, sha = to_score(t["score"]), to_score(rec.get("score")), rec.get("sha256")
        if validate:
            copy = any((sha and h2 == sha) or (val is not None and v2 == val and x2 is not None and x2 == x)
                       for h2, v2, x2 in earlier)
        else:
            copy = any((sha and h2 == sha) or (x2 is not None and x2 == x) for h2, v2, x2 in earlier)
        if copy:
            out["why"] = "copy of an earlier record"
        else:
            out["test"] = x if split == "test" else verify(comp, rec.get("signed"))
            if er is None:
                out["missing"] = out["missing"] or "grade.json has no verifier reward"
            else:
                out["r"] = er[split]
    return out


def auto_discount(r: float, factor: float, noval: float) -> float:
    """SPOOL_LAB_AUTO_SUBMIT_R_FACTOR: scale an auto-submitted experiment's R toward the no-submission value
    (factor 1 = no change, 0 = rewarded as no submission)."""
    return noval + factor * (r - noval)


def experiment_reward(raw: dict, cfg) -> float:
    """R(e) from its facts: the verifier's reward, or the no-submission value; auto-submit factor; frontier bonus."""
    r = cfg.noval_r if raw["test"] is None else raw["r"]
    if raw.get("auto") and raw["test"] is not None and cfg.auto_r_factor != 1.0:
        r = auto_discount(r, cfg.auto_r_factor, cfg.noval_r)
    snap = raw["snap_r"]
    if cfg.frontier_bonus and raw["test"] is not None and snap and r > max(snap):
        r += cfg.frontier_bonus
    return r


def frontier_ref(trial: str, snap: list[float], ref: str, k: int) -> float | None:
    """R_frontier for an experiment from its snapshot's rewards (None if the snapshot holds no scored record)."""
    if not snap:
        return None
    if ref == "best":
        return max(snap)
    if ref == "randk":
        import random, zlib
        rng = random.Random(zlib.crc32(trial.encode()))
        return max(rng.sample(sorted(snap), min(k, len(snap))))
    if ref == "topk":
        s = sorted(snap, reverse=True)
        return s[min(k, len(s)) - 1]
    raise ValueError(ref)


def frontier_term(r: float, ref_value: float | None, scored: bool, normalize: bool) -> float:
    """max(0, R(e) - R_frontier), or with normalization that gain / (1 - R_frontier) (share of the headroom closed,
    in [0, 1]); 0 without a scored submission, an empty snapshot or no headroom."""
    if not scored or ref_value is None:
        return 0.0
    gain = max(0.0, r - ref_value)
    if not normalize:
        return gain
    head = 1.0 - ref_value
    return min(1.0, gain / head) if head > 1e-9 else 0.0


def combine_advantage(a_peer: float, f: float, alpha: float, normalize: bool, noval: float) -> float:
    """(1 - alpha) * peer + alpha * frontier; with normalization the peer term is divided by the R range
    (1 - min(0, noval)) so it lies in [-1, 1] like the frontier term's [0, 1]."""
    if normalize:
        a_peer = a_peer / (1.0 - min(0.0, noval))
    return (1.0 - alpha) * a_peer + alpha * f


def peer_term(e: dict, done: list[dict], now: float, R: dict, window: int, min_peers: int, peer_timeout: float,
              fallback_n: int, force: bool = False) -> tuple | None:
    """(peer advantage, case, peer trials) of one finished experiment e ({trial, t, finished}) among `done`, the
    finished experiments of its task in a fixed order (e itself may be among them: it is left out), or None while it
    is undecided at `now` (fewer than SPOOL_LAB_MIN_PEERS peers and SPOOL_LAB_PEER_TIMEOUT not yet passed).

    force: decide anyway (the platoon estimator's assign, which never waits): an experiment short of peers before its
    timeout gets the fallback baseline, under the case "early-fallback" / "early-fallback-empty"."""
    others = [p for p in done if p["trial"] != e["trial"]]
    peers = [p for p in others if abs(p["t"] - e["t"]) <= window]
    if len(peers) >= max(1, min_peers):
        return (R[e["trial"]] - sum(R[p["trial"]] for p in peers) / len(peers), "peers", [p["trial"] for p in peers])
    timed_out = now - e["finished"] >= peer_timeout
    if not (timed_out or force):
        return None
    last = sorted(others, key=lambda p: p["finished"])[-fallback_n:]
    base = sum(R[p["trial"]] for p in last) / len(last) if last else 0.0
    case = "fallback" if last else "fallback-empty"
    return (R[e["trial"]] - base, case if timed_out else f"early-{case}", [p["trial"] for p in last])


def accum_advantages(exps: list[dict], now: float, R: dict, window: int, min_peers: int, peer_timeout: float,
                     fallback_n: int) -> dict:
    """trial -> (peer advantage, case, peer trials) for every experiment trainable at time `now` (peer_term over each
    task's experiments finished by `now`, in the order of `exps`)."""
    by_task: dict[str, list[dict]] = {}
    for e in exps:
        by_task.setdefault(e["task"], []).append(e)
    out = {}
    for task, es in by_task.items():
        done = [e for e in es if e["finished"] <= now]
        for e in done:
            got = peer_term(e, done, now, R, window, min_peers, peer_timeout, fallback_n)
            if got is not None:
                out[e["trial"]] = got
    return out


def sel_advantage(nominee: str | None, cands: list[str], r_test: dict, weight: float,
                  nonom: float) -> tuple[float, str]:
    """(A_sel, case) for one selection. cands: candidate ids, best validation score first; r_test: id -> R_test."""
    if not cands or nominee is None or nominee not in cands:
        return nonom, "no-nomination"
    return weight * (r_test[nominee] - r_test[cands[0]]), ("agree" if nominee == cands[0] else "differ")
