"""The experience service's storage (docs/agents/EXPERIENCE_AND_CREDIT.md §3.2, §3.5-§3.7).

`Storage` is the interface the service, the clients and the replays use; `SqliteStore` is its implementation (Postgres
can replace it behind the same methods). One process opens it (the service), so there is one writer:

    <root>/experience.sqlite         metadata and state (WAL, exclusive locking, synchronous FULL): runs, experiences,
                                     step index rows (offsets into the payload files), claims, lessons, credit log
    <root>/payload/<run>/<exp>.steps the token payloads: append-only compressed frames, one per model call, the prompt
                                     stored as a delta (src/experience/payload.py)
    <root>/runs/<run>/token          the run's bearer token (0600; the database keeps only its sha256)
    <root>/admin_token               the admin token (0600)
    <root>/lessons/<id>.md           OPCD lessons by content id

Status machine of an experience: ingested (opened, steps) -> rewarded (outcome) -> ready (`ready_at`, the first take
that found it ready) -> claimed -> consumed, the last two per consumer (claims). A claim is a LEASE (`lease_until`):
the frontend renews its leases while it lives and marks a claim consumed only once a durable platoon checkpoint covers
its group (trained, or kept to be trained after a resume); a lease that expires, or that a restarted frontend releases,
returns the experience to ready. Every transition is one transaction; a live claim is exactly one per (run, consumer,
experience).

Durability: a step write appends its frames and fsyncs the payload file, then commits the index rows (synchronous
FULL), then acknowledges. A crash between the two leaves bytes past the indexed end; the file is truncated to the
indexed end when it is next opened for writing, and the client's retry (idempotent by seq / call id) writes them again.

Memory holds only caches (peer pools per task, the last full sequence of experiences being written), rebuilt from the
database on demand. Experience ids are the forwarder sessions (<trial>, or <trial>.<tag> in lab mode). The store keeps
raw facts only; rewards, peers and advantages are the estimators' (src/credit).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from . import payload as P

STATUSES = ("scored", "invalid", "error", "timeout", "cancelled")
KINDS = ("experiment", "selector", "episode")
READY_POLICIES = ("immediate", "lab_peers")
CLAIM_STATUSES = ("claimed", "consumed")
EPISODE_KEYS = ("group", "wave", "slot", "visit")   # what an agent says of its episode's place (informational)
DEFAULT_LEASE_S = 1800.0
_SAFE = re.compile(r"[^A-Za-z0-9_.-]")

RUN_DEFAULTS = {
    "version_shift": 0,          # recorded engine label + shift = steps trained (Trainer: -1), lab_credit's eff_version
    "critic_only_steps": 0,
    "max_staleness": None,       # platoon's train.max_staleness (the handshake checks it)
    "ready_policy": "immediate",
    "ready_options": {},         # lab_peers: window, min_peers, peer_timeout
    "peer_runs": [],             # other runs whose experiences count as peers (explicit)
    "kinds": list(KINDS),
    "clock": "server",           # "client": take / peers accept a client 'now' (replays only)
    "codec": None,               # payload codec: zstd | zlib (None: zstd when importable)
    "group_options": {},         # task groups (src/experience/groups.py GroupRule): size, min_finished,
                                 # straggler_grace_s, max_s; {} = no groups (every experience is claimed on its own)
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (run TEXT PRIMARY KEY, config TEXT, token_sha TEXT, policy_version INTEGER,
    version_at REAL, created_at REAL);
CREATE TABLE IF NOT EXISTS experiences (run TEXT, exp TEXT, task TEXT, kind TEXT, t INTEGER, record_ids TEXT,
    agent TEXT, status TEXT, opened_at REAL, n_steps INTEGER DEFAULT 0, first_ts REAL, max_wv INTEGER,
    end_json TEXT, capture_gap INTEGER DEFAULT 0, outcome TEXT, outcome_status TEXT, finished_at REAL, reward REAL,
    ready_at REAL, payload_end INTEGER DEFAULT 0, PRIMARY KEY (run, exp));
CREATE INDEX IF NOT EXISTS exp_task ON experiences (run, task);
CREATE INDEX IF NOT EXISTS exp_ready ON experiences (run, outcome_status, first_ts);
CREATE TABLE IF NOT EXISTS steps (run TEXT, exp TEXT, seq INTEGER, call_id TEXT, ts REAL, wv INTEGER,
    aligned INTEGER, n_prompt INTEGER, n_resp INTEGER, off INTEGER, len INTEGER, keyframe INTEGER,
    PRIMARY KEY (run, exp, seq));
CREATE TABLE IF NOT EXISTS claims (run TEXT, consumer TEXT, exp TEXT, status TEXT, taken_at REAL,
    policy_version INTEGER, lease_until REAL, at REAL, n_claims INTEGER DEFAULT 1, PRIMARY KEY (run, consumer, exp));
CREATE TABLE IF NOT EXISTS lessons (id TEXT PRIMARY KEY, scope TEXT, meta TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS credit_log (run TEXT, consumer TEXT, exp TEXT, rec TEXT, at REAL,
    PRIMARY KEY (run, consumer, exp));
CREATE TABLE IF NOT EXISTS groups (run TEXT, grp TEXT, task TEXT, size INTEGER, opened_at REAL, meta TEXT,
    state TEXT DEFAULT 'open', closed_at REAL, reason TEXT, kept INTEGER, deadline REAL, ready_at REAL,
    final INTEGER DEFAULT 0,
    PRIMARY KEY (run, grp));
CREATE INDEX IF NOT EXISTS grp_final ON groups (run, final);
CREATE TABLE IF NOT EXISTS group_members (run TEXT, grp TEXT, exp TEXT, wave INTEGER, slot INTEGER, visit INTEGER,
    state TEXT DEFAULT 'running', launched_at REAL, ended_at REAL, exit INTEGER, straggled_at REAL, cancelled_at REAL,
    PRIMARY KEY (run, exp));
CREATE INDEX IF NOT EXISTS gm_grp ON group_members (run, grp);
CREATE INDEX IF NOT EXISTS grp_ready ON groups (run, state, ready_at);
CREATE TABLE IF NOT EXISTS group_claims (run TEXT, consumer TEXT, grp TEXT, rep TEXT, PRIMARY KEY (run, consumer, grp));
"""


class StoreError(Exception):
    status = 400


class NotFound(StoreError):
    status = 404


class Conflict(StoreError):
    status = 409


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def safe_name(name: str) -> str:
    """A file name for an id: itself when it is plain, else a readable prefix + its hash."""
    if not _SAFE.search(name) and name not in (".", "..") and len(name) < 200:
        return name
    return _SAFE.sub("_", name)[:80] + "-" + _sha(name)[:16]


def eff_version(v: int, shift: int, critic_only: int = 0) -> int:
    """lab_credit.LabConfig.eff_version: an engine label as steps trained."""
    return max(int(v) + int(shift), int(critic_only), 0)


def _j(x) -> str | None:
    return None if x is None else json.dumps(x, separators=(",", ":"), sort_keys=True)


def _uj(s):
    return None if s is None else json.loads(s)


class Storage:
    """The interface of the experience store (what service.py, client.LocalClient and the replays call)."""

    admin_token: str

    def create_run(self, run: str, config: dict | None = None) -> str: ...
    def authorized(self, run: str, token: str | None, *, read_runs: Iterable[str] = ()) -> bool: ...
    def run_view(self, run: str) -> dict: ...
    def set_version(self, run: str, version: int) -> None: ...
    def open_exp(self, run: str, exp: str, meta: dict) -> dict: ...
    def add_steps(self, run: str, exp: str, steps: list[dict]) -> dict: ...
    def end_exp(self, run: str, exp: str, n_steps: int, ended_by: str | None = None, capture_gap: bool = False) -> dict: ...
    def set_outcome(self, run: str, exp: str, outcome: dict, meta: dict | None = None) -> dict: ...
    def read_steps(self, run: str, exp: str) -> list[dict]: ...
    def view(self, run: str, exp: str, tokens: bool = False) -> dict: ...
    def experiences(self, run: str, task=None, kind=None, status=None, finished_before=None) -> list[dict]: ...
    def ready(self, run: str, consumer: str, policy_version=None, now=None, kinds=None,
              prefer_kinds=None) -> list[str]: ...
    def take(self, run: str, consumer: str, n: int = 1, **kw) -> list[dict]: ...
    def renew(self, run: str, consumer: str, lease_s: float = DEFAULT_LEASE_S) -> int: ...
    def release(self, run: str, consumer: str, keep: Iterable[str] = ()) -> int: ...
    def wait_take(self, run: str, consumer: str, n: int, wait_s: float, **kw) -> list[dict]: ...
    def consumed(self, run: str, consumer: str, exps: list[str]) -> int: ...
    def peers(self, run: str, exp: str, consumer: str | None = None, as_of: float | None = None) -> dict: ...
    def put_lessons(self, text: str, scope: str = "*", meta: dict | None = None) -> str: ...
    def get_lessons(self, lid: str) -> dict: ...
    def find_lessons(self, scope: str) -> list[dict]: ...
    def log_credit(self, run: str, consumer: str, exp: str, rec: dict) -> bool: ...
    def close(self) -> None: ...


class SqliteStore(Storage):
    def __init__(self, root: str | Path, fsync: bool = True):
        self.root = Path(root)
        for d in ("payload", "runs", "lessons"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.fsync = fsync
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.db = sqlite3.connect(str(self.root / "experience.sqlite"), check_same_thread=False, isolation_level=None)
        # one process: exclusive locking (WAL then needs no shared memory, which Lustre does not give reliably)
        self.db.execute("PRAGMA locking_mode=EXCLUSIVE")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(f"PRAGMA synchronous={'FULL' if fsync else 'OFF'}")
        self.db.executescript(SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(experiences)")}
        if "attempt" not in cols:  # stores made before attempts
            self.db.execute("ALTER TABLE experiences ADD COLUMN attempt TEXT")
        gcols = {r[1] for r in self.db.execute("PRAGMA table_info(groups)")}
        if "ready_at" not in gcols:  # stores made before groups were held until close + grace
            self.db.execute("ALTER TABLE groups ADD COLUMN ready_at REAL")
        if "episode" not in cols:  # stores made before task groups: the agent's own group / wave / slot / visit
            self.db.execute("ALTER TABLE experiences ADD COLUMN episode TEXT")
        self.db.execute("BEGIN IMMEDIATE")  # take the exclusive lock now: a second service on this store fails here
        self.db.execute("COMMIT")
        self._run_cache: dict[str, dict] = {}
        self._peer_cache: dict[tuple[str, str], list[tuple[str, str, int | None, float]]] = {}
        self._fh: dict[tuple[str, str], Any] = {}
        self._last: dict[tuple[str, str], list[int]] = {}   # last full sequence per experience being written
        self.admin_token = self._admin_token()

    # ---- helpers -------------------------------------------------------------------------------------------------
    def _secret_file(self, path: Path, value: str) -> None:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(value + "\n")

    def _admin_token(self) -> str:
        p = self.root / "admin_token"
        if not p.exists():
            self._secret_file(p, secrets.token_urlsafe(32))
        return p.read_text().strip()

    def _tx(self):
        db = self.db

        class _T:
            def __enter__(s):
                db.execute("BEGIN IMMEDIATE")
                return db

            def __exit__(s, et, ev, tb):
                db.execute("ROLLBACK" if et else "COMMIT")
                return False
        return _T()

    def payload_path(self, run: str, exp: str) -> Path:
        return self.root / "payload" / safe_name(run) / f"{safe_name(exp)}.steps"

    def _payload_fh(self, run: str, exp: str, end: int):
        key = (run, exp)
        fh = self._fh.get(key)
        if fh is None:
            p = self.payload_path(run, exp)
            p.parent.mkdir(parents=True, exist_ok=True)
            fh = open(p, "ab")
            if fh.tell() != end:  # unacknowledged bytes from a crash (or a lost tail): back to the indexed end
                fh.truncate(end)
                fh.seek(end)
            self._fh[key] = fh
            if len(self._fh) > 256:
                for k in list(self._fh)[:64]:
                    if k != key:
                        self._fh.pop(k).close()
        return fh

    # ---- runs and auth -------------------------------------------------------------------------------------------
    def create_run(self, run: str, config: dict | None = None) -> str:
        if not run or _SAFE.search(run):
            raise StoreError(f"run id {run!r}: letters, digits, _ . - only")
        cfg = {**RUN_DEFAULTS, **(config or {})}
        unknown = sorted(set(cfg) - set(RUN_DEFAULTS))
        if unknown:
            raise StoreError(f"unknown run config keys {unknown}")
        if cfg["ready_policy"] not in READY_POLICIES:
            raise StoreError(f"ready_policy {cfg['ready_policy']!r}: one of {READY_POLICIES}")
        if cfg["codec"] is None:
            cfg["codec"] = P.default_codec()
        with self.lock:
            if self.db.execute("SELECT 1 FROM runs WHERE run=?", (run,)).fetchone():
                raise Conflict(f"run {run} exists")
            token = secrets.token_urlsafe(32)
            d = self.root / "runs" / run
            d.mkdir(parents=True, exist_ok=True)
            self._secret_file(d / "token", token)
            (d / "config.json").write_text(json.dumps(cfg, indent=1))
            with self._tx() as db:
                db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?)", (run, _j(cfg), _sha(token), None, None, time.time()))
            return token

    def run(self, run: str) -> dict:
        r = self._run_cache.get(run)
        if r is None:
            row = self.db.execute("SELECT config, token_sha FROM runs WHERE run=?", (run,)).fetchone()
            if row is None:
                raise NotFound(f"no run {run}")
            r = self._run_cache[run] = {"config": _uj(row[0]), "token_sha": row[1]}
        return r

    def authorized(self, run: str, token: str | None, *, read_runs: Iterable[str] = ()) -> bool:
        """The admin token, or the run's own token; for reads of other runs (peers), only runs it lists in peer_runs."""
        if not token:
            return False
        if secrets.compare_digest(token, self.admin_token):
            return True
        try:
            r = self.run(run)
        except NotFound:
            return False
        if not secrets.compare_digest(_sha(token), r["token_sha"]):
            return False
        return set(read_runs) <= set(r["config"].get("peer_runs") or []) | {run}

    def run_view(self, run: str) -> dict:
        r = self.run(run)
        pv = self.db.execute("SELECT policy_version FROM runs WHERE run=?", (run,)).fetchone()[0]
        return {"run": run, "config": r["config"], "policy_version": pv}

    def set_version(self, run: str, version: int) -> None:
        with self.lock:
            self.run(run)
            with self._tx() as db:
                cur = db.execute("SELECT policy_version FROM runs WHERE run=?", (run,)).fetchone()[0]
                if cur is not None and int(version) < cur:
                    raise Conflict(f"policy version {version} < {cur}")
                db.execute("UPDATE runs SET policy_version=?, version_at=? WHERE run=?", (int(version), time.time(), run))

    # ---- ingest --------------------------------------------------------------------------------------------------
    def _row(self, run: str, exp: str) -> sqlite3.Row:
        cur = self.db.cursor()
        cur.row_factory = sqlite3.Row
        row = cur.execute("SELECT * FROM experiences WHERE run=? AND exp=?", (run, exp)).fetchone()
        if row is None:
            raise NotFound(f"no experience {exp} in run {run}")
        return row

    def open_exp(self, run: str, exp: str, meta: dict) -> dict:
        kind = meta.get("kind") or "experiment"
        if kind not in KINDS:
            raise StoreError(f"kind {kind!r}: one of {KINDS}")
        with self.lock:
            self.run(run)
            got = self.db.execute("SELECT attempt, outcome FROM experiences WHERE run=? AND exp=?", (run, exp)).fetchone()
            if got is not None:
                old, outcome = got
                new = meta.get("attempt")
                if new is None or old is None or new == old:
                    return {"created": False}
                if outcome is not None:
                    raise Conflict(f"{exp}: attempt {new} after attempt {old} was already graded")
                self._reset(run, exp, new)  # a rerun (harbor job resume) of an attempt that never got an outcome
                return {"created": False, "reset": True}
            with self._tx() as db:
                ep = {k: meta[k] for k in EPISODE_KEYS if meta.get(k) is not None} or None
                db.execute("INSERT INTO experiences (run, exp, task, kind, t, record_ids, agent, status, opened_at, "
                           "attempt, episode) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (run, exp, meta.get("task"), kind, meta.get("t"), _j(meta.get("record_ids") or []),
                            meta.get("agent"), "ingested", time.time(), meta.get("attempt"), _j(ep)))
            self._peer_cache.pop((run, meta.get("task")), None)
            return {"created": True}

    def _reset(self, run: str, exp: str, attempt: str) -> None:
        """Drop an ungraded attempt's steps (a cancelled trial that Harbor reruns under the same name): the
        experience is the new attempt's alone."""
        fh = self._fh.pop((run, exp), None)
        if fh is not None:
            fh.close()
        self._last.pop((run, exp), None)
        with self._tx() as db:
            db.execute("DELETE FROM steps WHERE run=? AND exp=?", (run, exp))
            db.execute("UPDATE experiences SET attempt=?, n_steps=0, first_ts=NULL, max_wv=NULL, end_json=NULL, "
                       "capture_gap=0, payload_end=0, status='ingested', opened_at=? WHERE run=? AND exp=?",
                       (attempt, time.time(), run, exp))
        p = self.payload_path(run, exp)
        if p.exists():
            with open(p, "r+b") as f:
                f.truncate(0)

    def _last_full(self, run: str, exp: str, n: int) -> list[int] | None:
        """The previous call's prompt + completion (the delta base), from memory or the payload file."""
        if n == 0:
            return None
        key = (run, exp)
        if key not in self._last:
            steps = self.read_steps(run, exp)
            last = steps[-1]
            self._last[key] = list(last.get("prompt_token_ids") or []) + list(last.get("completion_token_ids") or [])
        return self._last[key]

    def add_steps(self, run: str, exp: str, steps: list[dict]) -> dict:
        with self.lock:
            row = self._row(run, exp)
            if row["end_json"] is not None:
                raise Conflict(f"{exp} has ended")
            n = row["n_steps"]
            have = {s: c for s, c in self.db.execute(
                "SELECT seq, call_id FROM steps WHERE run=? AND exp=? AND seq>=?",
                (run, exp, min([s.get("seq", 0) for s in steps if isinstance(s.get("seq"), int)] or [n]))).fetchall()}
            new = []
            for s in steps:
                seq = s.get("seq")
                if not isinstance(seq, int) or seq < 0:
                    raise StoreError("every step needs an int seq >= 0")
                if seq < n + len(new):
                    old = have.get(seq) if seq < n else new[seq - n].get("call_id")
                    if old != s.get("call_id"):
                        raise Conflict(f"{exp} step {seq}: call {s.get('call_id')} differs from {old}")
                    continue  # a retry
                if seq != n + len(new):
                    raise Conflict(f"{exp}: step {seq} after {n + len(new) - 1} (a gap)")
                new.append(s)
            if not new:
                return {"n": n, "added": 0}
            codec = self.run(run)["config"].get("codec") or P.default_codec()
            fh = self._payload_fh(run, exp, row["payload_end"])
            off = row["payload_end"]
            prev = self._last_full(run, exp, n)
            rows, max_wv = [], row["max_wv"]
            for s in new:
                key = s["seq"] % P.KEYFRAME == 0
                frame, prev = P.encode(s, prev, key, codec)
                fh.write(frame)
                wv = s.get("weight_version")
                rows.append((run, exp, s["seq"], s.get("call_id"), s.get("ts"), wv, int(bool(s.get("aligned"))),
                             len(s.get("prompt_token_ids") or []), len(s.get("completion_token_ids") or []),
                             off, len(frame), int(key)))
                off += len(frame)
                if wv is not None:
                    max_wv = wv if max_wv is None else max(max_wv, wv)
            fh.flush()
            if self.fsync:
                os.fsync(fh.fileno())
            first_ts = row["first_ts"] if row["first_ts"] is not None else new[0].get("ts")
            with self._tx() as db:
                db.executemany("INSERT INTO steps VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
                db.execute("UPDATE experiences SET n_steps=?, first_ts=?, max_wv=?, payload_end=? WHERE run=? AND exp=?",
                           (n + len(new), first_ts, max_wv, off, run, exp))
            self._last[(run, exp)] = prev
            return {"n": n + len(new), "added": len(new)}

    def end_exp(self, run: str, exp: str, n_steps: int, ended_by: str | None = None, capture_gap: bool = False) -> dict:
        with self.lock:
            row = self._row(run, exp)
            end = {"n_steps": int(n_steps), "ended_by": ended_by,
                   "capture_gap": bool(capture_gap) or int(n_steps) != row["n_steps"]}
            if row["end_json"] is not None:
                old = _uj(row["end_json"])
                if old["n_steps"] != end["n_steps"]:
                    raise Conflict(f"{exp} ended with {old['n_steps']} steps already")
                return old
            with self._tx() as db:
                db.execute("UPDATE experiences SET end_json=?, capture_gap=? WHERE run=? AND exp=?",
                           (_j(end), int(end["capture_gap"]), run, exp))
            self._last.pop((run, exp), None)
            fh = self._fh.pop((run, exp), None)
            if fh is not None:
                fh.close()
            return end

    def set_outcome(self, run: str, exp: str, outcome: dict, meta: dict | None = None) -> dict:
        st = outcome.get("status")
        if st not in STATUSES:
            raise StoreError(f"status {st!r}: one of {STATUSES}")
        if outcome.get("finished_at") is None:
            raise StoreError("outcome needs finished_at")
        o = {"status": st, "reason": outcome.get("reason"), "failure_kind": outcome.get("failure_kind"),
             "detail": outcome.get("detail"), "finished_at": float(outcome["finished_at"]),
             "facts": outcome.get("facts") or {}, "reward": outcome.get("reward")}
        with self.lock:
            try:
                row = self._row(run, exp)
            except NotFound:  # an attempt that never called the model still has an outcome (a peer)
                self.open_exp(run, exp, meta or {})
                row = self._row(run, exp)
            if row["outcome"] is not None:
                if row["outcome"] != _j(o):
                    raise Conflict(f"{exp} has another outcome already")
                return {"created": False}
            with self._tx() as db:
                fields, vals = ["outcome=?", "outcome_status=?", "finished_at=?", "reward=?", "status=?"], \
                    [_j(o), st, o["finished_at"], o["reward"], "rewarded"]
                for k in ("t", "task"):  # the outcome may complete what the agent's open did not know
                    if meta and meta.get(k) is not None and row[k] is None:
                        fields.append(f"{k}=?")
                        vals.append(meta[k])
                if meta and meta.get("record_ids") and row["record_ids"] in (None, "[]"):
                    fields.append("record_ids=?")
                    vals.append(_j(meta["record_ids"]))
                db.execute(f"UPDATE experiences SET {', '.join(fields)} WHERE run=? AND exp=?", (*vals, run, exp))
            self._peer_cache.pop((run, row["task"]), None)
            if meta and meta.get("task"):
                self._peer_cache.pop((run, meta["task"]), None)
            self.changed.notify_all()
            return {"created": True}

    # ---- reads ---------------------------------------------------------------------------------------------------
    def read_steps(self, run: str, exp: str, upto: int | None = None) -> list[dict]:
        rows = self.db.execute("SELECT seq, off, len FROM steps WHERE run=? AND exp=? ORDER BY seq",
                               (run, exp)).fetchall()
        if upto is not None:
            rows = rows[:upto]
        if not rows:
            return []
        out, prev = [], None
        with open(self.payload_path(run, exp), "rb") as fh:
            for seq, off, ln in rows:
                fh.seek(off)
                step, prev = P.decode(fh.read(ln), prev)
                out.append(step)
        return out

    def _view_row(self, row, member: dict | None = None) -> dict:
        v = {"run": row["run"], "exp": row["exp"], "task": row["task"], "kind": row["kind"], "t": row["t"],
             "record_ids": _uj(row["record_ids"]), "agent": row["agent"], "status": row["status"],
             "n_steps": row["n_steps"], "first_ts": row["first_ts"], "end": _uj(row["end_json"]),
             "outcome": _uj(row["outcome"]), "ready_at": row["ready_at"]}
        # task groups: only for a member (or an episode that says where it belongs), so ungrouped views are as before
        ep = _uj(row["episode"]) if "episode" in row.keys() else None
        if member is not None:
            v["group"] = member
        elif ep:
            v["group"] = {"grp": ep.get("group"), "wave": ep.get("wave"), "slot": ep.get("slot"),
                          "visit": ep.get("visit"), "state": None}
        return v

    def _members(self, run: str, exps=None) -> dict[str, dict]:
        """exp -> its group membership {grp, wave, slot, visit, state, launched_at} (the dispatcher's registration)."""
        q, a = ("SELECT exp, grp, wave, slot, visit, state, launched_at FROM group_members WHERE run=?", [run])
        if exps is not None:
            exps = list(exps)
            if not exps:
                return {}
            q += f" AND exp IN ({','.join('?' * len(exps))})"
            a += exps
        return {r[0]: dict(zip(("grp", "wave", "slot", "visit", "state", "launched_at"), r[1:]))
                for r in self.db.execute(q, a).fetchall()}

    def view(self, run: str, exp: str, tokens: bool = False, facts: bool = True) -> dict:
        v = self._view_row(self._row(run, exp), self._members(run, [exp]).get(exp))
        if not facts and v["outcome"]:
            v["outcome"] = {k: x for k, x in v["outcome"].items() if k != "facts"}
        if tokens:
            v["steps"] = self.read_steps(run, exp)
        return v

    def experiences(self, run: str, task=None, kind=None, status=None, finished_before=None,
                    facts: bool = False) -> list[dict]:
        q, a = "SELECT * FROM experiences WHERE run=?", [run]
        for col, val in (("task", task), ("kind", kind), ("outcome_status", status)):
            if val is not None:
                q += f" AND {col}=?"
                a.append(val)
        if finished_before is not None:
            q += " AND finished_at<=?"
            a.append(finished_before)
        cur = self.db.cursor()
        cur.row_factory = sqlite3.Row
        rows = cur.execute(q + " ORDER BY first_ts", a).fetchall()
        mem = self._members(run) if self._has_groups(run) else {}
        out = [self._view_row(r, mem.get(r["exp"])) for r in rows]
        if not facts:
            for v in out:
                if v["outcome"]:
                    v["outcome"] = {k: x for k, x in v["outcome"].items() if k != "facts"}
        return out

    # ---- readiness, take, consumed -------------------------------------------------------------------------------
    def _peer_pool(self, run: str, task: str) -> list[tuple[str, str, int | None, float]]:
        """(run, exp, t, finished_at) of the peer-eligible experiences of a task: scored experiments of this run and
        its peer_runs (cached per task; invalidated by opens and outcomes)."""
        out = []
        for r in [run, *self.run(run)["config"].get("peer_runs", [])]:
            key = (r, task)
            if key not in self._peer_cache:
                self._peer_cache[key] = [(r, x, t, f) for x, t, f in self.db.execute(
                    "SELECT exp, t, finished_at FROM experiences e WHERE run=? AND task=? AND kind='experiment' "
                    "AND outcome_status='scored' AND NOT EXISTS (SELECT 1 FROM group_members g WHERE g.run=e.run "
                    "AND g.exp=e.exp AND g.state IN ('straggler','cancelled'))", (r, task)).fetchall()]
            out += self._peer_cache[key]
        return out

    def _lab_ready(self, run: str, exp: str, task: str, t, fin: float, now: float) -> bool:
        """The lab_peers ready policy COUNTS, it computes no credit: ready = >= min_peers finished peer-eligible
        experiments of the task with |t' - t| <= window (the frontend sets window = max_staleness, min_peers,
        peer_timeout), or peer_timeout elapsed since it finished. The estimator decides its case and never blocks."""
        opt = self.run(run)["config"]["ready_options"]
        window, min_peers = int(opt.get("window", 4)), int(opt.get("min_peers", 2))
        timeout = float(opt.get("peer_timeout", 3 * 3600))
        if now - fin >= timeout:
            return True
        if t is None:
            return False
        n = sum(1 for r, x, pt, pf in self._peer_pool(run, task)
                if (r, x) != (run, exp) and pf <= now and pt is not None and abs(pt - t) <= window)
        return n >= max(1, min_peers)

    def _stale(self, cfg: dict, max_wv, policy_version) -> bool:
        ms = cfg.get("max_staleness")
        if ms is None or policy_version is None or max_wv is None:
            return False
        return policy_version - eff_version(max_wv, cfg["version_shift"], cfg["critic_only_steps"]) > int(ms)

    def ready(self, run: str, consumer: str, policy_version=None, now=None, kinds=None,
              prefer_kinds=None) -> list[str]:
        """What this consumer may claim now, oldest first call first, by key: an ungrouped experience (its id) or a task
        group (its id). An ungrouped experience: a scored outcome, steps without a capture gap, not claimed by it, not
        wholly stale, and the run's ready policy. A task group (groups.py): kept and held until its ready time (close
        + grace, or every member ended), claimed once as all its trainable finished members. Marks ready_at the first
        time."""
        return [u["key"] for u in self.ready_claims(run, consumer, policy_version, now, kinds, prefer_kinds)]

    def _has_groups(self, run: str) -> bool:
        return self.db.execute("SELECT 1 FROM groups WHERE run=? LIMIT 1", (run,)).fetchone() is not None

    def ready_claims(self, run: str, consumer: str, policy_version=None, now=None, kinds=None,
                    prefer_kinds=None) -> list[dict]:
        """[{key, kind, exps, group}]: what ready() lists, each claimed as one (an experience, or a whole group)."""
        now = time.time() if now is None else now
        cfg = self.run(run)["config"]
        kinds = list(kinds or cfg["kinds"])
        grouped = self._has_groups(run)
        if grouped:
            self.tick_groups(run, now)
        rows = self.db.execute(
            f"SELECT exp, task, kind, t, finished_at, max_wv, ready_at, first_ts FROM experiences e WHERE run=? "
            f"AND outcome_status='scored' AND end_json IS NOT NULL AND capture_gap=0 AND n_steps>0 AND finished_at<=? "
            f"AND kind IN ({','.join('?' * len(kinds))}) AND NOT EXISTS (SELECT 1 FROM claims c WHERE c.run=e.run "
            f"AND c.consumer=? AND c.exp=e.exp AND (c.status='consumed' OR c.lease_until>?)) "
            + ("AND NOT EXISTS (SELECT 1 FROM group_members g WHERE g.run=e.run AND g.exp=e.exp) " if grouped else "")
            + "ORDER BY first_ts, exp",
            (run, now, *kinds, consumer, time.time())).fetchall()
        out, mark = [], []
        for exp, task, kind, t, fin, max_wv, ready_at, first_ts in rows:
            if self._stale(cfg, max_wv, policy_version):
                continue
            if cfg["ready_policy"] == "lab_peers" and kind == "experiment" and not self._lab_ready(run, exp, task, t,
                                                                                                   fin, now):
                continue
            out.append({"key": exp, "kind": kind, "exps": [exp], "group": None, "_ts": first_ts or 0.0})
            if ready_at is None:
                mark.append(exp)
        if grouped and "experiment" in kinds:
            ready_groups: dict[str, dict] = {}
            # a group is claimed whole, so one member (group_claims.rep, written at take) carries the group's claim:
            # taken, renewed, released and consumed together. Two primary-key lookups per closed group, whatever
            # its size and however many claims the run holds.
            cands = [g for (g,) in self.db.execute(
                "SELECT g.grp FROM groups g WHERE g.run=? AND g.state='closed' AND g.ready_at<=? AND NOT EXISTS "
                "(SELECT 1 FROM group_claims gc JOIN claims c ON c.run=gc.run AND c.consumer=gc.consumer AND "
                "c.exp=gc.rep WHERE gc.run=g.run AND gc.consumer=? AND gc.grp=g.grp AND (c.status='consumed' OR "
                "c.lease_until>?))", (run, now, consumer, time.time())).fetchall()]
            rows = []
            for i in range(0, len(cands), 500):
                part = cands[i:i + 500]
                rows += self.db.execute(
                    "SELECT m.grp, m.exp, e.first_ts, e.max_wv, e.ready_at FROM group_members m JOIN groups g ON "
                    "g.run=m.run AND g.grp=m.grp JOIN experiences e ON e.run=m.run AND e.exp=m.exp WHERE m.run=? AND "
                    f"m.grp IN ({','.join('?' * len(part))}) AND m.state IN ('running','ended') AND "
                    "e.kind='experiment' AND e.outcome_status='scored' AND e.end_json IS NOT NULL AND "
                    "e.capture_gap=0 AND e.n_steps>0 AND e.finished_at<=g.deadline ORDER BY m.grp, m.exp",
                    (run, *part)).fetchall()
            for grp, exp, first_ts, max_wv, ready_at in rows:
                if self._stale(cfg, max_wv, policy_version):
                    continue
                u = ready_groups.setdefault(grp, {"kind": "experiment", "exps": [], "group": grp, "_ts": first_ts or 0.0})
                u["exps"].append(exp)
                u["_ts"] = min(u["_ts"], first_ts or 0.0)
                if ready_at is None:
                    mark.append(exp)
            for grp, u in ready_groups.items():   # one claim per group (its lease expiring returns all of it)
                u["key"] = grp
                out.append(u)
            if ready_groups:
                out.sort(key=lambda u: (u["_ts"], u["key"]))
        if mark:
            with self._tx() as db:
                db.executemany("UPDATE experiences SET ready_at=?, status='ready' WHERE run=? AND exp=? AND ready_at IS NULL",
                               [(now, run, x) for x in mark])
        prefer = list(prefer_kinds or ())
        if prefer:  # e.g. selectors first: a short smoke trains them (stable: oldest first within a rank)
            out.sort(key=lambda u: prefer.index(u["kind"]) if u["kind"] in prefer else len(prefer))
        for u in out:
            u.pop("_ts", None)
        return out

    def _clock(self, run: str, now) -> float:
        if now is not None and self.run(run)["config"]["clock"] != "client":
            raise StoreError("this run takes the server's clock (config clock: client is for replays)")
        return time.time() if now is None else float(now)

    def take(self, run: str, consumer: str, n: int = 1, policy_version=None, kinds=None, now=None,
             exps: list[str] | None = None, tokens: bool = False, lease_s: float = DEFAULT_LEASE_S,
             prefer_kinds=None) -> list[dict]:
        """Claim up to n of what is ready (or exactly the listed experiences: replays) for this consumer: a lease of
        lease_s seconds (wall clock), one live claim per experience. Returns one manifest per claim: an ungrouped
        experience's manifest() as before, or a task group's group_manifest() (its members' manifests)."""
        with self.lock:
            now = self._clock(run, now)
            if policy_version is not None:
                pv = self.run_view(run)["policy_version"]
                if pv is None or policy_version > pv:
                    self.set_version(run, policy_version)
            if exps is None:
                ready = self.ready_claims(run, consumer, policy_version, now, kinds, prefer_kinds)[: max(0, int(n))]
            else:
                bad = [x for x in exps if not self.db.execute("SELECT 1 FROM experiences WHERE run=? AND exp=?",
                                                              (run, x)).fetchone()
                       or self.db.execute("SELECT 1 FROM claims WHERE run=? AND consumer=? AND exp=? AND "
                                          "(status='consumed' OR lease_until>?)",
                                          (run, consumer, x, time.time())).fetchone()]
                if bad:
                    raise Conflict(f"cannot claim {bad[:5]}: unknown or claimed")
                ready = [{"key": x, "exps": [x], "group": None} for x in exps]
            pick = [x for u in ready for x in u["exps"]]
            until = time.time() + float(lease_s)
            with self._tx() as db:
                db.executemany(
                    "INSERT INTO claims (run, consumer, exp, status, taken_at, policy_version, lease_until, at) "
                    "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT (run, consumer, exp) DO UPDATE SET status='claimed', "
                    "taken_at=excluded.taken_at, policy_version=excluded.policy_version, "
                    "lease_until=excluded.lease_until, at=excluded.at, n_claims=n_claims+1",
                    [(run, consumer, x, "claimed", now, policy_version, until, time.time()) for x in pick])
                db.executemany("INSERT OR REPLACE INTO group_claims (run, consumer, grp, rep) VALUES (?,?,?,?)",
                               [(run, consumer, u["group"], u["exps"][0]) for u in ready if u.get("group")])
            out = []
            for u in ready:
                if u["group"] is None:
                    out.append(self.manifest(run, u["exps"][0], tokens=tokens) | {"taken_at": now})
                else:
                    out.append(self.group_manifest(run, u["group"], u["exps"], tokens) | {"taken_at": now})
            return out

    def manifest(self, run: str, exp: str, tokens: bool = False) -> dict:
        """What a claim hands the frontend: the experience's ids, task, kind, t, versions, outcome summary (status,
        reason, reward, finished_at; no facts), and the token payload's file and frame offsets, which a frontend on
        the shared filesystem reads itself (payload.read_manifest); tokens=True adds the decoded steps (the fallback
        for a frontend without the filesystem)."""
        v = self.view(run, exp)
        o = v.pop("outcome") or {}
        v["outcome"] = {k: o.get(k) for k in ("status", "reason", "reward", "finished_at")}
        rows = self.db.execute("SELECT seq, off, len, wv FROM steps WHERE run=? AND exp=? ORDER BY seq",
                               (run, exp)).fetchall()
        v["versions"] = sorted({r[3] for r in rows if r[3] is not None})
        v["payload"] = {"path": str(self.payload_path(run, exp)), "frames": [[s, o_, l] for s, o_, l, _ in rows]}
        if tokens:
            v["steps"] = self.read_steps(run, exp)
        return v

    def group_manifest(self, run: str, grp: str, exps: list[str], tokens: bool = False) -> dict:
        """A task group's claim: {exp: its id, group, task, kind 'group', members: [manifest()], group_info}."""
        g = self.group_view(run, grp)
        return {"exp": grp, "group": grp, "task": g["task"], "kind": "group",
                "members": [self.manifest(run, x, tokens=tokens) for x in exps], "group_info": g}

    # ---- task groups (src/experience/groups.py): registration by the dispatcher, the rule, the cancel list ---------
    def _rule(self, run: str, size: int | None = None):
        from .groups import GroupRule

        o = dict(self.run(run)["config"].get("group_options") or {})
        if size is not None:
            o["size"] = int(size)
        return GroupRule.of(o)

    def register_group(self, run: str, grp: str, task: str, size: int | None = None, opened_at: float | None = None,
                       meta: dict | None = None) -> dict:
        """Open a task group (idempotent by id). size defaults to the run's group_options.size; a different size for
        an existing group is a conflict."""
        with self.lock:
            self.run(run)
            if not grp or _SAFE.search(grp):
                raise StoreError(f"group id {grp!r}: letters, digits, _ . - only")
            rule = self._rule(run, size)
            row = self.db.execute("SELECT task, size FROM groups WHERE run=? AND grp=?", (run, grp)).fetchone()
            if row is not None:
                if (row[0], row[1]) != (task, rule.size):
                    raise Conflict(f"group {grp} exists as ({row[0]}, size {row[1]})")
                return {"created": False}
            with self._tx() as db:
                db.execute("INSERT INTO groups (run, grp, task, size, opened_at, meta) VALUES (?,?,?,?,?,?)",
                           (run, grp, task, rule.size, time.time() if opened_at is None else float(opened_at),
                            _j(meta or {})))
            return {"created": True}

    def add_member(self, run: str, grp: str, exp: str, wave: int | None = None, slot: int | None = None,
                   visit: int | None = None, launched_at: float | None = None, state: str = "running") -> dict:
        """A slot's episode joins its wave's group (state running), or a slot skips the wave (state skipped: it
        reached the wave after the group had closed). Idempotent by exp."""
        if state not in ("running", "skipped"):
            raise StoreError(f"member state {state!r}: running | skipped")
        with self.lock:
            g = self.db.execute("SELECT size FROM groups WHERE run=? AND grp=?", (run, grp)).fetchone()
            if g is None:
                raise NotFound(f"no group {grp} in run {run}")
            old = self.db.execute("SELECT grp FROM group_members WHERE run=? AND exp=?", (run, exp)).fetchone()
            if old is not None:
                if old[0] != grp:
                    raise Conflict(f"{exp} is a member of {old[0]}")
                return {"created": False}
            n = self.db.execute("SELECT COUNT(*) FROM group_members WHERE run=? AND grp=?", (run, grp)).fetchone()[0]
            if n >= g[0]:
                raise Conflict(f"group {grp} has its {g[0]} members already")
            with self._tx() as db:
                db.execute("INSERT INTO group_members (run, grp, exp, wave, slot, visit, state, launched_at, ended_at) "
                           "VALUES (?,?,?,?,?,?,?,?,?)",
                           (run, grp, exp, wave, slot, visit, state, time.time() if launched_at is None else launched_at,
                            None if state == "running" else (time.time() if launched_at is None else launched_at)))
            self.changed.notify_all()
            return {"created": True}

    def member_ended(self, run: str, exp: str, at: float | None = None, exit_code: int | None = None) -> dict:
        """The dispatcher saw the member's trial exit (an outcome may follow, or never come)."""
        with self.lock:
            with self._tx() as db:
                n = db.execute("UPDATE group_members SET ended_at=COALESCE(ended_at, ?), exit=COALESCE(exit, ?), "
                               "state=CASE WHEN state='running' THEN 'ended' ELSE state END WHERE run=? AND exp=?",
                               (time.time() if at is None else at, exit_code, run, exp)).rowcount
            self.changed.notify_all()
            return {"n": n}

    def member_cancelled(self, run: str, exp: str, at: float | None = None) -> dict:
        """The dispatcher cancelled a straggler's trial (its sandbox is freed, its records retracted)."""
        with self.lock:
            with self._tx() as db:
                n = db.execute("UPDATE group_members SET state='cancelled', cancelled_at=? WHERE run=? AND exp=? AND "
                               "state='straggler'", (time.time() if at is None else at, run, exp)).rowcount
            return {"n": n}

    def tick_groups(self, run: str, now: float | None = None) -> list[str]:
        """Apply the rule to every group that is not final: close / drop, mark stragglers. Returns the stragglers
        marked now."""
        from .groups import Member, evaluate

        now = time.time() if now is None else now
        marked: list[str] = []
        with self.lock:
            groups = self.db.execute("SELECT grp, task, size, opened_at FROM groups WHERE run=? AND final=0",
                                     (run,)).fetchall()
            for grp, task, size, opened_at in groups:
                rows = self.db.execute(
                    "SELECT m.exp, m.state, m.ended_at, m.launched_at, e.finished_at, e.outcome_status, e.end_json, "
                    "e.capture_gap, e.n_steps, e.kind FROM group_members m LEFT JOIN experiences e ON e.run=m.run AND "
                    "e.exp=m.exp WHERE m.run=? AND m.grp=? ORDER BY m.exp", (run, grp)).fetchall()
                members = [Member(exp, st, fin, ost == "scored" and end is not None and not gap and (ns or 0) > 0
                                  and (kind or "experiment") == "experiment", ended, launched)
                           for exp, st, ended, launched, fin, ost, end, gap, ns, kind in rows]
                v = evaluate(self._rule(run, size), opened_at, members, now)
                if v.state == "open":
                    continue
                # final (never looked at again): every member over and every straggler's cancel acknowledged
                final = len(members) >= size and not v.stragglers and all(
                    m.state in ("ended", "skipped", "cancelled") or (m.state == "running" and m.finished_at is not None)
                    for m in members)
                with self._tx() as db:
                    db.execute("UPDATE groups SET state=?, closed_at=?, reason=?, kept=?, deadline=?, ready_at=?, final=? "
                               "WHERE run=? AND grp=?", (v.state, v.closed_at, v.reason, v.kept, v.deadline,
                                                         v.ready_at, int(final), run, grp))
                    for x in v.stragglers:
                        db.execute("UPDATE group_members SET state='straggler', straggled_at=? WHERE run=? AND exp=? "
                                   "AND state='running'", (now, run, x))
                if v.stragglers:
                    marked += v.stragglers
                    self._peer_cache.pop((run, task), None)
            return marked

    def group_actions(self, run: str, now: float | None = None) -> dict:
        """The dispatcher's poll: the stragglers to cancel (marked, not yet acknowledged) and the open groups (a slot
        skips a wave whose group is no longer open)."""
        with self.lock:
            self.tick_groups(run, now)
            cancel = [x for (x,) in self.db.execute("SELECT exp FROM group_members WHERE run=? AND state='straggler' "
                                                    "ORDER BY exp", (run,)).fetchall()]
            open_ = [g for (g,) in self.db.execute("SELECT grp FROM groups WHERE run=? AND state='open' ORDER BY grp",
                                                   (run,)).fetchall()]
            return {"cancel": cancel, "open": open_}

    def group_view(self, run: str, grp: str) -> dict:
        row = self.db.execute("SELECT task, size, opened_at, meta, state, closed_at, reason, kept, deadline, final, "
                              "ready_at FROM groups WHERE run=? AND grp=?", (run, grp)).fetchone()
        if row is None:
            raise NotFound(f"no group {grp} in run {run}")
        task, size, opened_at, meta, state, closed_at, reason, kept, deadline, final, ready_at = row
        members = []
        for exp, wave, slot, visit, st, launched, ended, straggled, cancelled, fin, ost, kind, first_ts in \
                self.db.execute("SELECT m.exp, m.wave, m.slot, m.visit, m.state, m.launched_at, m.ended_at, "
                                "m.straggled_at, m.cancelled_at, e.finished_at, e.outcome_status, e.kind, e.first_ts "
                                "FROM group_members m LEFT JOIN experiences e ON e.run=m.run AND e.exp=m.exp WHERE "
                                "m.run=? AND m.grp=? ORDER BY m.slot, m.exp", (run, grp)).fetchall():
            members.append({"exp": exp, "wave": wave, "slot": slot, "visit": visit, "state": st,
                            "launched_at": launched, "ended_at": ended, "straggled_at": straggled,
                            "cancelled_at": cancelled, "finished_at": fin, "status": ost, "kind": kind,
                            "first_ts": first_ts})
        starts = [m["launched_at"] for m in members if m["launched_at"] is not None and m["state"] != "skipped"]
        return {"grp": grp, "task": task, "size": size, "opened_at": opened_at, "meta": _uj(meta), "state": state,
                "closed_at": closed_at, "reason": reason, "kept": kept, "deadline": deadline, "ready_at": ready_at,
                "final": bool(final),
                "fill_s": None if closed_at is None else closed_at - opened_at,
                "start_spread_s": (max(starts) - min(starts)) if starts else None, "members": members,
                "rule": self._rule(run, size).as_dict()}

    def groups(self, run: str, task: str | None = None) -> list[dict]:
        q, a = "SELECT grp FROM groups WHERE run=?", [run]
        if task is not None:
            q += " AND task=?"
            a.append(task)
        return [self.group_view(run, g) for (g,) in self.db.execute(q + " ORDER BY opened_at, grp", a).fetchall()]

    def renew(self, run: str, consumer: str, lease_s: float = DEFAULT_LEASE_S) -> int:
        """Extend every live lease of this consumer (its heartbeat)."""
        with self.lock:
            with self._tx() as db:
                return db.execute("UPDATE claims SET lease_until=? WHERE run=? AND consumer=? AND status='claimed'",
                                  (time.time() + float(lease_s), run, consumer)).rowcount

    def release(self, run: str, consumer: str, keep: Iterable[str] = ()) -> int:
        """Return this consumer's unconsumed claims to ready, but those in keep (a restarted frontend: none of its
        old groups is in flight any more)."""
        keep = set(keep)
        with self.lock:
            rows = [x for (x,) in self.db.execute("SELECT exp FROM claims WHERE run=? AND consumer=? AND "
                                                  "status='claimed'", (run, consumer)).fetchall() if x not in keep]
            with self._tx() as db:
                db.executemany("UPDATE claims SET status='claimed', lease_until=0 WHERE run=? AND consumer=? AND exp=?",
                               [(run, consumer, x) for x in rows])
            self.changed.notify_all()
            return len(rows)

    def wait_take(self, run: str, consumer: str, n: int, wait_s: float, **kw) -> list[dict]:
        deadline = time.time() + max(0.0, wait_s)
        with self.lock:
            while True:
                got = self.take(run, consumer, n, **kw)
                left = deadline - time.time()
                if got or left <= 0:
                    return got
                self.changed.wait(timeout=min(left, 5.0))

    def consumed(self, run: str, consumer: str, exps: list[str]) -> int:
        """Mark claims consumed (a durable checkpoint covers their groups); idempotent."""
        with self.lock:
            with self._tx() as db:
                n = 0
                for x in exps:
                    cur = db.execute("UPDATE claims SET status='consumed', at=? WHERE run=? AND consumer=? AND exp=?",
                                     (time.time(), run, consumer, x))
                    if cur.rowcount != 1:
                        raise NotFound(f"{x} was never claimed by {consumer}")
                    n += 1
            return n

    def claim(self, run: str, consumer: str, exp: str) -> dict | None:
        row = self.db.execute("SELECT status, taken_at, policy_version, lease_until, n_claims FROM claims WHERE run=? "
                              "AND consumer=? AND exp=?", (run, consumer, exp)).fetchone()
        return None if row is None else dict(zip(("status", "taken_at", "policy_version", "lease_until", "n_claims"),
                                                  row))

    def peers(self, run: str, exp: str, consumer: str | None = None, as_of: float | None = None) -> dict:
        """The experience's view and the facts of every peer-eligible experience of its task (this run and
        peer_runs) finished at as_of (default: when this consumer claimed it, else now)."""
        me = self.view(run, exp)
        if as_of is None:
            c = self.claim(run, consumer, exp) if consumer else None
            as_of = c["taken_at"] if c else time.time()
        keys = [(r, x) for r, x, t, f in self._peer_pool(run, me["task"]) if f <= as_of and (r, x) != (run, exp)]
        peers = []
        for r, x in keys:
            row = self.db.execute("SELECT t, finished_at, outcome FROM experiences WHERE run=? AND exp=?",
                                  (r, x)).fetchone()
            peers.append({"run": r, "exp": x, "t": row[0], "finished": row[1], "facts": _uj(row[2])["facts"]})
        return {"as_of": as_of, "self": me, "peers": peers}

    # ---- lessons and the credit log ------------------------------------------------------------------------------
    def put_lessons(self, text: str, scope: str = "*", meta: dict | None = None) -> str:
        lid = _sha(text)[:16]
        with self.lock:
            if self.db.execute("SELECT 1 FROM lessons WHERE id=?", (lid,)).fetchone():
                return lid
            p = self.root / "lessons" / f"{lid}.md"
            tmp = p.with_suffix(".tmp")
            with open(tmp, "w") as fh:
                fh.write(text)
                fh.flush()
                if self.fsync:
                    os.fsync(fh.fileno())
            os.replace(tmp, p)
            with self._tx() as db:
                db.execute("INSERT INTO lessons VALUES (?,?,?,?)", (lid, scope, _j(meta or {}), time.time()))
            return lid

    def get_lessons(self, lid: str) -> dict:
        row = self.db.execute("SELECT scope, meta, created_at FROM lessons WHERE id=?", (lid,)).fetchone()
        if row is None:
            raise NotFound(f"no lessons {lid}")
        return {"id": lid, "scope": row[0], "meta": _uj(row[1]), "created_at": row[2],
                "text": (self.root / "lessons" / f"{lid}.md").read_text()}

    def find_lessons(self, scope: str) -> list[dict]:
        return [{"id": i, "scope": s, "meta": _uj(m), "created_at": c} for i, s, m, c in self.db.execute(
            "SELECT id, scope, meta, created_at FROM lessons WHERE scope=? ORDER BY created_at", (scope,)).fetchall()]

    def log_credit(self, run: str, consumer: str, exp: str, rec: dict) -> bool:
        with self.lock:
            with self._tx() as db:
                cur = db.execute("INSERT OR IGNORE INTO credit_log VALUES (?,?,?,?,?)",
                                 (run, consumer, exp, _j(rec), time.time()))
                return cur.rowcount == 1

    def credited(self, run: str, consumer: str, exp: str) -> bool:
        return self.db.execute("SELECT 1 FROM credit_log WHERE run=? AND consumer=? AND exp=?",
                               (run, consumer, exp)).fetchone() is not None

    def credit_records(self, run: str, consumer: str) -> dict[str, dict]:
        return {x: _uj(r) for x, r in self.db.execute("SELECT exp, rec FROM credit_log WHERE run=? AND consumer=?",
                                                      (run, consumer)).fetchall()}

    def close(self) -> None:
        with self.lock:
            for fh in self._fh.values():
                fh.close()
            self._fh.clear()
            self.db.close()


def _locked(fn):
    import functools

    @functools.wraps(fn)
    def wrap(self, *a, **kw):
        with self.lock:  # one connection, many service threads: every call is serialized
            return fn(self, *a, **kw)
    return wrap


for _name, _fn in list(vars(SqliteStore).items()):
    if callable(_fn) and not _name.startswith("__") and _name != "wait_take":
        setattr(SqliteStore, _name, _locked(_fn))

Store = SqliteStore
