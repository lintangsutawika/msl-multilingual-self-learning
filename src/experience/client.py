"""Clients of the experience service: HTTP (`ExperienceClient`) and in-process over a Store (`LocalClient`, tests and
replays). Same methods; every write is idempotent, so callers may retry."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any


def read_token(token_file: str | os.PathLike | None, env: str = "MSL_EXPERIENCE_TOKEN") -> str:
    if token_file:
        return Path(token_file).expanduser().read_text().strip()
    tok = os.environ.get(env)
    if not tok:
        raise RuntimeError(f"no experience-service token: pass token_file or set {env}")
    return tok


class ExperienceClient:
    def __init__(self, url: str, run: str, token: str, timeout: float = 60.0, retries: int = 5):
        import httpx

        self.url, self.run, self.retries = url.rstrip("/"), run, retries
        self.http = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {token}"},
                                 trust_env=False)  # cluster-internal: never through a proxy

    @classmethod
    def from_options(cls, url: str, run: str, token_file: str | None = None, **kw) -> "ExperienceClient":
        return cls(url, run, read_token(token_file), **kw)

    def _call(self, method: str, path: str, **kw) -> Any:
        import httpx

        err: Exception | None = None
        for i in range(self.retries):
            try:
                r = self.http.request(method, self.url + path, **kw)
            except httpx.TransportError as e:  # the service restarting: retry (writes are idempotent)
                err = e
                time.sleep(min(30.0, 1.0 * 2 ** i))
                continue
            if r.status_code >= 500:
                err = RuntimeError(f"{method} {path}: {r.status_code} {r.text[:300]}")
                time.sleep(min(30.0, 1.0 * 2 ** i))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"{method} {path}: {r.status_code} {r.text[:500]}")
            return r.json()
        raise RuntimeError(f"{method} {path}: gave up after {self.retries} tries: {err}")

    def run_info(self) -> dict:
        return self._call("GET", f"/v1/runs/{self.run}")

    def set_version(self, version: int) -> dict:
        return self._call("PUT", f"/v1/runs/{self.run}/policy_version", json={"version": int(version)})

    def ready_count(self, consumer: str, policy_version: int | None = None) -> int:
        params = {"consumer": consumer, **({"policy_version": int(policy_version)} if policy_version is not None else {})}
        return int(self._call("GET", f"/v1/runs/{self.run}/ready", params=params)["ready"])

    def open(self, exp: str, **meta) -> dict:
        return self._call("POST", f"/v1/runs/{self.run}/experiences", json={"exp_id": exp, **meta})

    def add_steps(self, exp: str, steps: list[dict]) -> dict:
        return self._call("POST", f"/v1/runs/{self.run}/experiences/{exp}/steps", json={"steps": steps})

    def end(self, exp: str, n_steps: int, ended_by: str | None = None, capture_gap: bool = False) -> dict:
        return self._call("POST", f"/v1/runs/{self.run}/experiences/{exp}/end",
                          json={"n_steps": n_steps, "ended_by": ended_by, "capture_gap": capture_gap})

    def outcome(self, exp: str, outcome: dict, meta: dict | None = None) -> dict:
        return self._call("POST", f"/v1/runs/{self.run}/experiences/{exp}/outcome",
                          json={"outcome": outcome, "meta": meta})

    def experiences(self, **filters) -> list[dict]:
        return self._call("GET", f"/v1/runs/{self.run}/experiences",
                          params={k: (int(v) if isinstance(v, bool) else v) for k, v in filters.items() if v is not None})

    def experience(self, exp: str, tokens: bool = False, facts: bool = True) -> dict:
        return self._call("GET", f"/v1/runs/{self.run}/experiences/{exp}",
                          params={"tokens": int(tokens), "facts": int(facts)})

    def credited(self, consumer: str, exp: str) -> bool:
        return self._call("GET", f"/v1/runs/{self.run}/credited/{exp}", params={"consumer": consumer})["credited"]

    def metrics(self) -> dict:
        return self._call("GET", f"/v1/runs/{self.run}/metrics")

    def take(self, consumer: str, n: int = 1, policy_version: int | None = None, kinds=None, wait_s: float = 0.0,
             now: float | None = None, exps: list[str] | None = None, tokens: bool = False,
             lease_s: float = 1800.0, prefer_kinds=None) -> list[dict]:
        body = {"consumer": consumer, "n": n, "policy_version": policy_version, "kinds": kinds, "wait_s": wait_s,
                "now": now, "exps": exps, "tokens": tokens, "lease_s": lease_s, "prefer_kinds": prefer_kinds}
        return self._call("POST", f"/v1/runs/{self.run}/take", json=body)

    def consumed(self, consumer: str, exps: list[str]) -> dict:
        return self._call("POST", f"/v1/runs/{self.run}/consumed", json={"consumer": consumer, "exps": list(exps)})

    def renew(self, consumer: str, lease_s: float = 1800.0) -> dict:
        return self._call("POST", f"/v1/runs/{self.run}/renew", json={"consumer": consumer, "lease_s": lease_s})

    def release(self, consumer: str, keep=()) -> dict:
        return self._call("POST", f"/v1/runs/{self.run}/release", json={"consumer": consumer, "keep": list(keep)})

    def peers(self, exp: str, consumer: str | None = None, as_of: float | None = None) -> dict:
        params = {k: v for k, v in (("consumer", consumer), ("as_of", as_of)) if v is not None}
        return self._call("GET", f"/v1/runs/{self.run}/peers/{exp}", params=params)

    # ---- task groups ---------------------------------------------------------------------------------------------
    def register_group(self, grp: str, task: str, size: int | None = None, opened_at: float | None = None,
                       meta: dict | None = None) -> dict:
        return self._call("POST", f"/v1/runs/{self.run}/groups",
                          json={"grp": grp, "task": task, "size": size, "opened_at": opened_at, "meta": meta})

    def add_member(self, grp: str, exp: str, wave=None, slot=None, visit=None, launched_at=None,
                   state: str = "running") -> dict:
        return self._call("POST", f"/v1/runs/{self.run}/groups/{grp}/members",
                          json={"exp": exp, "wave": wave, "slot": slot, "visit": visit, "launched_at": launched_at,
                                "state": state})

    def member_ended(self, exp: str, at: float | None = None, exit_code: int | None = None) -> dict:
        return self._call("POST", f"/v1/runs/{self.run}/members/{exp}/ended", json={"at": at, "exit": exit_code})

    def member_cancelled(self, exp: str, at: float | None = None) -> dict:
        return self._call("POST", f"/v1/runs/{self.run}/members/{exp}/cancelled", json={"at": at})

    def group_actions(self) -> dict:
        return self._call("GET", f"/v1/runs/{self.run}/group_actions")

    def group(self, grp: str) -> dict:
        return self._call("GET", f"/v1/runs/{self.run}/groups/{grp}")

    def groups(self, task: str | None = None) -> list[dict]:
        return self._call("GET", f"/v1/runs/{self.run}/groups", params={"task": task} if task else {})

    def lessons(self, lid: str) -> dict:
        return self._call("GET", f"/v1/lessons/{lid}", params={"run": self.run})

    def find_lessons(self, scope: str) -> list[dict]:
        return self._call("GET", "/v1/lessons", params={"scope": scope, "run": self.run})

    def log_credit(self, consumer: str, exp: str, record: dict) -> dict:
        return self._call("POST", f"/v1/runs/{self.run}/credit_log",
                          json={"consumer": consumer, "exp": exp, "record": record})


class LocalClient:
    """The same calls straight on a Store (no HTTP): replays, tests, the in-process parity harness."""

    def __init__(self, store, run: str):
        self.store, self.run = store, run

    def run_info(self) -> dict:
        return self.store.run_view(self.run)

    def set_version(self, version: int) -> dict:
        self.store.set_version(self.run, version)
        return self.store.run_view(self.run)

    def ready_count(self, consumer: str, policy_version: int | None = None) -> int:
        return len(self.store.ready(self.run, consumer, policy_version=policy_version))

    def open(self, exp: str, **meta) -> dict:
        return self.store.open_exp(self.run, exp, meta)

    def add_steps(self, exp: str, steps: list[dict]) -> dict:
        return self.store.add_steps(self.run, exp, steps)

    def end(self, exp: str, n_steps: int, ended_by: str | None = None, capture_gap: bool = False) -> dict:
        return self.store.end_exp(self.run, exp, n_steps, ended_by, capture_gap)

    def outcome(self, exp: str, outcome: dict, meta: dict | None = None) -> dict:
        return self.store.set_outcome(self.run, exp, outcome, meta)

    def experiences(self, **filters) -> list[dict]:
        return self.store.experiences(self.run, **filters)

    def experience(self, exp: str, tokens: bool = False, facts: bool = True) -> dict:
        return self.store.view(self.run, exp, tokens=tokens, facts=facts)

    def credited(self, consumer: str, exp: str) -> bool:
        return self.store.credited(self.run, consumer, exp)

    def metrics(self) -> dict:
        from .metrics import run_metrics
        return run_metrics(self.store, self.run)

    def take(self, consumer: str, n: int = 1, policy_version: int | None = None, kinds=None, wait_s: float = 0.0,
             now: float | None = None, exps: list[str] | None = None, tokens: bool = False,
             lease_s: float = 1800.0, prefer_kinds=None) -> list[dict]:
        kw = dict(policy_version=policy_version, kinds=kinds, now=now, tokens=tokens, lease_s=lease_s)
        if exps is None:
            kw["prefer_kinds"] = prefer_kinds
        if exps is not None:
            return self.store.take(self.run, consumer, exps=exps, **kw)
        return self.store.wait_take(self.run, consumer, n, wait_s, **kw)

    def consumed(self, consumer: str, exps: list[str]) -> dict:
        return {"n": self.store.consumed(self.run, consumer, list(exps))}

    def renew(self, consumer: str, lease_s: float = 1800.0) -> dict:
        return {"n": self.store.renew(self.run, consumer, lease_s)}

    def release(self, consumer: str, keep=()) -> dict:
        return {"n": self.store.release(self.run, consumer, keep)}

    def peers(self, exp: str, consumer: str | None = None, as_of: float | None = None) -> dict:
        return self.store.peers(self.run, exp, consumer, as_of)

    def register_group(self, grp: str, task: str, size: int | None = None, opened_at: float | None = None,
                       meta: dict | None = None) -> dict:
        return self.store.register_group(self.run, grp, task, size, opened_at, meta)

    def add_member(self, grp: str, exp: str, wave=None, slot=None, visit=None, launched_at=None,
                   state: str = "running") -> dict:
        return self.store.add_member(self.run, grp, exp, wave, slot, visit, launched_at, state)

    def member_ended(self, exp: str, at: float | None = None, exit_code: int | None = None) -> dict:
        return self.store.member_ended(self.run, exp, at, exit_code)

    def member_cancelled(self, exp: str, at: float | None = None) -> dict:
        return self.store.member_cancelled(self.run, exp, at)

    def group_actions(self, now: float | None = None) -> dict:
        return self.store.group_actions(self.run, now)

    def group(self, grp: str) -> dict:
        return self.store.group_view(self.run, grp)

    def groups(self, task: str | None = None) -> list[dict]:
        return self.store.groups(self.run, task)

    def lessons(self, lid: str) -> dict:
        return self.store.get_lessons(lid)

    def find_lessons(self, scope: str) -> list[dict]:
        return self.store.find_lessons(scope)

    def log_credit(self, consumer: str, exp: str, record: dict) -> dict:
        return {"created": self.store.log_credit(self.run, consumer, exp, record)}


def manifest_steps(client, manifest: dict, shared: bool = True) -> list[dict]:
    """A claim's steps: read from the payload file on the shared filesystem (default), else streamed through the
    service (the fallback for a frontend without /groups)."""
    if "steps" in manifest:
        return manifest["steps"]
    p = manifest.get("payload") or {}
    if shared and p.get("path") and os.path.exists(p["path"]):
        from .payload import read_frames
        return read_frames(p["path"], p["frames"])
    return client.experience(manifest["exp"], tokens=True)["steps"]
