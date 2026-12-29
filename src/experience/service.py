"""The experience service (docs/agents/EXPERIENCE_AND_CREDIT.md §3): HTTP over the durable Store.

    python -m src.experience.service --store <dir> [--host 0.0.0.0] [--port 8740]

Writes <store>/service.json ({url, pid, started_at}) once listening. Tokens: <store>/admin_token (0600) and, per run,
<store>/runs/<run>/token (0600); clients send `Authorization: Bearer <token>`. Tokens are never logged.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from .store import Store, StoreError


def create_app(store: Store) -> FastAPI:
    app = FastAPI(title="msl experience service", version="1")

    @app.exception_handler(StoreError)
    async def _store_error(request: Request, exc: StoreError):  # noqa: ARG001
        return JSONResponse(status_code=exc.status, content={"error": str(exc)})

    def auth(run: str, authorization: str | None, read_runs=()) -> None:
        token = (authorization or "").removeprefix("Bearer ").strip()
        if not store.authorized(run, token, read_runs=read_runs):
            raise HTTPException(status_code=401, detail="unauthorized")

    def admin(authorization: str | None) -> None:
        token = (authorization or "").removeprefix("Bearer ").strip()
        if token != store.admin_token:
            raise HTTPException(status_code=401, detail="admin token required")

    @app.get("/v1/health")
    def health() -> dict:
        with store.lock:
            runs = store.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            exps = store.db.execute("SELECT COUNT(*) FROM experiences").fetchone()[0]
        return {"ok": True, "runs": runs, "experiences": exps}

    @app.post("/v1/runs")
    def create_run(body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        admin(authorization)
        token = store.create_run(body["run"], body.get("config") or {})
        return {"run": body["run"], "token_file": str(store.root / "runs" / body["run"] / "token"),
                **({"token": token} if body.get("return_token") else {})}

    @app.get("/v1/runs/{run}")
    def get_run(run: str, authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.run_view(run)

    @app.put("/v1/runs/{run}/policy_version")
    def put_version(run: str, body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        store.set_version(run, int(body["version"]))
        return store.run_view(run)

    @app.post("/v1/runs/{run}/experiences")
    def open_exp(run: str, body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.open_exp(run, body["exp_id"], body)

    @app.post("/v1/runs/{run}/experiences/{exp}/steps")
    def add_steps(run: str, exp: str, body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.add_steps(run, exp, body["steps"])

    @app.post("/v1/runs/{run}/experiences/{exp}/end")
    def end_exp(run: str, exp: str, body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.end_exp(run, exp, body["n_steps"], body.get("ended_by"), bool(body.get("capture_gap")))

    @app.post("/v1/runs/{run}/experiences/{exp}/outcome")
    def outcome(run: str, exp: str, body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.set_outcome(run, exp, body["outcome"], body.get("meta"))

    @app.get("/v1/runs/{run}/experiences")
    def list_exps(run: str, task: str | None = None, kind: str | None = None, status: str | None = None,
                  finished_before: float | None = None, facts: int = 0,
                  authorization: str | None = Header(None)) -> list:
        auth(run, authorization)
        return store.experiences(run, task, kind, status, finished_before, facts=bool(facts))

    @app.get("/v1/runs/{run}/experiences/{exp}")
    def get_exp(run: str, exp: str, tokens: int = 0, facts: int = 1, authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.view(run, exp, tokens=bool(tokens), facts=bool(facts))

    @app.get("/v1/runs/{run}/credited/{exp}")
    def credited(run: str, exp: str, consumer: str, authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return {"credited": store.credited(run, consumer, exp)}

    @app.get("/v1/runs/{run}/ready")
    def ready_count(run: str, consumer: str, policy_version: int | None = None,
                    authorization: str | None = Header(None)) -> dict:
        """How many experiences `consumer` could claim now (the trainer algorithm's start threshold; read-only for
        claims: it only marks first-ready times, as take does)."""
        auth(run, authorization)
        return {"ready": len(store.ready(run, consumer, policy_version=policy_version)),
                "policy_version": store.run_view(run)["policy_version"]}

    @app.get("/v1/runs/{run}/metrics")
    def metrics(run: str, authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        from .metrics import run_metrics
        return run_metrics(store, run)

    @app.post("/v1/runs/{run}/take")
    def take(run: str, body: dict = Body(...), authorization: str | None = Header(None)) -> list:
        auth(run, authorization)
        kw: dict[str, Any] = dict(policy_version=body.get("policy_version"), kinds=body.get("kinds"),
                                  now=body.get("now"), tokens=bool(body.get("tokens", False)),
                                  lease_s=float(body.get("lease_s", 1800.0)))
        if body.get("exps") is not None:
            return store.take(run, body["consumer"], exps=list(body["exps"]), **kw)
        kw["prefer_kinds"] = body.get("prefer_kinds")
        return store.wait_take(run, body["consumer"], int(body.get("n", 1)), float(body.get("wait_s", 0)), **kw)

    @app.post("/v1/runs/{run}/consumed")
    def consumed(run: str, body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return {"n": store.consumed(run, body["consumer"], list(body["exps"]))}

    @app.post("/v1/runs/{run}/renew")
    def renew(run: str, body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return {"n": store.renew(run, body["consumer"], float(body.get("lease_s", 1800.0)))}

    @app.post("/v1/runs/{run}/release")
    def release(run: str, body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return {"n": store.release(run, body["consumer"], body.get("keep") or [])}

    @app.get("/v1/runs/{run}/peers/{exp}")
    def peers(run: str, exp: str, consumer: str | None = None, as_of: float | None = None,
              authorization: str | None = Header(None)) -> dict:
        auth(run, authorization, read_runs=store.run(run)["config"].get("peer_runs") or [])
        if as_of is not None and store.run(run)["config"]["clock"] != "client":
            raise HTTPException(status_code=400, detail="as_of is for replays (run config clock: client)")
        return store.peers(run, exp, consumer, as_of)

    # ---- task groups (src/experience/groups.py): the dispatcher registers, the rule closes and flags stragglers ----
    @app.post("/v1/runs/{run}/groups")
    def register_group(run: str, body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.register_group(run, body["grp"], body["task"], body.get("size"), body.get("opened_at"),
                                    body.get("meta"))

    @app.post("/v1/runs/{run}/groups/{grp}/members")
    def add_member(run: str, grp: str, body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.add_member(run, grp, body["exp"], body.get("wave"), body.get("slot"), body.get("visit"),
                                body.get("launched_at"), body.get("state", "running"))

    @app.post("/v1/runs/{run}/members/{exp}/ended")
    def member_ended(run: str, exp: str, body: dict = Body(default={}), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.member_ended(run, exp, body.get("at"), body.get("exit"))

    @app.post("/v1/runs/{run}/members/{exp}/cancelled")
    def member_cancelled(run: str, exp: str, body: dict = Body(default={}),
                         authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.member_cancelled(run, exp, body.get("at"))

    @app.get("/v1/runs/{run}/group_actions")
    def group_actions(run: str, authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.group_actions(run)

    @app.get("/v1/runs/{run}/groups/{grp}")
    def group_view(run: str, grp: str, authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.group_view(run, grp)

    @app.get("/v1/runs/{run}/groups")
    def groups(run: str, task: str | None = None, authorization: str | None = Header(None)) -> list:
        auth(run, authorization)
        return store.groups(run, task)

    @app.post("/v1/lessons")
    def put_lessons(body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        admin(authorization)
        return {"id": store.put_lessons(body["text"], body.get("scope", "*"), body.get("meta"))}

    @app.get("/v1/lessons/{lid}")
    def get_lessons(lid: str, run: str = Query(...), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return store.get_lessons(lid)

    @app.get("/v1/lessons")
    def find_lessons(scope: str, run: str = Query(...), authorization: str | None = Header(None)) -> list:
        auth(run, authorization)
        return store.find_lessons(scope)

    @app.post("/v1/runs/{run}/credit_log")
    def credit_log(run: str, body: dict = Body(...), authorization: str | None = Header(None)) -> dict:
        auth(run, authorization)
        return {"created": store.log_credit(run, body["consumer"], body["exp"], body["record"])}

    return app


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8740)
    ap.add_argument("--no-fsync", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    import uvicorn

    store = Store(a.store, fsync=not a.no_fsync)
    host = socket.gethostbyname(socket.gethostname()) if a.host == "0.0.0.0" else a.host
    info = {"url": f"http://{host}:{a.port}", "pid": os.getpid(), "started_at": time.time(),
            "host": socket.gethostname()}
    tmp = Path(a.store) / ".service.json.tmp"
    tmp.write_text(json.dumps(info))
    os.replace(tmp, Path(a.store) / "service.json")
    print(f"[experience] {info['url']} store {a.store}", flush=True)
    import threading

    from .metrics import QUEUE_SAMPLE_S, sample_queue

    def sampler():  # the ready-queue length over time, per run
        while True:
            time.sleep(QUEUE_SAMPLE_S)
            for (run,) in store.db.execute("SELECT run FROM runs").fetchall():
                try:
                    sample_queue(store, run)
                except Exception as e:  # noqa: BLE001
                    print(f"[experience] queue sample {run}: {e}", flush=True)

    threading.Thread(target=sampler, name="queue-sampler", daemon=True).start()
    uvicorn.run(create_app(store), host=a.host, port=a.port, log_level="warning", workers=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
