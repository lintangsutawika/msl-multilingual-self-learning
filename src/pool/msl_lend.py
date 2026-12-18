"""Lend MSL pool nodes to a trainer that drives their engines itself (the miles-tinker backend in external mode,
TRAINER_BACKEND=platoon; docs/port/platoon-lend.md).

harnessforge's SGLangPool.lend / unlend (vendored in third_party/harnessforge, node agents with the "lend" feature) do the
pool side: the lent engines leave the router, load() and the weight watcher skip them, and a lent engine that dies is
restarted by its node agent on the policy file only (never on the pool's policy), else held down. This module adds MSL's
parts, the same steps as harnessforge.train.external.lend_for_run / unlend_for_run, with MSL's keys:

  * every control and check call authenticates (msl_pool._install_auth: API key, admin key on admin routes);
    harnessforge's own engine check calls /server_info and /model_info without a key, which keyed engines refuse (401);
  * the restart policy file names the pool's base policy with its integer version ("0"), so a restarted lent engine
    reports weight_version "0" (MSL's version of the base) until the trainer replays its deltas;
  * after the checks pass, each lent node's entry in pool.json gets "forward": true. MSL's forwarder routes to engines of
    nodes lent to its run (FWD_INCLUDE_LENT_TO=<run id>) only once that flag is set: lend() drains the engines first
    (in-flight requests to 0), which never ends if the run's own forwarder keeps sending them calls;
  * <run_dir>/rollout.json: harnessforge's format (status lent, pool_id, state_root, nodes, engines host:port,
    engine_local_dir, policy) plus pool_spec and the key file paths (never the keys), for the backend launcher.

    msl_pool.py lend   <spec> --to RUN --node 0 [--node 1] [--run-dir DIR] [--on-restart latest|down] [--hf-checkpoint P]
    msl_pool.py unlend <spec> [--to RUN] [--node N] [--run-dir DIR]
    msl_pool.py lent   <spec>                     # lent nodes, their engines and weight_version (JSON)
"""
from __future__ import annotations

import getpass
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import msl_pool as mp
from harnessforge.pool import http as hf_http
from harnessforge.pool.sglang import PoolError

UNSET_VERSIONS = ("default", None)


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def _read(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def engine_addr(url: str) -> str:
    """http://host:port -> host:port (miles' --rollout-external-engine-addrs format)."""
    return url.split("://", 1)[-1].rstrip("/")


def default_engine_local_dir(run_id: str) -> str:
    """Host-local, run-unique, room for the checkpoint (see harnessforge docs/train.md: /tmp on ABCI is ~8 GB)."""
    return f"/dev/shm/{getpass.getuser()}-mslbackend-{run_id}-{time.strftime('%Y%m%d-%H%M%S')}/engine-local"


def check_engine(url: str, *, hf_checkpoint: str, policy_id: str | None,
                 get_json: Callable[[str], dict] | None = None) -> list[str]:
    """What would keep miles from attaching this engine (empty = fine): harnessforge.train.external.check_engine's
    checks (local model_path == the trainer's checkpoint, tp 1, weight_version == the pool policy or unset), made with
    the pool's key (installed by msl_pool._install_auth)."""
    if get_json is None:
        def get_json(u: str) -> dict:
            return hf_http.get_json(u, timeout=15)
    problems = []
    try:
        info = get_json(url + "/server_info")
    except Exception as e:
        return [f"{url}: /server_info failed: {e}"]
    mpath = info.get("model_path")
    if not (isinstance(mpath, str) and mpath.startswith("/")):
        problems.append(f"{url}: model_path {mpath!r} is not a local path (disk-delta refuses hub ids)")
    elif os.path.realpath(mpath) != os.path.realpath(hf_checkpoint):
        problems.append(f"{url}: model_path {mpath!r} != hf_checkpoint {hf_checkpoint!r}")
    tp = info.get("tp_size", 1)
    if int(tp or 1) != 1:
        problems.append(f"{url}: tp_size {tp} != 1 (--rollout-num-gpus-per-engine 1)")
    if policy_id is not None:
        try:
            wv = get_json(url + "/model_info").get("weight_version")
        except Exception:
            wv = info.get("weight_version")
        if wv not in (policy_id, *UNSET_VERSIONS):
            problems.append(f"{url}: weight_version {wv!r}, not the pool policy {policy_id!r} "
                            f"(a previous trainer's weights?)")
    return problems


def _set_forward(cfg: dict[str, Any], nodes: list[int], value: bool) -> None:
    """Flip "forward" on the lent entries of `nodes` (MSL's forwarder routes to a node lent to its run only when set)."""
    d = mp.pool_dir(cfg)
    lent = {str(k): dict(v) for k, v in (d.pool().get("lent") or {}).items()}
    for i in nodes:
        if str(i) in lent:
            lent[str(i)]["forward"] = value
    d.update_pool(lent=lent)


def lend(cfg: dict[str, Any], nodes: list[int], *, to: str, run_dir: str | Path, on_restart: str = "latest",
         hf_checkpoint: str | None = None, drain_timeout: float = 1800, engine_local_dir: str | None = None,
         spec_path: str | None = None, check: Callable[..., list[str]] = check_engine,
         log: Callable[[str], None] = mp.log) -> dict[str, Any]:
    """Lend `nodes` to run `to`; returns the rollout.json record. On any failed check the nodes are returned and
    this raises PoolError (rollout.json then says "refused")."""
    run_dir = Path(run_dir)
    nodes = sorted({int(i) for i in nodes})
    if not nodes:
        raise PoolError("lend needs at least one node")
    if mp.lora_mode(cfg):
        raise PoolError("LoRA pools cannot be lent: miles' external mode has no adapter push to attached engines")
    p = mp.get_pool(cfg)
    pol = p.policy()
    hf = hf_checkpoint or pol.path
    if os.path.realpath(pol.path) != os.path.realpath(hf):
        raise PoolError(f"pool {p.pool_id} serves {pol.path!r}, the trainer starts from {hf!r}: disk-delta patches "
                        f"the engines' own checkpoint, so they must hold the trainer's starting bytes")
    if mp._int_version(pol.id) is None:
        raise PoolError(f"pool policy id {pol.id!r} is not an integer version")
    for i, v in p.lent().items():
        if i in nodes and v.get("to") != to:
            raise PoolError(f"pool node {i} is lent to {v.get('to')!r}")
    want = p.spec.gpus_per_node // max(1, p.spec.tp)
    urls = p.dir.engine_urls(include_lent=True, nodes=set(nodes))
    healthy = [u for u in urls if hf_http.ok(u + "/health", timeout=10)]
    if len(healthy) < want * len(nodes):
        raise PoolError(f"nodes {nodes}: {len(healthy)}/{want * len(nodes)} engines healthy")
    run_dir.mkdir(parents=True, exist_ok=True)
    policy_file = run_dir / "engine_restart_policy.json"
    # The base, as MSL's version 0 (not harnessforge's "<run>-base"): the forwarder records an integer version per call.
    _write(policy_file, {"id": str(pol.id), "path": pol.path, "base_model": pol.base_model})
    log(f"lending pool {p.pool_id} nodes {nodes} to {to} (on_restart={on_restart})")
    try:
        urls = p.lend(nodes, to=to, policy_file=str(policy_file), on_restart=on_restart, drain_timeout=drain_timeout)
    except PoolError as e:
        _write(run_dir / "rollout.json", {"status": "lend_failed", "pool_id": p.pool_id, "nodes": nodes,
                                          "error": str(e)[:2000], "at": time.time()})
        raise
    problems = [x for u in urls for x in check(u, hf_checkpoint=hf, policy_id=str(pol.id))]
    if len(urls) < want * len(nodes):
        problems.append(f"only {len(urls)}/{want * len(nodes)} engines after lending")
    if problems:
        log("engine checks failed; returning the nodes:\n  " + "\n  ".join(problems))
        try:
            p.unlend(nodes)
        finally:
            _write(run_dir / "rollout.json", {"status": "refused", "pool_id": p.pool_id, "nodes": nodes,
                                              "problems": problems, "at": time.time()})
        raise PoolError("; ".join(problems))
    _set_forward(cfg, nodes, True)
    kd = mp.key_dir(cfg)
    rec = {"status": "lent", "pool_id": p.pool_id, "state_root": str(p.dir.root), "pool_spec": spec_path,
           "run_id": to, "nodes": nodes, "engines": [engine_addr(u) for u in urls], "engine_urls": urls,
           "engine_local_dir": engine_local_dir or default_engine_local_dir(to), "policy": str(pol.id),
           "hf_checkpoint": hf, "restart_policy_file": str(policy_file), "on_restart": on_restart,
           # paths only: both hold the same secret when the spec has "msl": {"single_key": true} (what miles needs)
           "api_key_file": str(kd / "api_key"), "admin_api_key_file": str(kd / "admin_api_key"),
           "single_key": single_key(cfg), "lent_at": time.time()}
    _write(run_dir / "rollout.json", rec)
    log(f"lent {len(urls)} engines to {to}: {' '.join(rec['engines'])}")
    return rec


def unlend(cfg: dict[str, Any], *, to: str | None = None, nodes: list[int] | None = None,
           run_dir: str | Path | None = None, log: Callable[[str], None] = mp.log) -> dict[str, Any]:
    """Return nodes (those lent to `to`, or `nodes`, or all) to the pool: stop forwarding to them, reload the pool's
    policy into every live lent engine and verify weight_version (harnessforge unlend; on failure the nodes stay lent
    and this raises). Returns {"returned": nodes, "versions": {url: weight_version}}."""
    p = mp.get_pool(cfg)
    lent = p.lent()
    mine = sorted(i for i, v in lent.items() if (to is None or v.get("to") == to) and (nodes is None or i in nodes))
    rec_path = Path(run_dir) / "rollout.json" if run_dir else None
    if not mine:
        log(f"nothing lent{' to ' + to if to else ''}")
        return {"returned": [], "versions": {}}
    urls = p.lent_engines(mine, ready_only=False)
    _set_forward(cfg, mine, False)        # the forwarder stops sending new calls within its refresh (10 s)
    try:
        p.unlend(mine)
    except Exception as e:
        log(f"unlend of nodes {mine} failed, they stay lent: {e}")
        if rec_path:
            rec = _read(rec_path)
            rec.update(status="lent", unlend_error=str(e)[:2000], unlend_failed_at=time.time())
            _write(rec_path, rec)
        raise
    vs = {u: v for u, v in mp.engine_versions(cfg, urls).items()}
    if rec_path:
        rec = _read(rec_path)
        rec.update(status="returned", returned_at=time.time(), returned_versions=vs)
        _write(rec_path, rec)
    log(f"returned nodes {mine} to pool {p.pool_id} (policy {p.policy().id}); engine versions {vs}")
    return {"returned": mine, "versions": vs}


def lent_status(cfg: dict[str, Any]) -> dict[str, Any]:
    p = mp.get_pool(cfg)
    out = {}
    for i, v in sorted(p.lent().items()):
        urls = p.lent_engines([i], ready_only=False)
        out[str(i)] = {**v, "engines": mp.engine_versions(cfg, urls) if urls else {},
                       "held": [e.get("held") for e in (p.dir.node(i) or {}).get("engines", []) if e.get("held")]}
    return {"pool_policy": p.policy().id, "router_workers": p.router_workers(), "lent": out}


def single_key(cfg: dict[str, Any]) -> bool:
    return bool((cfg.get("msl") or {}).get("single_key"))
