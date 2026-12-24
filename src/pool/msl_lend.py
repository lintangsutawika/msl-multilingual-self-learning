"""Lend MSL pool nodes to a trainer that drives their engines itself (the miles-tinker backend in external mode,
TRAINER_BACKEND=platoon; docs/port/platoon-lend.md).

SGLangPool.lend / unlend (src/infra/pool, node agents with the "lend" feature) do the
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

LoRA pools ("msl": {"lora": true}; docs/port/lora-lending.md): the backend (miles-tinker --tinker-train-mode lora,
--update-weight-transfer-mode disk-lora) writes each adapter version under <run_dir>/adapters/<name>/ and has every
lent engine /load_lora_adapter it; <run_dir>/adapters/current.json names the newest version all of them hold. The
base weights never change. lend checks the LoRA flags the backend needs (--enable-lora, max_lora_rank, per-expert
layout, room for the kept versions, no leftover adapters) and puts "adapter_record" on the lent entries (the forwarder
names that adapter per call); unlend unloads every adapter from the lent engines and returns them on the untouched
base (no weight reload unless an engine reports another version).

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
from src.infra.pool import http as hf_http
from src.infra.pool.pool import PoolError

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


# LoRA lending: the backend keeps this many adapter versions loaded (miles-tinker --tinker-sampler-versions-to-keep)
# and loads the next one before it retires the oldest, so an engine needs room for LORA_KEEP + 1.
LORA_KEEP = int(os.environ.get("LORA_LEND_KEEP", "3"))
LORA_RANK = int(os.environ.get("LORA_LEND_RANK", "16"))
UNLOAD_SETTLE = float(os.environ.get("LORA_UNLEND_SETTLE", "120"))   # seconds unlend retries stubborn adapters


def lora_requirements(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """What a lent LoRA engine must offer (None: not a LoRA pool). Spec "msl": {"lora_lend": {"rank", "keep"}}."""
    if not mp.lora_mode(cfg):
        return None
    r = (cfg.get("msl") or {}).get("lora_lend") or {}
    return {"rank": int(r.get("rank", LORA_RANK)), "keep": int(r.get("keep", LORA_KEEP))}


def lora_problems(url: str, info: dict, adapters: set[str] | None, req: dict[str, Any]) -> list[str]:
    """LoRA flags of one engine (its /server_info) against what the disk-lora backend needs."""
    out = []
    if not info.get("enable_lora"):
        out.append(f"{url}: started without --enable-lora (the backend loads adapters into it)")
        return out
    rank = info.get("max_lora_rank")
    if rank is not None and int(rank) < req["rank"]:
        out.append(f"{url}: max_lora_rank {rank} < the trainer's rank {req['rank']}")
    if info.get("experts_shared_outer_loras"):
        out.append(f"{url}: --experts-shared-outer-loras; miles' multi-LoRA trains the per-expert layout")
    loaded = info.get("max_loaded_loras")
    if loaded is not None and int(loaded) < req["keep"] + 1:
        out.append(f"{url}: max_loaded_loras {loaded} < {req['keep'] + 1} (the kept versions + the next one)")
    if adapters is None:
        out.append(f"{url}: /v1/models failed (cannot list its adapters)")
    elif adapters:
        out.append(f"{url}: adapters already loaded {sorted(adapters)} (a previous run's? unlend it first)")
    return out


def check_engine(url: str, *, hf_checkpoint: str, policy_id: str | None,
                 get_json: Callable[[str], dict] | None = None, lora: dict[str, Any] | None = None,
                 list_adapters: Callable[[str], set[str] | None] | None = None) -> list[str]:
    """What would keep miles from attaching this engine (empty = fine): harnessforge.train.external.check_engine's
    checks (local model_path == the trainer's checkpoint, tp 1, weight_version == the pool policy or unset), made with
    the pool's key (installed by msl_pool._install_auth); for a LoRA pool also lora_problems."""
    if get_json is None:
        def get_json(u: str) -> dict:
            return hf_http.get_json(u, timeout=15)
    problems = []
    try:
        info = get_json(url + "/server_info")
    except Exception as e:
        return [f"{url}: /server_info failed: {e}"]
    if lora is not None:
        problems += lora_problems(url, info, (list_adapters or mp.engine_adapters)(url), lora)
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


def _set_forward(cfg: dict[str, Any], nodes: list[int], value: bool, **fields: Any) -> None:
    """Flip "forward" on the lent entries of `nodes` (MSL's forwarder routes to a node lent to its run only when set);
    `fields` are set on them too (LoRA: "adapter_record")."""
    d = mp.pool_dir(cfg)
    lent = {str(k): dict(v) for k, v in (d.pool().get("lent") or {}).items()}
    for i in nodes:
        if str(i) in lent:
            lent[str(i)]["forward"] = value
            lent[str(i)].update(fields)
    d.update_pool(lent=lent)


def adapter_dir(run_dir: str | Path) -> Path:
    """Where the LoRA backend writes its adapter versions (--update-weight-disk-dir; src/platoon_spool/backend.py)."""
    return Path(run_dir) / "adapters"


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
    lora = lora_requirements(cfg)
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
    if lora is None:
        problems = [x for u in urls for x in check(u, hf_checkpoint=hf, policy_id=str(pol.id))]
    else:
        problems = [x for u in urls for x in check(u, hf_checkpoint=hf, policy_id=str(pol.id), lora=lora)]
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
    lora_fields = {}
    if lora is not None:
        lora_fields = {"adapter_record": str(adapter_dir(run_dir) / "current.json")}
    _set_forward(cfg, nodes, True, **lora_fields)
    kd = mp.key_dir(cfg)
    rec = {"status": "lent", "pool_id": p.pool_id, "state_root": str(p.dir.root), "pool_spec": spec_path,
           "run_id": to, "nodes": nodes, "engines": [engine_addr(u) for u in urls], "engine_urls": urls,
           "engine_local_dir": engine_local_dir or default_engine_local_dir(to), "policy": str(pol.id),
           "hf_checkpoint": hf, "restart_policy_file": str(policy_file), "on_restart": on_restart,
           # paths only: both hold the same secret when the spec has "msl": {"single_key": true} (what miles needs)
           "api_key_file": str(kd / "api_key"), "admin_api_key_file": str(kd / "admin_api_key"),
           "single_key": single_key(cfg), "lent_at": time.time()}
    if lora is not None:
        rec.update(lora=True, adapter_dir=str(adapter_dir(run_dir)), lora_rank=lora["rank"], lora_keep=lora["keep"],
                   **lora_fields)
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
    unloaded: dict[str, list[str]] = {}
    reload = True
    try:
        if mp.lora_mode(cfg):
            unloaded, reload = _unload_run_adapters(cfg, p, mine, log=log)
        p.unlend(mine, reload=reload)
    except Exception as e:
        log(f"unlend of nodes {mine} failed, they stay lent: {e}")
        if rec_path:
            rec = _read(rec_path)
            rec.update(status="lent", unlend_error=str(e)[:2000], unlend_failed_at=time.time())
            _write(rec_path, rec)
        raise
    vs = {u: v for u, v in mp.engine_versions(cfg, urls).items()}
    host_local = _remove_host_local(cfg, mine, rec_path, log)
    if rec_path:
        rec = _read(rec_path)
        rec.update(status="returned", returned_at=time.time(), returned_versions=vs, host_local_removed=host_local)
        if mp.lora_mode(cfg):
            rec.update(unloaded_adapters=unloaded, base_reloaded=reload)
        _write(rec_path, rec)
    log(f"returned nodes {mine} to pool {p.pool_id} (policy {p.policy().id}); engine versions {vs}")
    out = {"returned": mine, "versions": vs}
    if mp.lora_mode(cfg):
        out.update(unloaded=unloaded, base_reloaded=reload)
    return out


def _remove_host_local(cfg: dict[str, Any], nodes: list[int], rec_path: Path | None,
                       log: Callable[[str], None] = mp.log) -> str | None:
    """After an unlend: the run's host-local dir on the returned hosts (its delta-stream checkpoints and staged
    adapters, e.g. 18 GB of /dev/shm per 9B stream) is removed by the node agents. Best effort, never fails the unlend."""
    rec = _read(rec_path) if rec_path else {}
    eld = rec.get("engine_local_dir")
    if not eld:
        return None
    root = os.path.dirname(str(eld).rstrip("/"))
    try:
        from src.infra.weights.agent_channel import AgentChannel
        d = mp.pool_dir(cfg).dir
        if not AgentChannel.supported(d, nodes):
            log(f"host-local {root}: left in place (node agents without the weights feature)")
            return None
        AgentChannel(d, nodes).run("remove", paths=[root], timeout=120)
        log(f"host-local {root} removed on nodes {nodes}")
        return root     # recorded in rollout.json (host_local_removed)
    except Exception as e:  # noqa: BLE001
        log(f"host-local {root} not removed: {e}")
        return None


def _unload_run_adapters(cfg: dict[str, Any], p, nodes: list[int], *, log: Callable[[str], None] = mp.log,
                         settle: float | None = None) -> tuple[dict[str, list[str]], bool]:
    """LoRA unlend: unload every adapter from the lent engines of `nodes` (all of them are the borrowing run's: lend
    refuses engines that hold any), wait until /v1/models lists none, and decide whether the base must be reloaded
    (only when an engine reports a weight_version other than the pool policy: the disk-lora backend never touches the
    base). Raises PoolError when an adapter stays loaded (the nodes then stay lent). SGLang's unload waits for the
    requests still running on the adapter; the forwarder stopped sending new ones (forward false)."""
    pool_own = (mp.current_adapter(cfg) or {}).get("name")
    urls = [e["url"].rstrip("/") for i in nodes for e in (p.dir.node(i) or {}).get("engines", [])
            if not e.get("held") and e.get("alive") is not False and hf_http.ok(e["url"] + "/health", timeout=10)]
    unloaded: dict[str, list[str]] = {}
    deadline = time.time() + (UNLOAD_SETTLE if settle is None else settle)
    while True:
        left = {}
        for u in urls:
            have = mp.engine_adapters(u)
            if have is None:
                left[u] = ["<unlistable>"]
                continue
            for name in sorted(have - {pool_own}):
                try:
                    mp._post(u + "/unload_lora_adapter", {"lora_name": name}, timeout=900)
                    unloaded.setdefault(u, []).append(name)
                except Exception as e:
                    log(f"unload {name} on {u}: {e}")
            rest = (mp.engine_adapters(u) or set()) - {pool_own}
            if rest:
                left[u] = sorted(rest)
        if not left:
            break
        if time.time() > deadline:
            raise PoolError(f"unlend: adapters still loaded (nodes stay lent): {left}")
        time.sleep(2)
    pol = str(p.policy().id)
    versions = mp.engine_versions(cfg, urls) if urls else {}
    reload = any(v is not None and str(v) != pol for v in versions.values())
    log(f"unloaded {sum(map(len, unloaded.values()))} adapters from {len(urls)} engines; base "
        f"{'reload needed: versions ' + str(versions) if reload else 'untouched (version ' + pol + ')'}")
    return unloaded, reload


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
