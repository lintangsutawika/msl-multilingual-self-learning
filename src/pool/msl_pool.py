"""MSL inference pool: src.infra.pool (N batch-job nodes of SGLang TP1 engines behind one
sglang-router on node 0) with MSL's API-key handling and integer weight versions.

The pool code is MSL's own (src/infra/pool, from harnessforge's pool; docs/port/infra-ownership.md).
This module only adds:

  * auth: fresh per-start keys in <state_root>/.keys/<pool_id>/{api_key,admin_api_key} (umask 077,
    never printed). Engines start through src/pool/keyed_launch.py, which appends --api-key /
    --admin-api-key, so the keys are not in pool.json, the spec or the agent log. Control calls of
    the harnessforge controller (load, status) get the matching Bearer header (see _install_auth).
  * versions: a policy id is the trainer's integer version as a string ("0" = base). Engines report it
    as weight_version (SGLang /model_info and every chat completion's metadata.weight_version), the
    forwarder records it per call.
  * floor file <state_root>/<pool_id>/weight_version: min weight_version over the pool's engines,
    written after every verified swap (fallback for the forwarder when a response carries no version).

Spec file (JSON): harnessforge's pool spec (pool_id, state_root, sif, binds, router_args, python,
policy {id, path, base_model}, spec {nodes, gpus_per_node, tp, served_name, max_context, engine_args,
launcher}) plus optional "msl": {"router_api_key": false, "lora": false, "single_key": false}. See configs/pool/msl-pool.json.
"single_key": true writes ONE secret to both key files (api_key == admin_api_key): a client holding one key (miles'
--sglang-api-key, for a pool lent to a miles-tinker backend) can then call both /v1/* and the admin routes. The
forwarder never forwards admin routes, so agents still cannot reach them (docs/port/platoon-lend.md).

CLI (stdlib only; run with python >= 3.10, e.g. ~/.local/bin/python3.12; scripts/port/pool.sh wraps it):
    msl_pool.py start   <spec> [--no-wait] [--from-latest <trainer run>/LATEST]
    msl_pool.py wait    <spec>
    msl_pool.py status  <spec> [--json]
    msl_pool.py versions <spec>                  # {engine_url: weight_version}, floor
    msl_pool.py load    <spec> <hf_dir> <version> [--no-drain]
    msl_pool.py load-adapter <spec> <adapter_dir> <version>   # LoRA pools ("msl": {"lora": true})
    msl_pool.py endpoint <spec>
    msl_pool.py stop    <spec>
    msl_pool.py lend    <spec> --to RUN --node N [--node M] [--run-dir DIR] [--on-restart latest|down]   # src/pool/msl_lend.py
    msl_pool.py unlend  <spec> [--to RUN] [--node N] [--run-dir DIR]
    msl_pool.py lent    <spec>
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import secrets
import shutil
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.infra.contracts import PolicyRef  # noqa: E402
from src.infra.pool import SGLangPool, from_config, http as hf_http  # noqa: E402
from src.infra.pool.pool import PoolError, policy_to_dict  # noqa: E402
from src.infra.pool.state import PoolDir  # noqa: E402

KEYED_LAUNCH = REPO / "src" / "pool" / "keyed_launch.py"
ADMIN_PATHS = ("/update_weights_from_disk", "/update_weights_from_tensor", "/update_weights_from_distributed",
               "/init_weights_update_group", "/release_memory_occupation", "/resume_memory_occupation",
               "/flush_cache", "/abort_request", "/pause_generation", "/continue_generation",
               "/update_weight_version", "/get_weights_by_name", "/weights_checker", "/set_internal_state",
               "/load_lora_adapter", "/unload_lora_adapter",
               # SGLang ADMIN_OPTIONAL routes the miles-tinker backend uses on lent engines (disk-delta weight sync)
               "/pull_weights", "/pause_generation", "/continue_generation", "/begin_weight_update",
               "/end_weight_update", "/update_weights_from_ipc", "/register_lora_adapter", "/parallelism_config")


def log(msg: str) -> None:
    print(f"[msl_pool {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- spec / paths
def read_spec(path: str | Path) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text())
    # POOL_SIF overrides the spec's image at start (e.g. back to miles.sif = SGLang 0.5.20, the image the eval baselines
    # were measured on; the training-stack specs default to miles-dev = SGLang 1.0.1, docs/port/infra-ownership.md)
    if os.environ.get("POOL_SIF"):
        cfg["sif"] = os.environ["POOL_SIF"]
    if not str(cfg.get("pool_id", "")).startswith("msl-"):
        raise SystemExit(f"{path}: pool_id must start with 'msl-' (got {cfg.get('pool_id')!r})")
    if not cfg.get("state_root"):
        raise SystemExit(f"{path}: state_root is required (MSL pools never use the pool code's default root)")
    return cfg


def pool_dir(cfg: dict[str, Any]) -> PoolDir:
    return PoolDir(Path(cfg["state_root"]).expanduser(), cfg["pool_id"])


def key_dir(cfg: dict[str, Any]) -> Path:
    """Outside the pool dir: the pool controller moves a stopped pool's dir aside on the next start()."""
    return Path(cfg["state_root"]).expanduser() / ".keys" / cfg["pool_id"]


def read_key(cfg: dict[str, Any], name: str = "api_key") -> str:
    return (key_dir(cfg) / name).read_text().strip()


def floor_file(cfg: dict[str, Any]) -> Path:
    return pool_dir(cfg).dir / "weight_version"


def router_url(cfg: dict[str, Any]) -> str | None:
    r = pool_dir(cfg).router()
    return r["url"].rstrip("/") if r and r.get("url") else None


# ----------------------------------------------------------------------------- auth
_AUTH: dict[str, str] = {}


def _install_auth(cfg: dict[str, Any]) -> None:
    """Make the pool controller's control calls (load / status / unlend) authenticate: every request without an
    Authorization header gets the API key, admin routes get the admin key. Patched at module level, so
    SGLangPool's http.post_json / get_json / ok calls pick it up."""
    kd = key_dir(cfg)
    if not (kd / "api_key").exists():
        return
    _AUTH["api"] = read_key(cfg, "api_key")
    _AUTH["admin"] = read_key(cfg, "admin_api_key")
    if getattr(hf_http.request, "_msl_auth", False):
        return
    orig = hf_http.request

    def request(method, url, data=None, *, timeout=10.0, headers=None):
        h = dict(headers or {})
        if "Authorization" not in h and _AUTH:
            path = url.split("?", 1)[0]
            admin = any(path.endswith(p) for p in ADMIN_PATHS)
            h["Authorization"] = f"Bearer {_AUTH['admin' if admin else 'api']}"
        return orig(method, url, data, timeout=timeout, headers=h)

    request._msl_auth = True  # type: ignore[attr-defined]
    hf_http.request = request


def _make_keys(cfg: dict[str, Any]) -> None:
    kd = key_dir(cfg)
    kd.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(kd.parent, 0o700)
    if kd.exists():
        shutil.rmtree(kd)
    old = os.umask(0o077)
    single = bool((cfg.get("msl") or {}).get("single_key"))
    try:
        kd.mkdir()
        key = secrets.token_hex(32)
        for name in ("api_key", "admin_api_key"):
            (kd / name).write_text(key if single else secrets.token_hex(32))
    finally:
        os.umask(old)


def build_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Pool config dict (src.infra.pool.from_config): the spec + MSL's keyed engine/router commands (container python)."""
    out = dict(cfg)
    py = cfg.get("python", "python3")
    kd = str(key_dir(cfg))
    msl = cfg.get("msl") or {}
    out["engine_cmd"] = [py, str(KEYED_LAUNCH), "--key-dir", kd, "engine"]
    out["router_cmd"] = [py, str(KEYED_LAUNCH), "--key-dir", kd,
                         "router-keyed" if msl.get("router_api_key") else "router"]
    out.pop("msl", None)
    # The miles SIFs drop the host's PYTHONPATH (their %environment rebuilds it), so the node agent would
    # not find the repo (src.infra.pool.agent); the *ENV_ prefix sets it inside the container, where it is appended to.
    out["job_env"] = {"APPTAINERENV_PYTHONPATH": str(REPO), "SINGULARITYENV_PYTHONPATH": str(REPO),
                      **(cfg.get("job_env") or {})}
    return out


def get_pool(cfg: dict[str, Any], *, new: bool = False) -> SGLangPool:
    fresh = from_config(build_config(cfg))
    _install_auth(cfg)
    if new:
        return fresh
    return SGLangPool.attach(fresh.pool_id, fresh.dir.root, launcher=fresh.launcher)


# ----------------------------------------------------------------------------- versions
def _int_version(v: Any) -> int | None:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def engine_versions(cfg: dict[str, Any], urls: list[str] | None = None) -> dict[str, int | None]:
    """weight_version of every ready engine (None = unreachable / not an integer)."""
    _install_auth(cfg)
    if urls is None:
        urls = pool_dir(cfg).engine_urls()

    def one(u: str) -> tuple[str, int | None]:
        try:
            return u, _int_version(SGLangPool.engine_info(u).get("weight_version"))
        except Exception:
            return u, None

    with cf.ThreadPoolExecutor(max_workers=min(64, max(1, len(urls)))) as ex:
        return dict(ex.map(one, urls))


def write_floor(cfg: dict[str, Any], extra_files: list[str | Path] = ()) -> int | None:
    """Write min(engine weight_version) to the pool's floor file (and extra_files, e.g. the run's
    weight_version). None if any ready engine's version is unknown (nothing written then)."""
    vs = engine_versions(cfg)
    if not vs or any(v is None for v in vs.values()):
        return None
    floor = min(vs.values())  # type: ignore[type-var]
    for f in [floor_file(cfg), *map(Path, extra_files)]:
        tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
        tmp.write_text(str(floor))
        os.replace(tmp, f)
    return floor


def pool_version(cfg: dict[str, Any]) -> int | None:
    """The version the pool is set to (pool.json active policy id)."""
    try:
        return _int_version(pool_dir(cfg).pool()["policy"]["id"])
    except Exception:
        return None


def load(cfg: dict[str, Any], hf_dir: str, version: int, *, drain: bool = True, stagger: bool = True,
         extra_files: list[str | Path] = ()) -> dict[str, Any]:
    """Swap every engine to hf_dir as weight_version=str(version), then write the floor.

    Same bookkeeping as SGLangPool.load (pool.json records the target policy first, so an engine
    that restarts mid-swap comes up on it; each engine verified via /model_info; history entry; status
    degraded + PoolError on a partial failure). stagger=True first swaps ONE engine per node, then the rest:
    the first read pulls the checkpoint from /groups into the node's page cache and the other engines load
    from memory (8 engines reading the 9B export from /groups at once took 107 s vs ~1.1 GB/s for one
    reader). Engines already swapped keep the new version and report it per call; the floor stays at the old
    version until every engine is verified."""
    p = get_pool(cfg)
    pol = cfg.get("policy") or {}
    policy = PolicyRef(str(int(version)), str(hf_dir), pol.get("base_model") or pol.get("path"))
    urls = p.engines()
    if not urls:
        raise PoolError("no ready engines to load into")
    phases = [urls]
    if stagger:
        first, rest, seen = [], [], set()
        for u in urls:
            host = urllib.parse.urlparse(u).hostname
            (rest if host in seen else first).append(u)
            seen.add(host)
        phases = [first, rest] if rest else [first]
    prev = p.dir.pool()["policy"]
    p.dir.update_pool(policy=policy_to_dict(policy), previous_policy=prev, status="loading")
    t0 = time.time()
    errors: dict[str, str] = {}
    phase_s = []
    for ph in phases:
        t = time.time()
        errors.update(p._swap(ph, policy, drain=drain, timeout=3600, verify=True))
        phase_s.append(round(time.time() - t, 2))
    dt = round(time.time() - t0, 2)
    entry = {"policy": policy_to_dict(policy), "at": time.time(), "drain": drain, "seconds": dt,
             "phase_seconds": phase_s, "engines": len(urls), "errors": errors,
             "skipped_lent_nodes": sorted(p.dir.lent())}
    p.dir.update_pool(history=p.dir.pool().get("history", []) + [entry], status="degraded" if errors else "ready")
    if errors:
        raise PoolError(f"load(v{version}) failed on {len(errors)}/{len(urls)} engines: {errors}")
    vs = engine_versions(cfg)
    floor = write_floor(cfg, extra_files)
    return {"version": int(version), "path": str(hf_dir), "seconds": dt, "phase_seconds": phase_s,
            "engines": vs, "floor": floor}


def resync(cfg: dict[str, Any], extra_files: list[str | Path] = ()) -> dict[str, Any]:
    """Bring lagging engines (an engine that restarted or became ready during a swap on the previous
    policy) to the pool's active policy, then rewrite the floor. Cheap when nothing lags."""
    target = pool_version(cfg)
    vs = engine_versions(cfg)
    lag = [u for u, v in vs.items() if v is not None and target is not None and v != target]
    fixed: dict[str, str] = {}
    if lag:
        p = get_pool(cfg)
        pol = p.policy()
        log(f"resync: {len(lag)} engine(s) not on v{target}: {lag}")
        fixed = p._swap(lag, pol, drain=True, timeout=3600, verify=True)
    floor = write_floor(cfg, extra_files)
    return {"target": target, "lagging": lag, "errors": fixed, "floor": floor}


# ----------------------------------------------------------------------------- LoRA adapters
# A pool whose spec has "msl": {"lora": true} serves the base weights (policy "0", never swapped) plus the trainer's
# LoRA adapters, hot-loaded on every engine with SGLang's /load_lora_adapter (engines need --enable-lora,
# --max-lora-rank, --lora-target-modules all, --experts-shared-outer-loras, --max-loaded-loras in engine_args).
# Adapter "v<N>" = trainer version N. <pool>/adapter.json {"version", "name", "path"} names the newest adapter that
# EVERY ready engine has loaded; the forwarder sends each call with lora_path=<name> and records version N, so the
# per-call version is exact by construction (the request names its weights) and no drain is needed: in-flight calls
# finish on the adapter they named, which stays loaded (the newest ADAPTER_KEEP are kept). Engines that restart come
# up without adapters; adapter_resync() loads the current one into them.
ADAPTER_KEEP = int(os.environ.get("POOL_ADAPTER_KEEP", "3"))


def lora_mode(cfg: dict[str, Any]) -> bool:
    return bool((cfg.get("msl") or {}).get("lora"))


def adapter_file(cfg: dict[str, Any]) -> Path:
    return pool_dir(cfg).dir / "adapter.json"


def current_adapter(cfg: dict[str, Any]) -> dict[str, Any] | None:
    try:
        return json.loads(adapter_file(cfg).read_text())
    except Exception:
        return None


def _post(url: str, body: dict[str, Any], timeout: float = 600) -> Any:
    return hf_http.post_json(url, body, timeout=timeout)


def engine_adapters(url: str) -> set[str] | None:
    """Adapter names loaded on one engine (SGLang lists them in /v1/models with a parent), None if unreachable."""
    try:
        r = hf_http.get_json(url + "/v1/models", timeout=10)
        return {m["id"] for m in r.get("data", []) if m.get("parent")}
    except Exception:
        return None


def _load_on(url: str, name: str, path: str) -> str | None:
    """Load adapter `name` on one engine (no-op if loaded). Returns an error string or None."""
    have = engine_adapters(url)
    if have is not None and name in have:
        return None
    try:
        r = _post(url + "/load_lora_adapter", {"lora_name": name, "lora_path": path})
        if isinstance(r, dict) and r.get("success") is False:
            return str(r.get("error_message") or r)[:300]
        have = engine_adapters(url)
        return None if have is None or name in have else f"{name} not listed after load"
    except Exception as e:
        return str(e)[:300]


def _write_floor_value(cfg: dict[str, Any], v: int, extra_files: list[str | Path] = ()) -> None:
    for f in [floor_file(cfg), *map(Path, extra_files)]:
        tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
        tmp.write_text(str(v))
        os.replace(tmp, f)


def load_adapter(cfg: dict[str, Any], adapter_dir: str, version: int, *, extra_files: list[str | Path] = ()) -> dict[str, Any]:
    """Load adapter v<version> from adapter_dir (HF PEFT dir: adapter_config.json + adapter_model.*) on every ready
    engine in parallel, then publish it in adapter.json (+ floor files) and unload adapters older than the newest
    ADAPTER_KEEP. Raises PoolError (adapter.json unchanged) if any engine failed."""
    _install_auth(cfg)
    urls = pool_dir(cfg).engine_urls()
    if not urls:
        raise PoolError("no ready engines to load into")
    name = f"v{int(version)}"
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=min(64, len(urls))) as ex:
        errs = {u: e for u, e in zip(urls, ex.map(lambda u: _load_on(u, name, adapter_dir), urls)) if e}
    dt = round(time.time() - t0, 2)
    if errs:
        raise PoolError(f"load_adapter({name}) failed on {len(errs)}/{len(urls)} engines: {errs}")
    rec = {"version": int(version), "name": name, "path": str(adapter_dir), "at": time.time(), "seconds": dt,
           "engines": len(urls)}
    tmp = adapter_file(cfg).with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, adapter_file(cfg))
    _write_floor_value(cfg, int(version), extra_files)
    unloaded = _unload_old(cfg, urls, int(version))
    return {**rec, "unloaded": unloaded}


def _unload_old(cfg: dict[str, Any], urls: list[str], newest: int) -> list[str]:
    out = []
    for u in urls:
        for n in sorted(engine_adapters(u) or ()):
            try:
                v = int(n.lstrip("v"))
            except ValueError:
                continue
            if v <= newest - ADAPTER_KEEP:
                try:
                    _post(u + "/unload_lora_adapter", {"lora_name": n}, timeout=120)
                    out.append(f"{u}:{n}")
                except Exception as e:
                    log(f"unload {n} on {u}: {e}")
    return out


def adapter_resync(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load the current adapter into engines that lack it (restarted, or became ready after the last load)."""
    cur = current_adapter(cfg)
    if not cur:
        return {"target": None, "fixed": [], "errors": {}}
    _install_auth(cfg)
    lag = [u for u in pool_dir(cfg).engine_urls() if (engine_adapters(u) or set()).isdisjoint({cur["name"]})]
    errs = {u: e for u in lag if (e := _load_on(u, cur["name"], cur["path"]))}
    return {"target": cur["name"], "fixed": [u for u in lag if u not in errs], "errors": errs}


# ----------------------------------------------------------------------------- lifecycle
def start(cfg: dict[str, Any], *, wait: bool = True, from_latest: str | None = None) -> str:
    """from_latest: a trainer LATEST file; the engines then start on that checkpoint and version (a pool
    restarted mid-run must not serve the base model as version 0 until the watcher's first swap)."""
    if from_latest and lora_mode(cfg):
        log("LoRA pool: engines start on the base weights; the weight watcher loads LATEST's adapter")
        from_latest = None
    if from_latest:
        lt = json.loads(Path(from_latest).read_text())
        pol = dict(cfg["policy"])
        pol.setdefault("base_model", pol["path"])
        pol.update(id=str(int(lt["version"])), path=str(lt["path"]))
        cfg = {**cfg, "policy": pol}
    d = pool_dir(cfg)
    if d.exists() and d.pool().get("status") not in ("stopped", None):
        raise PoolError(f"pool {cfg['pool_id']!r} already exists at {d.dir} (stop it first)")
    if _int_version(cfg["policy"]["id"]) is None:
        raise SystemExit("policy.id must be the integer weight version (base = \"0\")")
    for b in cfg.get("binds") or []:   # the empty dir masked over the SIF's /root (see docs/port/inference-pool.md)
        src = b.split(":", 1)[0]
        if src.endswith(".emptyroot"):
            Path(src).mkdir(parents=True, exist_ok=True)
    # Owner-only state root: SGLang prints server_args (incl. both keys) into the engine logs under it.
    root = Path(cfg["state_root"]).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    _make_keys(cfg)
    p = get_pool(cfg, new=True)
    p.start(wait=False)
    floor_file(cfg).write_text(str(int(cfg["policy"]["id"])))
    if wait:
        p.wait_ready()
        return p.endpoint()
    return f"submitted {d.pool().get('jobs')}"


def _reap_local(procs: list[tuple[str, int]]) -> list[int]:
    """Local launcher only: the node agent kills its engines one by one (up to 30 s each) but LocalLauncher
    SIGKILLs the agent's group after 30 s, which orphaned engines (they hold their GPUs). Kill whatever of
    this host's engine/router processes is still alive (checked by command line, so a reused pid is safe)."""
    import signal
    import socket
    killed = []
    for host, pid in procs:
        if host != socket.gethostname() or not pid:
            continue
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "keyed_launch.py" in cmd or "sglang" in cmd:
            try:
                os.killpg(pid, signal.SIGTERM)
                killed.append(pid)
            except (ProcessLookupError, PermissionError):
                pass
    return killed


def stop(cfg: dict[str, Any]) -> None:
    p = get_pool(cfg)
    procs = []
    for n in pool_dir(cfg).nodes().values():
        procs += [(n.get("host"), e.get("pid")) for e in n.get("engines", [])]
    r = pool_dir(cfg).router()
    if r:
        procs.append((r.get("host"), r.get("pid")))
    p.stop()
    if (cfg.get("spec", {}).get("launcher") or {}).get("kind") == "local":
        time.sleep(5)
        killed = _reap_local(procs)
        if killed:
            log(f"killed {len(killed)} orphaned engine/router process groups: {killed}")
    shutil.rmtree(key_dir(cfg), ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["start", "wait", "status", "versions", "load", "load-adapter", "resync", "endpoint", "stop",
                                    "lend", "unlend", "lent"])
    ap.add_argument("spec")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--no-drain", action="store_true")
    ap.add_argument("--no-stagger", action="store_true", help="load: all engines at once")
    ap.add_argument("--from-latest", help="start: serve the checkpoint a trainer LATEST file names, as its version")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--version-file", action="append", default=[],
                    help="load/resync: also write the floor version here (e.g. <run>/weight_version)")
    ap.add_argument("--to", help="lend/unlend: the borrowing run id")
    ap.add_argument("--node", type=int, action="append", help="lend/unlend: node index (repeatable)")
    ap.add_argument("--run-dir", help="lend/unlend: where rollout.json and engine_restart_policy.json go")
    ap.add_argument("--on-restart", choices=["latest", "down"], default="latest",
                    help="lend: a lent engine that dies restarts on the base (the policy file; the trainer replays "
                         "its deltas) or stays down")
    ap.add_argument("--hf-checkpoint", help="lend: the trainer's starting checkpoint (must be the pool's policy path)")
    ap.add_argument("--drain-timeout", type=float, default=1800)
    ap.add_argument("--engine-local-dir", help="lend: host-local dir for disk-delta (default /dev/shm/<user>-mslbackend-<run>-<ts>)")
    a = ap.parse_args(argv)
    cfg = read_spec(a.spec)
    try:
        if a.cmd == "start":
            print(start(cfg, wait=not a.no_wait, from_latest=a.from_latest))
        elif a.cmd == "wait":
            p = get_pool(cfg)
            p.wait_ready()
            print(p.endpoint())
        elif a.cmd == "endpoint":
            print(get_pool(cfg).endpoint())
        elif a.cmd == "status":
            h = get_pool(cfg).health()
            if a.json:
                print(json.dumps(h, indent=1))
            else:
                from src.infra.pool.summary import _summary
                print(_summary(h))
                print(f"floor weight_version file: {floor_file(cfg)} = "
                      f"{floor_file(cfg).read_text().strip() if floor_file(cfg).exists() else '-'}")
        elif a.cmd == "versions":
            if lora_mode(cfg):
                _install_auth(cfg)
                print(json.dumps({"adapter": current_adapter(cfg), "engines": {u: sorted(engine_adapters(u) or ())
                                  for u in pool_dir(cfg).engine_urls()}}, indent=1))
                return 0
            vs = engine_versions(cfg)
            print(json.dumps({"pool_version": pool_version(cfg), "engines": vs,
                              "floor": min(vs.values()) if vs and None not in vs.values() else None}, indent=1))
        elif a.cmd == "load":
            if len(a.args) != 2:
                ap.error("load needs <hf_dir> <version>")
            print(json.dumps(load(cfg, a.args[0], int(a.args[1]), drain=not a.no_drain,
                                  stagger=not a.no_stagger, extra_files=a.version_file), indent=1))
        elif a.cmd == "load-adapter":
            if len(a.args) != 2:
                ap.error("load-adapter needs <adapter_dir> <version>")
            print(json.dumps(load_adapter(cfg, a.args[0], int(a.args[1]), extra_files=a.version_file), indent=1))
        elif a.cmd == "resync" and lora_mode(cfg):
            print(json.dumps(adapter_resync(cfg), indent=1))
        elif a.cmd == "resync":
            print(json.dumps(resync(cfg, a.version_file), indent=1))
        elif a.cmd == "stop":
            stop(cfg)
            print("stopped")
        elif a.cmd in ("lend", "unlend", "lent"):
            import msl_lend
            if a.cmd == "lend":
                if not a.to or not a.node or not a.run_dir:
                    ap.error("lend needs --to, --node and --run-dir")
                print(json.dumps(msl_lend.lend(cfg, a.node, to=a.to, run_dir=a.run_dir, on_restart=a.on_restart,
                                               hf_checkpoint=a.hf_checkpoint, drain_timeout=a.drain_timeout,
                                               engine_local_dir=a.engine_local_dir,
                                               spec_path=str(Path(a.spec).resolve())), indent=1))
            elif a.cmd == "unlend":
                print(json.dumps(msl_lend.unlend(cfg, to=a.to, nodes=a.node, run_dir=a.run_dir), indent=1))
            else:
                print(json.dumps(msl_lend.lent_status(cfg), indent=1))
    except PoolError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.modules.setdefault("msl_pool", sys.modules["__main__"])  # msl_lend imports this module: one copy, one _AUTH
    sys.exit(main())
