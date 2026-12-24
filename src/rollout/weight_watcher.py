"""Rollout weight watcher: hot-swap SGLang to the checkpoint the trainer published.

The trainer writes an HF export (hf/step_N) and then atomically replaces a LATEST file:

    {"version": N, "path": "/groups/.../<trainer run>/hf/step_N"}

This process polls LATEST. When the version is newer than what is served it swaps the weights,
then writes the new version to WEIGHT_VERSION_FILE, which the forwarder stamps on every spool record.

Single-node mode (default; inside the rollout job, so it reaches SGLang on localhost with the admin
key): SGLang's /update_weights_from_disk (in-flight requests finish first; the prefix cache is flushed).

Pool mode (POOL_SPEC=<configs/pool/*.json>, see docs/port/inference-pool.md): every engine of the pool
is swapped with src/pool/msl_pool.py (harnessforge SGLangPool.load, drain=True: in-flight requests
finish on the old weights, new ones wait for the swap; no aborted agent calls). Engines swap in parallel
but not atomically, so for a few seconds engines serve different versions. That is safe for the spool:
the forwarder records each call's version as reported by the engine that served it (SGLang serves a
request entirely under one version), and WEIGHT_VERSION_FILE / the pool's floor file only advance to N
once EVERY engine has been verified at N (min over engines), so a call stamped from the file is never
newer than its weights (staleness can only be over-, never under-estimated). Every poll also resyncs
engines that lag behind the pool's version (one restarted or became ready mid-swap on the old weights).
A failed swap is retried at the next poll; LATEST versions only go up, so served versions stay monotone.

Self-check: before and after each swap it scores a fixed text with /generate (prompt logprobs) on one
engine and logs the largest per-token change, so a swap that only relabels the version without changing
the weights is visible.

Env:
    LATEST_FILE          the trainer's LATEST pointer to watch
    WEIGHT_VERSION_FILE  served version (int), read by the forwarder (pool mode: optional extra copy of
                         the pool's floor file, e.g. <run>/weight_version for the trainer's log line)
    POLL_SECS            default 30
  single-node mode:
    SGLANG_URL           e.g. http://127.0.0.1:30010
    API_KEY_FILE / ADMIN_KEY_FILE   SGLang keys written by scripts/rollout.sh
  pool mode:
    POOL_SPEC            the pool spec (keys and engine list come from the pool's state dir). A LoRA pool
                         ("msl": {"lora": true}) gets the trainer's adapter hot-loaded on every engine instead of
                         a weight swap (msl_pool.load_adapter: no drain; the forwarder names the adapter per call)
    POOL_NO_DRAIN        1 = abort in-flight requests instead of draining (not recommended for agents)
    POOL_NO_STAGGER      1 = swap all engines at once (default: one engine per node first, see msl_pool.load)
"""
import json
import os
import sys
import time
from pathlib import Path

LATEST_FILE = Path(os.environ["LATEST_FILE"])
POOL_SPEC = os.environ.get("POOL_SPEC", "")
VERSION_FILE = Path(os.environ["WEIGHT_VERSION_FILE"]) if os.environ.get("WEIGHT_VERSION_FILE") else None
POLL_SECS = float(os.environ.get("POLL_SECS", "30"))
CHECK_TEXT = ("The quick brown fox jumps over the lazy dog. In machine learning, a model is trained "
              "on data and evaluated on a held-out split to estimate how well it generalizes.")

if POOL_SPEC:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pool"))
    import msl_pool  # noqa: E402  (stdlib only)
    from src.infra.pool import http as hf_http  # noqa: E402  (msl_pool put the repo root on sys.path)
    CFG = msl_pool.read_spec(POOL_SPEC)
    SGLANG_URL = API_KEY = ADMIN_KEY = ""
else:
    import httpx
    SGLANG_URL = os.environ.get("SGLANG_URL", "http://127.0.0.1:30010").rstrip("/")
    API_KEY = Path(os.environ["API_KEY_FILE"]).read_text().strip()
    ADMIN_KEY = Path(os.environ["ADMIN_KEY_FILE"]).read_text().strip()
    if VERSION_FILE is None:
        sys.exit("WEIGHT_VERSION_FILE is required")


def log(msg: str) -> None:
    print(f"[weight_watcher {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def served_version() -> int:
    """Single-node: the version file. Pool: the pool's active version (pool.json), so a partially
    failed swap (pool.json already names the target) is retried by resync, not by a full reload."""
    if POOL_SPEC and msl_pool.lora_mode(CFG):
        cur = msl_pool.current_adapter(CFG)
        return int(cur["version"]) if cur else 0
    if POOL_SPEC:
        v = msl_pool.pool_version(CFG)
        return -1 if v is None else v
    try:
        return int(VERSION_FILE.read_text().strip())
    except Exception:
        return 0


def read_latest() -> dict | None:
    try:
        d = json.loads(LATEST_FILE.read_text())
        return {"version": int(d["version"]), "path": str(d["path"])}
    except Exception:
        return None


# ----------------------------------------------------------------------------- single-node mode
def prompt_logprobs(client) -> list[float] | None:
    try:
        r = client.post(f"{SGLANG_URL}/generate", headers={"Authorization": f"Bearer {API_KEY}"}, json={
            "text": CHECK_TEXT, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            "return_logprob": True, "logprob_start_len": 0})
        r.raise_for_status()
        return [x[0] for x in r.json()["meta_info"]["input_token_logprobs"] if x[0] is not None]
    except Exception as e:
        log(f"self-check scoring failed: {e}")
        return None


def swap(client, latest: dict) -> bool:
    before = prompt_logprobs(client)
    t0 = time.time()
    r = client.post(f"{SGLANG_URL}/update_weights_from_disk",
                    headers={"Authorization": f"Bearer {ADMIN_KEY}"},
                    json={"model_path": latest["path"], "weight_version": str(latest["version"]),
                          "flush_cache": True, "abort_all_requests": False},
                    timeout=1800)
    try:
        ok = r.status_code == 200 and r.json().get("success", True)
    except ValueError:
        ok = False
    if not ok:
        log(f"swap to v{latest['version']} FAILED ({r.status_code}): {r.text[:300]}")
        return False
    tmp = VERSION_FILE.with_suffix(".tmp")
    tmp.write_text(str(latest["version"]))
    os.replace(tmp, VERSION_FILE)
    after = prompt_logprobs(client)
    delta = (max(abs(a - b) for a, b in zip(before, after))
             if before and after and len(before) == len(after) else None)
    info = client.get(f"{SGLANG_URL}/model_info", headers={"Authorization": f"Bearer {API_KEY}"}).json()
    log(f"swapped to v{latest['version']} from {latest['path']} in {time.time() - t0:.1f}s; "
        f"server weight_version={info.get('weight_version')}; "
        f"self-check max |Δ logprob| over {len(after or [])} tokens = {delta}")
    return True


# ----------------------------------------------------------------------------- pool mode
def pool_logprobs(url: str | None, lora: str | None = None) -> list[float] | None:
    if not url:
        return None
    try:
        r = hf_http.post_json(url + "/generate", {
            "text": CHECK_TEXT, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            "return_logprob": True, "logprob_start_len": 0, **({"lora_path": lora} if lora else {})}, timeout=120)
        return [x[0] for x in r["meta_info"]["input_token_logprobs"] if x[0] is not None]
    except Exception as e:
        log(f"self-check scoring failed: {e}")
        return None


def pool_swap(latest: dict) -> bool:
    extra = [VERSION_FILE] if VERSION_FILE else []
    msl_pool._install_auth(CFG)
    urls = msl_pool.pool_dir(CFG).engine_urls()
    probe = urls[0] if urls else None
    before = pool_logprobs(probe)
    t0 = time.time()
    try:
        out = msl_pool.load(CFG, latest["path"], latest["version"],
                            drain=os.environ.get("POOL_NO_DRAIN") != "1",
                            stagger=os.environ.get("POOL_NO_STAGGER") != "1", extra_files=extra)
    except Exception as e:
        log(f"pool swap to v{latest['version']} FAILED after {time.time() - t0:.1f}s: {e}")
        return False
    after = pool_logprobs(probe)
    delta = (max(abs(a - b) for a, b in zip(before, after))
             if before and after and len(before) == len(after) else None)
    vs = out["engines"]
    log(f"pool swapped to v{latest['version']} from {latest['path']}: load {out['seconds']}s "
        f"(phases {out.get('phase_seconds')}), total "
        f"{time.time() - t0:.1f}s; {sum(v == latest['version'] for v in vs.values())}/{len(vs)} engines at "
        f"v{latest['version']}; floor={out['floor']}; self-check max |Δ logprob| over {len(after or [])} "
        f"tokens on {probe} = {delta}")
    return True


def adapter_dir(path: str) -> str:
    """LATEST of a LoRA trainer names an adapter dir (publisher: hf/step_N with adapter_config.json); a merged export
    (MILES --save-hf) keeps its adapter in <export>/adapter."""
    p = Path(path)
    return str(p / "adapter") if not (p / "adapter_config.json").exists() and (p / "adapter").is_dir() else str(p)


def pool_swap_adapter(latest: dict) -> bool:
    extra = [VERSION_FILE] if VERSION_FILE else []
    msl_pool._install_auth(CFG)
    urls = msl_pool.pool_dir(CFG).engine_urls()
    probe = urls[0] if urls else None
    cur = msl_pool.current_adapter(CFG)
    before = pool_logprobs(probe, cur["name"] if cur else None)
    t0 = time.time()
    path = adapter_dir(latest["path"])
    try:
        out = msl_pool.load_adapter(CFG, path, latest["version"], extra_files=extra)
    except Exception as e:
        log(f"adapter load v{latest['version']} FAILED after {time.time() - t0:.1f}s: {e}")
        return False
    after = pool_logprobs(probe, out["name"])
    delta = (max(abs(a - b) for a, b in zip(before, after))
             if before and after and len(before) == len(after) else None)
    log(f"pool adapter -> {out['name']} from {path}: load {out['seconds']}s on {out['engines']} engines, total "
        f"{time.time() - t0:.1f}s; unloaded {len(out['unloaded'])}; self-check max |Δ logprob| over "
        f"{len(after or [])} tokens on {probe} = {delta}")
    return True


def pool_resync() -> None:
    if msl_pool.lora_mode(CFG):
        try:
            out = msl_pool.adapter_resync(CFG)
            if out["fixed"] or out["errors"]:
                log(f"adapter resync: {out}")
        except Exception as e:
            log(f"adapter resync failed: {e}")
        return
    try:
        out = msl_pool.resync(CFG, [VERSION_FILE] if VERSION_FILE else [])
        if out["lagging"]:
            log(f"resync: {out}")
    except Exception as e:
        log(f"resync failed: {e}")


def main() -> int:
    mode = f"pool {CFG['pool_id']}" if POOL_SPEC else SGLANG_URL
    log(f"watching {LATEST_FILE} for {mode}; serving v{served_version()}")
    if POOL_SPEC:
        while True:
            latest = read_latest()
            if latest and latest["version"] > served_version():
                if not Path(latest["path"]).is_dir():
                    log(f"LATEST points at missing {latest['path']}; waiting")
                else:
                    (pool_swap_adapter if msl_pool.lora_mode(CFG) else pool_swap)(latest)
            else:
                pool_resync()
            time.sleep(POLL_SECS)
    with httpx.Client(timeout=120) as client:
        while True:
            latest = read_latest()
            if latest and latest["version"] > served_version():
                if not Path(latest["path"]).is_dir():
                    log(f"LATEST points at missing {latest['path']}; waiting")
                else:
                    swap(client, latest)
            time.sleep(POLL_SECS)


if __name__ == "__main__":
    sys.exit(main())
