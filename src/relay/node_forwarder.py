"""
Node-side bridge for the Modal reverse relay (harbor/relay/public_api.py), or (LOCAL_SOCKET /
LOCAL_PORT set) a local HTTP server for hpc-sandbox trials (see serve_local).

Runs on the vLLM node (same Slurm job as the server). Dials OUT to the relay's
WebSocket and holds it open; for each request frame the relay forwards, it calls
the local vLLM and sends the response back. This is the leg that makes a private
node reachable from Modal without accepting any inbound connection.

Env:
    RELAY_WS_URL    wss://<workspace>--tts-vllm-relay-web.modal.run/bridge
    RELAY_SECRET    shared secret (matches the Modal 'tts-relay' secret)
    VLLM_LOCAL_URL  local vLLM base, e.g. http://localhost:8000  (no trailing /v1)
    CAPTURE_DIR     (optional) spool dir; when set, every chat completion is recorded
                    there for the trainer (see "Rollout capture" below)
    WEIGHT_VERSION_FILE  (optional) file holding the served weight version (int)
    MAX_GEN_TOKENS  (optional) cap on the tokens one chat completion may generate
                    (0/unset = no cap; agents send no limit of their own)
    EPISODE_BUDGET  (optional) calls per episode (the calls between two validate scores) before
                    the trainer charges for each further call (spool_rollout's
                    SPOOL_EPISODE_BUDGET); each tool output then ends with a note of the
                    count, so the agent can see it (0/unset = no note)
    TRIAL_MAX_STEPS (optional) the agent's iteration cap (dispatch --max-iterations); the note then
                    also says how many agent steps are left (counted as requests that carry new
                    tool output, so condenser calls do not count), since a trial that runs into
                    the cap is charged (spool_rollout's SPOOL_ITER_CAP_REWARD)
    TRIAL_MAX_SECONDS (optional) the agent's wall-clock limit (task timeout x dispatch
                      --agent-timeout-multiplier); the note then also gives the time left, counted from
                      the trial's first model call
    FWD_MAX_CONNECTIONS (optional) concurrent upstream calls (default 2048). httpx's default pool is 100
                      connections, and a call waiting for one counts against RELAY_REQUEST_TIMEOUT: with more than
                      100 model calls in flight (hundreds of trials against a pool) calls queued here, not in SGLang,
                      and timed out as 502s.
    Token pass-through is PER REQUEST (no flag): a non-streaming chat completion that asks for token ids
                      (return_prompt_token_ids or return_token_ids true: the external lab agent with token capture
                      on, src/agents/capture.py) gets them back with logprobs and metadata.msl = {weight_version,
                      weight_version_end, source, floor, upstream, lora_path}: the version this forwarder decided
                      (what the spool records). A request that does not ask gets today's response (ids stripped,
                      logprobs only if it asked for them). With CAPTURE_DIR set (the shadow spool: off by default
                      on the experience path, deprecated) the spool record of an asking request is keyed by the response id, so the harness's
                      trajectories and the spool join call by call.
    UPSTREAM_HEALTH_PATH (optional, local mode) e.g. /health: the forwarder's own /health then also checks the
                      upstream (cached 5 s) and reports bridge_connected=false while it is down, so the dispatcher
                      holds new trials (as it does when the Modal relay loses its bridge). Unset: always healthy.

Inference pool (docs/port/inference-pool.md). Default: one local SGLang at VLLM_LOCAL_URL, as before.
    POOL_SPEC       (optional) an MSL pool spec (configs/pool/*.json): calls go to the pool's router
                    (re-read from <state_root>/<pool_id>/router.json, so a router moved by repair is
                    followed); BACKEND_API_KEY defaults to the pool's key file; WEIGHT_VERSION_FILE
                    defaults to the pool's floor file (<state_root>/<pool_id>/weight_version)
    UPSTREAM_URL    (optional) explicit upstream base instead (no /v1), e.g. a router URL
    ENGINE_WEIGHT_VERSION  1 = record the weight_version of the engine that served each call (SGLang
                    returns it in the response's metadata); default 1 with POOL_SPEC / UPSTREAM_URL,
                    else 0 (the version file only, unchanged single-node behaviour). A call whose
                    response has no integer version falls back to the version file.
    FWD_INCLUDE_LENT_TO  (optional, POOL_SPEC + POOL_ROUTING=engine) a run id: also route to the engines of pool
                    nodes lent to that run (pool.json "lent": {node: {"to": <run id>, "forward": true}}, set by
                    `scripts/port/pool.sh lend`; docs/port/platoon-lend.md), i.e. the engines a miles-tinker
                    backend trains and pushes weights to (TRAINER_BACKEND=platoon). Nodes lent to other runs, or
                    to this run but not yet checked and drained ("forward" unset), are never used. The router
                    does not list lent engines, so this needs engine routing; with no such engine ready the call
                    fails (502) and /health reports the upstream down, instead of falling back to the router.
    FWD_INCLUDE_UNLENT  (optional) 1/0: also route to the pool's unlent engines. Default 1, but 0 when
                    FWD_INCLUDE_LENT_TO is set: with the weight watcher off, unlent engines serve the pool's
                    policy (the base) forever, and every call they serve would be a stale sample.
    Weight versions on lent engines: the backend's disk-delta sync calls /update_weights_from_disk with
    weight_version=str(k), k = 1, 2, ... (the miles updater's sync counter; the first sync only records the baseline
    and leaves "0"), so SGLang reports k in each response's metadata and the record carries it
    (weight_version_source "engine"). A lent engine that restarted serves the base as "0" until the backend replays
    its deltas. The version-file fallback (floor) stays at the pool's version (0): conservative.
    LoRA pools: the backend never changes the lent engines' base; it loads each adapter version and names the newest
    one all of them hold in the run's adapter record (lent entry "adapter_record"). Calls to lent engines name that
    adapter (lora_path) and record its version (weight_version_source "adapter"), docs/port/lora-lending.md.
    Admin routes (SGLang's ADMIN_OPTIONAL endpoints: weight updates, pause, flush, ...) are never forwarded (403),
    whatever the key setup: with a single-key pool ("msl": {"single_key": true}) the injected key would unlock them.

Run (deps resolved by uv):
    uv run --with websockets --with httpx python harbor/relay/bridge.py
"""

import asyncio
import contextlib
import hashlib
import hmac
import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path

import httpx
import websockets

RELAY_WS_URL = os.environ.get("RELAY_WS_URL", "")  # unused in local mode (LOCAL_SOCKET / LOCAL_PORT)
RELAY_SECRET = os.environ["RELAY_SECRET"]
VLLM_LOCAL_URL = os.environ.get("VLLM_LOCAL_URL", "http://localhost:8000").rstrip("/")
BACKEND_API_KEY = os.environ.get("BACKEND_API_KEY", "")  # injected into forwarded (sglang) calls
# Node A episode receiver: /episodes/* routes HERE (not the model). The receiver
# is a separate HTTP service (src/loop/episode_receiver) on the trainer node.
EPISODE_RECEIVER_URL = os.environ.get("EPISODE_RECEIVER_URL", "").rstrip("/")
CAPTURE_DIR = os.environ.get("CAPTURE_DIR", "")
WEIGHT_VERSION_FILE = os.environ.get("WEIGHT_VERSION_FILE", "")
MAX_GEN_TOKENS = int(os.environ.get("MAX_GEN_TOKENS", "0") or 0)
EPISODE_BUDGET = int(os.environ.get("EPISODE_BUDGET", "0") or 0)
TRIAL_MAX_STEPS = int(os.environ.get("TRIAL_MAX_STEPS", "0") or 0)
TRIAL_MAX_SECONDS = int(os.environ.get("TRIAL_MAX_SECONDS", "0") or 0)
# Per-competition keys that sign `validate` scores (<dir>/<competition>/environment/score_key).
SCORE_KEYS_DIR = Path(os.environ.get("SCORE_KEYS_DIR", str(Path(__file__).resolve().parents[2] / "harbor_tasks" / "mlebench-low")))


def log(msg: str) -> None:
    print(f"[bridge] {msg}", flush=True, file=sys.stderr)


# --- Upstream: local SGLang (default), an explicit URL, or an inference pool ------------------------
POOL_SPEC = os.environ.get("POOL_SPEC", "")
UPSTREAM_URL = os.environ.get("UPSTREAM_URL", "").rstrip("/")
# engine: the forwarder picks the pool engine itself (sticky per trial, least loaded first); router: every
# call goes through the pool's sglang-router. The router (0.3.2) drops response_token_ids from chat
# completions, so captured calls need "engine" (router mode is fine with CAPTURE_DIR unset, e.g. evals).
POOL_ROUTING = os.environ.get("POOL_ROUTING", "engine")
ENGINE_WEIGHT_VERSION = os.environ.get("ENGINE_WEIGHT_VERSION", "1" if (POOL_SPEC or UPSTREAM_URL) else "0") == "1"
_POOL_DIR: Path | None = None
_POOL_KEY_FILE: Path | None = None
if POOL_SPEC:
    _spec = json.loads(Path(POOL_SPEC).read_text())
    _POOL_DIR = Path(_spec["state_root"]).expanduser() / _spec["pool_id"]
    _POOL_KEY_FILE = Path(_spec["state_root"]).expanduser() / ".keys" / _spec["pool_id"] / "api_key"
    if not WEIGHT_VERSION_FILE:
        WEIGHT_VERSION_FILE = str(_POOL_DIR / "weight_version")
# LoRA pool (spec "msl": {"lora": true}, see src/pool/msl_pool.py): every chat call names the newest adapter that all
# engines have loaded (<pool>/adapter.json, written by the weight watcher) via SGLang's lora_path, and its record
# carries that adapter's version (weight_version_source "adapter"): exact, since the request names its weights.
#
# Engines LENT to this forwarder's run (FWD_INCLUDE_LENT_TO) in a LoRA pool (docs/port/lora-lending.md) take the
# run's adapters instead: the backend (miles-tinker, disk-lora sync) has every lent engine load each version, then
# writes <trainer run>/adapters/current.json {"name", "version", "path"}; lend puts that path on the lent entries as
# "adapter_record". A call routed to a lent engine names that adapter and records its version (source "adapter");
# before the backend's first push there is no record and the call runs on the base (the engine's version, 0).
_POOL_LORA = bool(POOL_SPEC and (_spec.get("msl") or {}).get("lora"))
_adapter = {"t": 0.0, "rec": None}
_run_adapter = {"t": 0.0, "rec": None, "path": None}


def _run_adapter_record() -> dict | None:
    """The newest adapter every engine lent to this run holds (the backend's current.json), cached 3 s."""
    now = time.monotonic()
    if now - _run_adapter["t"] > 3.0:
        _run_adapter["t"] = now
        path = _up.get("adapter_record")
        try:
            rec = json.loads(Path(path).read_text()) if path else None
            if rec is not None and not (isinstance(rec.get("name"), str) and str(rec.get("version", "")).isdigit()):
                raise ValueError(f"malformed record {rec}")
            if rec != _run_adapter["rec"] and rec is not None:
                log(f"run adapter -> {rec.get('name')} (v{rec.get('version')})")
            _run_adapter["rec"] = rec
        except FileNotFoundError:
            _run_adapter["rec"] = None
        except Exception as e:
            log(f"run adapter record {path} unreadable ({e}); keeping {(_run_adapter['rec'] or {}).get('name')}")
    return _run_adapter["rec"]


def _call_adapter(base: str) -> dict | None:
    """The adapter a chat call to engine `base` names: the run's (lent engine) or the pool's (adapter.json)."""
    if not _POOL_LORA:
        return None
    if base in _up.get("lent_engines", ()):
        return _run_adapter_record()
    return _pool_adapter()


def _pool_adapter() -> dict | None:
    if not _POOL_LORA:
        return None
    now = time.monotonic()
    if now - _adapter["t"] > 3.0:
        _adapter["t"] = now
        try:
            rec = json.loads((_POOL_DIR / "adapter.json").read_text())
            if rec != _adapter["rec"]:
                log(f"pool adapter -> {rec.get('name')} (v{rec.get('version')})")
            _adapter["rec"] = rec
        except FileNotFoundError:
            _adapter["rec"] = None
        except Exception as e:
            log(f"pool adapter.json unreadable ({e}); keeping {(_adapter['rec'] or {}).get('name')}")
    return _adapter["rec"]


_REFRESH_SECS = 10.0
_NODE_MAX_AGE = 90.0      # a node file older than this is a dead node (harnessforge PoolDir.engine_urls)
_STICKY_IDLE = 1800.0     # a trial idle this long no longer counts towards its engine's load
FWD_INCLUDE_LENT_TO = os.environ.get("FWD_INCLUDE_LENT_TO", "").strip()
FWD_INCLUDE_UNLENT = os.environ.get("FWD_INCLUDE_UNLENT", "0" if FWD_INCLUDE_LENT_TO else "1") == "1"
if FWD_INCLUDE_LENT_TO and POOL_ROUTING != "engine":
    raise SystemExit("FWD_INCLUDE_LENT_TO needs POOL_ROUTING=engine: the pool's router never lists lent engines")
# SGLang's admin (ADMIN_OPTIONAL) routes: never forwarded from agents (see FWD_INCLUDE_LENT_TO above).
_ADMIN_ROUTES = ("/update_weights_from_disk", "/update_weights_from_tensor", "/update_weights_from_distributed",
                 "/update_weights_from_ipc", "/init_weights_update_group", "/destroy_weights_update_group",
                 "/pull_weights", "/begin_weight_update", "/end_weight_update", "/update_weight_version",
                 "/get_weights_by_name", "/weights_checker", "/release_memory_occupation",
                 "/resume_memory_occupation", "/flush_cache", "/abort_request", "/pause_generation",
                 "/continue_generation", "/set_internal_state", "/load_lora_adapter", "/unload_lora_adapter",
                 "/register_lora_adapter", "/start_profile", "/stop_profile", "/freeze_gc", "/slow_down",
                 "/configure_logging", "/parallelism_config", "/send_weights_to_remote_instance",
                 "/init_weights_send_group_for_remote_instance", "/get_remote_instance_transfer_engine_info",
                 "/remote_instance_transfer_engine_info", "/start_expert_distribution_record",
                 "/stop_expert_distribution_record", "/dump_expert_distribution_record", "/add_external_corpus",
                 "/remove_external_corpus", "/list_external_corpora", "/clear_hicache_storage_backend",
                 "/hicache/")


def _is_admin_route(path: str) -> bool:
    """Normalized (dot segments, repeated slashes, a /sessions/<trial> prefix) path is one of SGLang's admin routes."""
    import posixpath
    p = posixpath.normpath("/" + path.split("?", 1)[0])
    p = "/" + p.lstrip("/")
    p = re.sub(r"^/sessions/[^/]+", "", p) or "/"
    return any(p == r or p.startswith(r if r.endswith("/") else r + "/") for r in _ADMIN_ROUTES)


_up = {"url": "", "key": "", "t": 0.0, "engines": [], "lent_engines": set(), "adapter_record": None}
_sticky: dict[str, list] = {}       # trial -> [engine url, last use (monotonic)]
_inflight: dict[str, int] = {}      # engine url -> calls in flight through this forwarder
_bad: dict[str, float] = {}         # engine url -> monotonic time until which it is skipped


def _pool_engines() -> list[str]:
    """Ready engines of fresh, ready nodes (same rule as harnessforge PoolDir.engine_urls): the unlent ones
    (FWD_INCLUDE_UNLENT) plus those lent to FWD_INCLUDE_LENT_TO with "forward" set (also noted in
    _up["lent_engines"], with their run's adapter record in _up["adapter_record"])."""
    try:
        lent = {str(k): v for k, v in (json.loads((_POOL_DIR / "pool.json").read_text()).get("lent") or {}).items()}
    except Exception:
        lent = None   # unreadable mid-write: treat every node as lent to someone else this round
    urls, now = [], time.time()
    mine: set[str] = set()
    for ln in (lent or {}).values():
        if FWD_INCLUDE_LENT_TO and ln.get("to") == FWD_INCLUDE_LENT_TO and ln.get("adapter_record"):
            _up["adapter_record"] = ln["adapter_record"]
    for f in sorted((_POOL_DIR / "nodes").glob("*.json")):
        try:
            n = json.loads(f.read_text())
        except Exception:
            continue
        if lent is None:
            continue
        ln = lent.get(f.stem)
        if ln is None:
            use = FWD_INCLUDE_UNLENT
        else:
            use = bool(FWD_INCLUDE_LENT_TO) and ln.get("to") == FWD_INCLUDE_LENT_TO and ln.get("forward") is True
        if not use or n.get("status") != "ready" or now - n.get("updated_at", now) > _NODE_MAX_AGE:
            continue
        node_urls = [e["url"].rstrip("/") for e in n.get("engines", []) if e.get("ready")]
        urls += node_urls
        if ln is not None:
            mine.update(node_urls)
    if lent is not None:
        _up["lent_engines"] = mine
    return urls


def _refresh_upstream(force: bool = False) -> None:
    """Pool mode: (re)read the router URL, the engine list and the API key (they change on repair/restart)."""
    if not POOL_SPEC or (not force and time.monotonic() - _up["t"] < _REFRESH_SECS):
        return
    _up["t"] = time.monotonic()
    try:
        url = json.loads((_POOL_DIR / "router.json").read_text())["url"].rstrip("/")
        if url != _up["url"]:
            log(f"pool router -> {url}")
        _up["url"] = url
    except Exception as e:
        if not _up["url"]:
            log(f"pool router not available yet ({e})")
    if POOL_ROUTING == "engine":
        engines = _pool_engines()
        if engines != _up["engines"]:
            log(f"pool engines: {len(engines)} ready")
        _up["engines"] = engines
    if not os.environ.get("BACKEND_API_KEY"):
        try:
            _up["key"] = _POOL_KEY_FILE.read_text().strip()
        except Exception:
            pass


def _pick_engine(trial: str) -> str | None:
    """A trial stays on one engine (its prefix cache) while that engine is up; a new trial goes to the engine
    with the fewest calls in flight, then the fewest active trials."""
    now = time.monotonic()
    engines = [e for e in _up["engines"] if _bad.get(e, 0.0) < now]
    if not engines:
        return None
    cur = _sticky.get(trial)
    if cur and cur[0] in engines and trial != "_untagged":
        cur[1] = now
        return cur[0]
    for t in [t for t, (_, last) in _sticky.items() if now - last > _STICKY_IDLE]:
        del _sticky[t]
    active: dict[str, int] = {}
    for e, _ in _sticky.values():
        active[e] = active.get(e, 0) + 1
    e = min(engines, key=lambda u: (_inflight.get(u, 0), active.get(u, 0), hash((u, trial)) & 0xFFFF))
    if trial != "_untagged":
        _sticky[trial] = [e, now]
    return e


def _upstream_base(trial: str = "_untagged") -> str:
    if POOL_SPEC:
        _refresh_upstream()
        if POOL_ROUTING == "engine":
            e = _pick_engine(trial)
            if e:
                return e
            if FWD_INCLUDE_LENT_TO and not FWD_INCLUDE_UNLENT:
                # the router serves only unlent engines (the base): never a silent fallback there
                raise RuntimeError(f"no ready engine lent to {FWD_INCLUDE_LENT_TO} (pool {_POOL_DIR})")
        return _up["url"] or VLLM_LOCAL_URL
    return UPSTREAM_URL or VLLM_LOCAL_URL


def _upstream_desc() -> str:
    """_upstream_base() for log lines (never raises)."""
    try:
        base = _upstream_base()
    except RuntimeError as e:
        base = f"(none yet: {e})"
    if FWD_INCLUDE_LENT_TO:
        base += f" [engines lent to {FWD_INCLUDE_LENT_TO}{' + unlent' if FWD_INCLUDE_UNLENT else ' only'}]"
    return base


def _backend_key() -> str:
    if POOL_SPEC and not BACKEND_API_KEY:
        _refresh_upstream()
        return _up["key"]
    return BACKEND_API_KEY


def _engine_version(resp: dict) -> int | None:
    """weight_version the serving engine reported for this call (SGLang: response.metadata.weight_version, and
    metadata.weight_versions = per-token spans; the oldest span counts), or None."""
    ch = (resp.get("choices") or [{}])[0] if isinstance(resp.get("choices"), list) else {}
    for src in (resp.get("metadata"), resp.get("meta_info"), ch.get("meta_info") if isinstance(ch, dict) else None):
        if not isinstance(src, dict):
            continue
        try:
            spans = src.get("weight_versions")  # per-token spans: >1 only if weights changed mid-request
            if spans:
                return min(int(str(sp["version"]).strip()) for sp in spans)
            if src.get("weight_version") is not None:
                return int(str(src["weight_version"]).strip())
        except (ValueError, TypeError, KeyError):
            return None
    return None


# --- Rollout capture (lifelong loop, node B) ----------------------------------
# Every /v1/chat/completions that passes through is recorded as one spool line:
# exact prompt/response token ids + per-token logprobs as sampled by SGLang, the
# served weight version, and validate boundaries. Agents address the relay as
# /sessions/<trial>/v1/..., so the trial id comes from the path; the prefix is
# stripped before the call reaches SGLang. Capture must never break proxying.
_SESSION_RE = re.compile(r"^/sessions/([^/]+)(/v1/.*)$")
# `validate <file.csv>` or `python validate.py <file.csv>`, matched in the shell command only
# (not the tool-call summary text, which mentions "validate" in prose).
_VALIDATE_RE = re.compile(r"(?:^|[\s;&|(`/])validate(?:\.py)?\s+\S+")
_SCORE_RE = re.compile(r"score=([-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf|None))(?:\s+sig=([0-9a-f]{16}))?")
_score_keys: dict[str, bytes | None] = {}
_ID_FIELDS = ("prompt_token_ids", "response_token_ids", "token_ids")
_write_lock = threading.Lock()
_turns: dict[str, int] = {}


def _score_key(competition: str) -> bytes | None:
    """Signing key for a competition, or None when its task has none (probe/test trials)."""
    if competition not in _score_keys:
        try:
            _score_keys[competition] = (SCORE_KEYS_DIR / competition / "environment" / "score_key").read_bytes().strip()
        except OSError:
            _score_keys[competition] = None
    return _score_keys[competition]


def _split_scores(trial: str, text: str) -> tuple[list[str], list[str], bool]:
    """(accepted, rejected, signed) scores in tool output. When the trial's competition has a
    key, only `score=<s> sig=<hmac>` lines signed by the root-only grader count; an agent
    printing `score=...` itself is rejected."""
    competition = trial.split("__")[0]
    key = _score_key(competition)
    accepted, rejected = [], []
    for score, sig in _SCORE_RE.findall(text):
        if key is None:
            accepted.append(score)
            continue
        want = hmac.new(key, f"{competition}:{score}".encode(), hashlib.sha256).hexdigest()[:16]
        (accepted if sig and hmac.compare_digest(sig, want) else rejected).append(score)
    return accepted, rejected, key is not None


def _weight_version() -> int | None:
    if not WEIGHT_VERSION_FILE:
        return None
    try:
        with open(WEIGHT_VERSION_FILE) as f:
            return int(f.read().strip())
    except Exception:
        return None


def _text(content) -> str:
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return content or ""


def _command(tool_call: dict) -> str:
    """The shell command of a tool call (its JSON `command` argument), or ''."""
    try:
        args = json.loads((tool_call.get("function") or {}).get("arguments") or "{}")
    except Exception:
        return ""
    cmd = args.get("command") if isinstance(args, dict) else None
    return cmd if isinstance(cmd, str) else ""


def wants_ids(body: dict) -> bool:
    """The client asks for its tokens back (per request: the external agent's token capture)."""
    return bool(body.get("return_prompt_token_ids") or body.get("return_token_ids"))


def _prepare_chat(body: dict) -> dict:
    """Ask SGLang for token ids + logprobs; remember what the client asked for."""
    asked = {"logprobs": bool(body.get("logprobs")), "stream": bool(body.get("stream")), "ids": wants_ids(body)}
    if not asked["stream"]:
        body["logprobs"] = True
        body["return_prompt_token_ids"] = True
        body["return_token_ids"] = True
    return asked


def _cap_tokens(body: dict) -> bool:
    """Clamp the generation length to MAX_GEN_TOKENS; True if the cap was added to a request
    that set no limit. The agents set none, so a policy stuck in a repetition loop generated
    until the context filled (97k-token "WAIT WAIT ..." responses, 2026-11-04); a capped call
    ends with finish_reason "length"."""
    if MAX_GEN_TOKENS <= 0:
        return False
    limits = [k for k in ("max_tokens", "max_completion_tokens") if body.get(k) is not None]
    for k in limits:
        body[k] = min(int(body[k]), MAX_GEN_TOKENS)
    if not limits:
        body["max_tokens"] = MAX_GEN_TOKENS
    return not limits


_budget: dict[str, dict] = {}  # trial -> {"since": calls this episode, "seen": scores, "notes": {key: note}}


def _msg_key(m: dict) -> str:
    return m.get("tool_call_id") or hashlib.sha1(_text(m.get("content")).encode()).hexdigest()


def _add_note(m: dict, note: str) -> None:
    if isinstance(m.get("content"), list):
        m["content"] = [*m["content"], {"type": "text", "text": note}]
    else:
        m["content"] = (m.get("content") or "") + note


def _budget_notes(trial: str, req: dict) -> None:
    """End the newest tool output with the episode's call count (EPISODE_BUDGET): the trainer
    charges for calls past the budget, and without the count the agent could not see it coming.
    The count restarts when a fresh validate score arrives (one not seen in this trial before,
    or the answer to a call that visibly ran validate: spool_rollout's episode boundary).
    A note, once added, is re-added to the same message in every later request, so each
    prompt still extends the previous one token for token (the trainer joins calls into one
    sequence only then) and SGLang's prefix cache still hits."""
    st = _budget.setdefault(trial, {"since": 0, "steps": 0, "seen": set(), "notes": {}, "t0": time.time()})
    messages = req.get("messages") or []
    new_tools = []
    for m in reversed(messages):
        if m.get("role") == "assistant":
            break
        if m.get("role") == "tool":
            new_tools.append(m)
    obs_text = "\n".join(_text(m.get("content")) for m in new_tools)
    accepted, _, _ = _split_scores(trial, obs_text)
    if accepted:
        last = next((m for m in reversed(messages) if m.get("role") == "assistant"), {})
        ran = any(_VALIDATE_RE.search(_command(tc)) for tc in last.get("tool_calls") or [])
        if ran or any(x not in st["seen"] for x in accepted):
            st["since"] = 0
        st["seen"].update(accepted)
    st["since"] += 1
    for m in messages:
        if m.get("role") == "tool" and _msg_key(m) in st["notes"]:
            _add_note(m, st["notes"][_msg_key(m)])
    if new_tools and _msg_key(new_tools[0]) not in st["notes"]:
        st["steps"] += 1
        k = st["since"]
        parts = []
        if EPISODE_BUDGET > 0:
            over = f" ({k - EPISODE_BUDGET} over)" if k > EPISODE_BUDGET else ""
            parts.append(f"call {k} since your last validate score; budget {EPISODE_BUDGET}{over}. "
                         f"Calls past the budget lower your reward: validate an improved submission before then.")
        left = []
        if TRIAL_MAX_STEPS > 0:
            left.append(f"{max(0, TRIAL_MAX_STEPS - st['steps'])} of {TRIAL_MAX_STEPS} steps")
        if TRIAL_MAX_SECONDS > 0:
            mins = max(0, int(TRIAL_MAX_SECONDS - (time.time() - st["t0"]))) // 60
            left.append(f"{mins // 60}h{mins % 60:02d}m")
        if left:
            what = "either" if len(left) > 1 else ("steps" if TRIAL_MAX_STEPS > 0 else "time")
            parts.append(f"About {' and '.join(left)} left in this run; running out of {what} costs reward: "
                         f"have your final submission written before then.")
        note = "\n\n[" + " ".join(parts) + "]"
        st["notes"][_msg_key(new_tools[0])] = note
        _add_note(new_tools[0], note)


def _strip_for_client(resp: dict, asked: dict) -> None:
    """Keep relay payloads small and client-visible responses unchanged."""
    for ch in resp.get("choices") or []:
        for k in _ID_FIELDS:
            ch.pop(k, None)
        if not asked["logprobs"]:
            ch.pop("logprobs", None)


def _stamp_for_client(resp: dict, v_start, v_end, extra: dict | None) -> None:
    """A request that asked for its ids: ids and logprobs stay; the version this forwarder decided goes to
    metadata.msl."""
    ex = extra or {}
    meta = resp.get("metadata")
    if not isinstance(meta, dict):
        meta = {}
        resp["metadata"] = meta
    meta["msl"] = {"weight_version": v_start, "weight_version_end": v_end,
                   "source": ex.get("weight_version_source"), "floor": ex.get("weight_version_floor"),
                   "upstream": ex.get("upstream"), "lora_path": ex.get("lora_path")}


def _build_record(trial: str, req: dict, resp: dict, v_start, v_end, latency_s: float, extra: dict | None = None) -> dict:
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    lp = (ch.get("logprobs") or {}).get("content") or []
    response_ids = ch.get("response_token_ids") or ch.get("token_ids")
    logprobs = [t.get("logprob") for t in lp]
    messages = req.get("messages") or []
    # New observations since the agent's last turn = trailing non-assistant messages.
    new_obs = []
    for m in reversed(messages):
        if m.get("role") == "assistant":
            break
        new_obs.append(m)
    new_obs.reverse()
    obs_text = "\n".join(_text(m.get("content")) for m in new_obs if m.get("role") == "tool")
    scores, rejected_scores, scores_signed = _split_scores(trial, obs_text)
    tool_calls = msg.get("tool_calls") or []
    calls_validate = any(_VALIDATE_RE.search(_command(tc)) for tc in tool_calls)
    system = next((_text(m.get("content")) for m in messages if m.get("role") == "system"), "")
    turn = _turns.get(trial, 0)
    _turns[trial] = turn + 1
    return {
        "id": uuid.uuid4().hex,
        "ts": time.time(),
        "latency_s": round(latency_s, 3),
        "trial": trial,
        "turn": turn,
        "weight_version": v_start,
        "weight_version_end": v_end,
        "prompt_token_ids": ch.get("prompt_token_ids"),
        "response_token_ids": response_ids,
        "response_logprobs": logprobs,
        "ids_logprobs_aligned": response_ids is not None and len(response_ids) == len(logprobs),
        "finish_reason": ch.get("finish_reason"),
        "sampling": {k: req.get(k) for k in ("temperature", "top_p", "top_k", "presence_penalty", "max_tokens", "max_completion_tokens")},
        "n_messages": len(messages),
        "system_hash": hashlib.sha1(system.encode()).hexdigest()[:12],
        "assistant_content": msg.get("content"),
        "tool_calls": tool_calls,
        "calls_validate": calls_validate,
        "observed_validate_scores": scores,
        "rejected_validate_scores": rejected_scores,
        "scores_signed": scores_signed,
        "usage": resp.get("usage"),
        **(extra or {}),
    }


# Spool writes that fail (2026-11-10: the group hit its file quota for ~25 min and 713 calls
# were dropped, leaving gaps that mis-assign rewards) are kept in memory per trial, in order, and
# retried on the trial's next call and every RETRY_SECS by a background thread. A partly written
# line is cut back off so the file stays line-aligned. If a trial's backlog passes
# CAPTURE_MAX_PENDING lines it is dropped and a {"capture_gap": true} line is written instead
# (once possible): the trainer skips trials with a gap.
CAPTURE_MAX_PENDING = int(os.environ.get("CAPTURE_MAX_PENDING", "5000"))
RETRY_SECS = 30.0
_pending: dict[str, list[str]] = {}  # spool path -> lines not yet written, oldest first
_gap: set[str] = set()  # spool paths that lost lines for good; marker not yet written


def _write_lines(path: str, lines: list[str]) -> None:
    """Append lines, keeping the file line-aligned; raise on failure."""
    size = os.path.getsize(path) if os.path.exists(path) else 0
    try:
        with open(path, "a") as f:
            f.write("".join(lines))
    except Exception:
        try:
            os.truncate(path, size)  # drop a partial line
        except Exception:
            pass
        raise


def _flush(path: str) -> None:
    """Write path's backlog (and gap marker). Caller holds _write_lock. Raises on failure."""
    lines = list(_pending.get(path, []))
    if path in _gap:
        lines.append(json.dumps({"capture_gap": True, "ts": time.time()}) + "\n")
    if not lines:
        return
    _write_lines(path, lines)
    _pending.pop(path, None)
    if path in _gap:
        _gap.discard(path)
        log(f"capture: wrote gap marker to {os.path.basename(path)}")


def _append(trial: str, record: dict) -> None:
    safe = "".join(c for c in trial if c.isalnum() or c in "_-.") or "_untagged"
    path = os.path.join(CAPTURE_DIR, f"{safe}.jsonl")
    line = json.dumps(record) + "\n"
    with _write_lock:
        q = _pending.setdefault(path, [])
        q.append(line)
        try:
            _flush(path)
        except Exception as e:
            if len(q) > CAPTURE_MAX_PENDING:
                log(f"capture: {safe} backlog over {CAPTURE_MAX_PENDING}; dropping it and marking a gap")
                q.clear()
                _gap.add(path)
            log(f"capture write failed for trial={trial} ({e}); {len(q)} line(s) queued for retry")


def _retry_loop() -> None:
    while True:
        time.sleep(RETRY_SECS)
        with _write_lock:
            for path in set(_pending) | set(_gap):
                try:
                    _flush(path)
                    log(f"capture: backlog of {os.path.basename(path)} written")
                except Exception:
                    pass


# FWD_REQUEST_DEFAULTS='{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5,
#   "chat_template_kwargs": {"preserve_thinking": true}}': model-specific request settings (e.g. a model card's
# recommended sampling) applied to every chat completion that does not set them itself; chat_template_kwargs are
# merged key by key. Applied before capture, so each spool record's "sampling" shows what was actually used.
REQUEST_DEFAULTS = json.loads(os.environ.get("FWD_REQUEST_DEFAULTS") or "{}")
if not REQUEST_DEFAULTS and POOL_SPEC:  # or the pool spec's "msl": {"request_defaults": {...}} (model-specific settings)
    REQUEST_DEFAULTS = (json.loads(Path(POOL_SPEC).read_text()).get("msl") or {}).get("request_defaults") or {}


def _apply_request_defaults(req: dict) -> None:
    for k, v in REQUEST_DEFAULTS.items():
        if isinstance(v, dict) and isinstance(req.get(k, {}), dict):
            req[k] = {**v, **(req.get(k) or {})}
        elif req.get(k) is None:
            req[k] = v


# Anthropic Messages API (Claude Code; src/relay/anthropic_shim.py): POST [/sessions/<trial>]/v1/messages becomes one
# non-streaming /v1/chat/completions through handle() below (request defaults, token cap, budget notes, capture, engine
# choice all unchanged), and the completion goes back as an Anthropic message (JSON, or the SSE events of a streamed
# message when the client asked for a stream). /v1/messages/count_tokens is answered here (a rough estimate).
_MESSAGES_RE = re.compile(r"^(/sessions/[^/]+)?/v1/messages(/count_tokens)?/?$")


async def _anthropic_messages(frame: dict, client: httpx.AsyncClient, m: "re.Match") -> dict:
    try:  # run as a script (python src/relay/node_forwarder.py): the shim is a sibling module
        import anthropic_shim as shim
    except ImportError:
        from src.relay import anthropic_shim as shim

    def err(status: int, message: str) -> dict:
        return {"id": frame["id"], "status": status, "body": json.dumps(shim.anthropic_error(status, message)),
                "content_type": "application/json"}

    try:
        body = json.loads(frame["body"] or "{}")
    except ValueError as e:
        return err(400, f"invalid JSON: {e}")
    if m.group(2):
        return {"id": frame["id"], "status": 200, "body": json.dumps({"input_tokens": shim.count_tokens(body)}),
                "content_type": "application/json"}
    try:
        req = shim.anthropic_to_openai(body)
    except Exception as e:  # noqa: BLE001 - a malformed request: tell the client, do not crash
        return err(400, f"cannot translate request: {type(e).__name__}: {e}")
    sub = {"id": frame["id"], "method": "POST", "path": f"{m.group(1) or ''}/v1/chat/completions", "query": "",
           "body": json.dumps(req)}
    r = await handle(None, None, sub, client)
    if r["status"] != 200:
        text = r["body"] or ""
        if r["status"] == 400 and ("context length" in text or "maximum context" in text or "too long" in text):
            # Claude Code compacts its history on this message
            return err(400, f"prompt is too long: {text[:300]}")
        return err(r["status"] if r["status"] in (400, 401, 404, 413, 429) else 500 if r["status"] < 500 else r["status"],
                   f"upstream {r['status']}: {text[:500]}")
    try:
        msg = shim.openai_to_anthropic(json.loads(r["body"]), model=body.get("model"))
    except Exception as e:  # noqa: BLE001
        return err(500, f"cannot translate response: {type(e).__name__}: {e}")
    if body.get("stream"):
        return {"id": frame["id"], "status": 200, "body": shim.anthropic_sse(msg), "content_type": "text/event-stream"}
    return {"id": frame["id"], "status": 200, "body": json.dumps(msg, ensure_ascii=False),
            "content_type": "application/json"}


async def handle(ws, send_lock: asyncio.Lock, frame: dict, client: httpx.AsyncClient) -> None:
    """Proxy one relayed request to the local vLLM and return the response frame."""
    _am = _MESSAGES_RE.match(frame.get("path") or "") if frame.get("method") == "POST" else None
    if _am:
        resp = await _anthropic_messages(frame, client, _am)
        if ws is None:
            return resp
        payload = await asyncio.to_thread(json.dumps, resp)
        try:
            async with send_lock:
                await ws.send(payload)
        except Exception as e:
            log(f"dropping response {frame['id']}: ws send failed ({e})")
        return None
    try:
        path = frame["path"]
        trial = "_untagged"
        m = _SESSION_RE.match(path)
        if m:
            trial, path = m.group(1), m.group(2)
        _is_episode = path.startswith("/episodes/")
        if not _is_episode and _is_admin_route(path):
            log(f"refused admin route {path.split('?', 1)[0]!r} (trial={trial})")
            resp = {"id": frame["id"], "status": 403, "content_type": "application/json",
                    "body": json.dumps({"error": {"message": "admin routes are not forwarded"}})}
            if ws is None:
                return resp
            async with send_lock:
                await ws.send(json.dumps(resp))
            return None
        _base = EPISODE_RECEIVER_URL if _is_episode else _upstream_base(trial)
        url = _base + path
        if frame.get("query"):
            url += "?" + frame["query"]
        _key = _backend_key()
        _auth = ({"authorization": f"Bearer {_key}"} if (_key and not _is_episode) else {})
        content = frame["body"].encode()
        capture = None
        cap_added = False
        _adp = None
        _asks = '"return_' in frame.get("body", "")  # cheap pre-check; wants_ids decides on the parsed body
        if (CAPTURE_DIR or _asks or MAX_GEN_TOKENS or EPISODE_BUDGET or TRIAL_MAX_STEPS or TRIAL_MAX_SECONDS or REQUEST_DEFAULTS or _POOL_LORA) and frame["method"] == "POST" and path.endswith("/chat/completions"):
            try:
                req = json.loads(frame["body"])
                _apply_request_defaults(req)
                cap_added = _cap_tokens(req)
                _adp = _call_adapter(_base)
                if _adp:
                    req["lora_path"] = _adp["name"]
                if (EPISODE_BUDGET > 0 or TRIAL_MAX_STEPS > 0 or TRIAL_MAX_SECONDS > 0) and trial != "_untagged":
                    _budget_notes(trial, req)
                if CAPTURE_DIR or wants_ids(req):
                    asked = _prepare_chat(req)
                    if not asked["stream"]:
                        capture = (req, asked, _weight_version(), time.monotonic())
                content = json.dumps(req).encode()
            except Exception as e:
                log(f"capture prepare failed ({e}); forwarding unchanged")
        headers = {"content-type": "application/json", **_auth}
        _inflight[_base] = _inflight.get(_base, 0) + 1
        try:
            r = await client.request(frame["method"], url, content=content, headers=headers)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadError):
            if not POOL_SPEC or _is_episode:
                raise
            # Engine or router gone (node died, repaired, pool restarted): skip that upstream for 30 s,
            # re-read the pool state and the key, move the trial to another engine, retry once.
            _bad[_base] = time.monotonic() + 30.0
            _sticky.pop(trial, None)
            _refresh_upstream(force=True)
            new_base = _upstream_base(trial)   # may raise (lent-only mode, nothing ready): finally then decrements _base
            _inflight[_base] -= 1
            old_base, _base = _base, new_base
            _inflight[_base] = _inflight.get(_base, 0) + 1
            log(f"upstream {old_base} failed; retrying trial={trial} on {_base}")
            url = _base + url[len(old_base):]
            _key = _backend_key()
            headers = {"content-type": "application/json", **({"authorization": f"Bearer {_key}"} if _key else {})}
            r = await client.request(frame["method"], url, content=content, headers=headers)
        finally:
            _inflight[_base] -= 1
        if _adp and r.status_code == 400 and "never been loaded" in r.text and POOL_SPEC:
            # LoRA: this engine lacks the named adapter (restarted after the backend's last push; the backend reloads
            # its resident adapters at its next command): skip it for 60 s, move the trial, retry once elsewhere
            _bad[_base] = time.monotonic() + 60.0
            _sticky.pop(trial, None)
            new_base = _upstream_base(trial)
            if new_base != _base:
                log(f"engine {_base} lacks adapter {_adp['name']}; retrying trial={trial} on {new_base}")
                url = new_base + url[len(_base):]
                _base = new_base
                _inflight[_base] = _inflight.get(_base, 0) + 1
                try:
                    r = await client.request(frame["method"], url, content=content, headers=headers)
                finally:
                    _inflight[_base] -= 1
        if cap_added and r.status_code == 400 and "context length" in r.text:
            # SGLang rejects prompt + max_tokens beyond the context; this close to the limit
            # the remaining room is already below the cap, so send the call without it.
            req.pop("max_tokens", None)
            content = json.dumps(req).encode()
            r = await client.request(frame["method"], url, content=content, headers=headers)
        body_text = r.text
        if capture is not None and r.status_code == 200:
            req, asked, v_start, t0 = capture
            try:
                resp = await asyncio.to_thread(json.loads, body_text)
                v_end, extra = _weight_version(), None
                if ENGINE_WEIGHT_VERSION:
                    # Pool: engines swap independently; the version of the engine that served the call is
                    # exact (SGLang serves a request entirely under one version: the swap takes the model
                    # update writer lock). The floor file (min over engines) is the conservative fallback.
                    ev = _engine_version(resp)
                    extra = {"weight_version_source": "engine" if ev is not None else "floor",
                             "weight_version_floor": [v_start, v_end], "upstream": _base}
                    if _adp:  # LoRA: the engine reports the base (0); the adapter named in the request counts
                        ev = int(_adp["version"])
                        extra.update(weight_version_source="adapter", lora_path=_adp["name"])
                    if ev is not None:
                        v_start = v_end = ev
                if CAPTURE_DIR:
                    record = _build_record(trial, req, resp, v_start, v_end, time.monotonic() - t0, extra)
                    if asked["ids"] and resp.get("id"):
                        record["id"] = str(resp["id"])  # the harness keys its calls by the response id
                    await asyncio.to_thread(_append, trial, record)
                if asked["ids"]:
                    _stamp_for_client(resp, v_start, v_end, extra)
                else:
                    _strip_for_client(resp, asked)
                body_text = await asyncio.to_thread(json.dumps, resp)
            except Exception as e:
                log(f"capture failed for trial={trial} ({e}); response passed through")
        resp = {
            "id": frame["id"],
            "status": r.status_code,
            "body": body_text,
            "content_type": r.headers.get("content-type", "application/json"),
        }
    except Exception as e:  # return a 502 rather than dropping the request
        resp = {
            "id": frame["id"],
            "status": 502,
            "body": json.dumps({"error": {"message": f"bridge->vllm failed: {e}"}}),
            "content_type": "application/json",
        }
    # Serialize the vLLM response body (a completion, up to ~100s of KB) off the
    # event loop -- a synchronous json.dumps of a large payload here would block the
    # loop and starve the WebSocket keepalive (missed pongs -> the relay drops us
    # with a 1011). See main()'s ping settings.
    if ws is None:  # local mode (serve_local): the HTTP handler returns the response itself
        return resp
    payload = await asyncio.to_thread(json.dumps, resp)
    # Serialize sends: concurrent handle() tasks writing the same socket would
    # interleave frames and trip a 1002 protocol error on the relay. If the socket
    # dropped while this request was in flight, log and drop -- the relay will time
    # the request out; a raw exception here is an unretrieved-task traceback.
    try:
        async with send_lock:
            await ws.send(payload)
    except Exception as e:
        log(f"dropping response {frame['id']}: ws send failed ({e})")


UPSTREAM_HEALTH_PATH = os.environ.get("UPSTREAM_HEALTH_PATH", "")
_up_health = {"t": 0.0, "ok": True}


async def _upstream_ok(client: httpx.AsyncClient) -> bool:
    if not UPSTREAM_HEALTH_PATH:
        return True
    if time.monotonic() - _up_health["t"] > 5:
        base = "(no upstream)"
        try:
            # (lent-only mode with no lent engine ready: _upstream_base raises -> down, so new trials wait)
            base = _upstream_base()
            r = await client.get(base + UPSTREAM_HEALTH_PATH, timeout=10,
                                 headers={"authorization": f"Bearer {BACKEND_API_KEY}"} if BACKEND_API_KEY else {})
            ok = r.status_code == 200
        except Exception:
            ok = False
        if ok != _up_health["ok"]:
            log(f"upstream {base}{UPSTREAM_HEALTH_PATH} {'back up' if ok else 'DOWN'}")
        _up_health.update(t=time.monotonic(), ok=ok)
    return _up_health["ok"]


def _client() -> httpx.AsyncClient:
    n = int(os.environ.get("FWD_MAX_CONNECTIONS", "2048"))
    return httpx.AsyncClient(timeout=float(os.environ.get("RELAY_REQUEST_TIMEOUT", "600")),
                             limits=httpx.Limits(max_connections=n, max_keepalive_connections=min(n, 512)))


async def serve_local(client: httpx.AsyncClient) -> None:
    """Local mode (hpc-sandbox, no Modal relay): serve the relay's routes over HTTP on a Unix socket
    (LOCAL_SOCKET; hpc-sandbox pods reach it as an upstream, http://llm:<port>) and/or 127.0.0.1:LOCAL_PORT (host
    side: the dispatcher's health check, the startup probe). Each request becomes the frame the relay would have
    sent, so capture, budget notes and the token cap are unchanged. Requests need Authorization: Bearer
    RELAY_SECRET, as through the relay."""
    from aiohttp import web

    seq = 0

    async def route(request: "web.Request") -> "web.Response":
        nonlocal seq
        if request.path == "/health":
            up = await _upstream_ok(client)
            return web.json_response({"ok": True, "bridge_connected": up, "upstream_ok": up, "mode": "local"})
        # Bearer (OpenAI clients) or x-api-key (Anthropic clients: Claude Code's ANTHROPIC_API_KEY)
        if RELAY_SECRET and request.headers.get("authorization", "") != f"Bearer {RELAY_SECRET}" \
                and not hmac.compare_digest(request.headers.get("x-api-key", ""), RELAY_SECRET):
            return web.json_response({"error": {"message": "unauthorized"}}, status=401)
        seq += 1
        frame = {"id": seq, "method": request.method, "path": request.path, "query": request.query_string,
                 "body": await request.text()}
        resp = await handle(None, None, frame, client)
        return web.Response(status=resp["status"], text=resp["body"],
                            content_type=(resp["content_type"] or "application/json").split(";")[0].strip())

    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", route)
    runner = web.AppRunner(app, keepalive_timeout=75)
    await runner.setup()
    sock, port = os.environ.get("LOCAL_SOCKET"), os.environ.get("LOCAL_PORT")
    if sock:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(sock)
        os.makedirs(os.path.dirname(sock), exist_ok=True)
        await web.UnixSite(runner, sock).start()
        os.chmod(sock, 0o600)  # only our uid (the pods' relays run as our uid)
        log(f"local mode: listening on unix:{sock}")
    if port:
        await web.TCPSite(runner, "127.0.0.1", int(port)).start()
        log(f"local mode: listening on http://127.0.0.1:{port}")
    log(f"local mode: forwarding to {_upstream_desc()}" + (f" (pool {POOL_SPEC})" if POOL_SPEC else ""))
    await asyncio.Event().wait()


async def main() -> None:
    if os.environ.get("LOCAL_SOCKET") or os.environ.get("LOCAL_PORT"):
        if CAPTURE_DIR:
            os.makedirs(CAPTURE_DIR, exist_ok=True)
            log(f"capturing chat completions -> {CAPTURE_DIR} (version file: {WEIGHT_VERSION_FILE or 'none'})")
            threading.Thread(target=_retry_loop, daemon=True).start()
        async with _client() as client:
            await serve_local(client)
        return
    headers = {"Authorization": f"Bearer {RELAY_SECRET}"}
    if CAPTURE_DIR:
        os.makedirs(CAPTURE_DIR, exist_ok=True)
        log(f"capturing chat completions -> {CAPTURE_DIR} (version file: {WEIGHT_VERSION_FILE or 'none'})")
        threading.Thread(target=_retry_loop, daemon=True).start()
    async with _client() as client:
        while True:
            try:
                async with websockets.connect(
                    RELAY_WS_URL,
                    additional_headers=headers,
                    max_size=None,
                    # A momentarily-busy loop on either end must not be a death
                    # sentence: at 64-way concurrency the relay/bridge loops spend
                    # bursts shuttling large SWE-bench payloads, and a 20s pong
                    # deadline was tripping 1011 keepalive timeouts that dropped
                    # every in-flight request. Ping less often, wait far longer.
                    ping_interval=30,
                    ping_timeout=90,
                ) as ws:
                    log(f"connected to relay; forwarding to {_upstream_desc()}")
                    send_lock = asyncio.Lock()  # one per connection
                    async for msg in ws:
                        # Parse the (large) request frame off the loop so keepalives
                        # keep flowing while a hefty prompt body deserializes.
                        frame = await asyncio.to_thread(json.loads, msg)
                        asyncio.create_task(handle(ws, send_lock, frame, client))
            except Exception as e:
                log(f"disconnected ({e}); reconnecting in 5s")
                await asyncio.sleep(5)


if __name__ == "__main__":
    asyncio.run(main())
