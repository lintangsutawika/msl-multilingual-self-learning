"""Exact tokens of every model call, captured in the harness (docs/agents/EXTERNAL_LAB_AGENT.md §5.1-5.2).

The forwarder (src/relay/node_forwarder.py; per request: CAPTURE_REQUEST) asks SGLang for logprobs + prompt / response token ids
and passes them through, with the weight version it decided stamped as metadata.msl. litellm keeps unknown choice
keys in choices[i].provider_specific_fields (prompt_token_ids, response_token_ids), keeps choices[i].logprobs and
sets unknown top-level keys (metadata) as attributes of the ModelResponse.

CapturingLLM overrides LLM._build_completion_result, the one place every accepted chat completion passes (agent steps
and condenser summaries alike; retried / invalid samples never reach it), and appends one call record to its sink.
The sink is a private attribute that model_copy shares, so the condenser's usage_id="condenser" copy writes to the
conversation's sink too. Records have the spool's field names (src/relay/node_forwarder.py _build_record), so
src/lab_credit/trials.py hands them to the trainer unchanged.

tokens=False (evals by default): ids and logprobs are not kept (counts, versions and the rest are).
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

from pydantic import PrivateAttr

from openhands.sdk import LLM

_TL = threading.local()


def _get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    v = getattr(obj, key, default)
    return default if v is None else v


def engine_version(meta) -> int | None:
    """SGLang's metadata.weight_version (min over metadata.weight_versions spans), as the forwarder reads it."""
    if not isinstance(meta, dict):
        return None
    try:
        spans = meta.get("weight_versions")
        if spans:
            return min(int(str(sp["version"]).strip()) for sp in spans)
        if meta.get("weight_version") is not None:
            return int(str(meta["weight_version"]).strip())
    except (ValueError, TypeError, KeyError):
        return None
    return None


def call_record(resp: Any, *, usage_id: str, tokens: bool = True, t0: float | None = None,
                sampling: dict | None = None) -> dict:
    """One call record (spool field names + message parts) from a litellm ModelResponse of an SGLang completion."""
    now = time.time()
    choices = _get(resp, "choices") or [None]
    ch = choices[0]
    psf = _get(ch, "provider_specific_fields") or {}
    prompt_ids = psf.get("prompt_token_ids") if isinstance(psf, dict) else None
    if prompt_ids is None:
        prompt_ids = _get(ch, "prompt_token_ids")
    resp_ids = None
    if isinstance(psf, dict):
        resp_ids = psf.get("response_token_ids") or psf.get("token_ids")
    if resp_ids is None:
        resp_ids = _get(ch, "response_token_ids") or _get(ch, "token_ids")
    lp = _get(ch, "logprobs")
    content = _get(lp, "content") or []
    logprobs = [_get(t, "logprob") for t in content]
    meta = _get(resp, "metadata")
    if meta is not None and not isinstance(meta, dict):
        try:
            meta = dict(meta)
        except Exception:
            meta = None
    msl = (meta or {}).get("msl") if isinstance(meta, dict) else None
    if isinstance(msl, dict) and "weight_version" in msl:
        wv, extra_v = msl.get("weight_version"), {
            "weight_version_source": msl.get("source"), "weight_version_floor": msl.get("floor"),
            "upstream": msl.get("upstream"), "lora_path": msl.get("lora_path"),
            "weight_version_end": msl.get("weight_version_end")}
    else:
        wv, extra_v = engine_version(meta), {"weight_version_source": "engine" if engine_version(meta) is not None
                                             else None}
    usage = _get(resp, "usage")
    details = _get(usage, "prompt_tokens_details")
    msg = _get(ch, "message")
    tcs = []
    for tc in _get(msg, "tool_calls") or []:
        fn = _get(tc, "function")
        tcs.append({"id": _get(tc, "id"), "type": "function",
                    "function": {"name": _get(fn, "name"), "arguments": _get(fn, "arguments")}})
    aligned = resp_ids is not None and len(resp_ids) == len(logprobs)
    rec = {
        "id": _get(resp, "id"),
        "ts": now,
        "t0": t0,
        "latency_s": None if t0 is None else round(now - t0, 3),
        "usage_id": usage_id,
        "weight_version": wv,
        **{k: v for k, v in extra_v.items() if v is not None},
        "prompt_token_ids": list(prompt_ids) if (tokens and prompt_ids is not None) else None,
        "response_token_ids": list(resp_ids) if (tokens and resp_ids is not None) else None,
        "response_logprobs": list(logprobs) if tokens else None,
        "ids_logprobs_aligned": aligned,
        "n_prompt_ids": None if prompt_ids is None else len(prompt_ids),
        "n_response_ids": None if resp_ids is None else len(resp_ids),
        "finish_reason": _get(ch, "finish_reason"),
        "sampling": sampling or {},
        "usage": {"prompt_tokens": _get(usage, "prompt_tokens"), "completion_tokens": _get(usage, "completion_tokens"),
                  "cached_tokens": _get(details, "cached_tokens")},
        "assistant_content": _get(msg, "content"),
        "reasoning_content": _get(msg, "reasoning_content"),
        "tool_calls": tcs,
    }
    return rec


# What a capturing call asks the forwarder for, per request (litellm_extra_body). NOT return_token_ids: OpenHands'
# Agent._maybe_emit_vllm_tokens would then read vLLM's response layout and raise on SGLang's.
CAPTURE_REQUEST = {"return_prompt_token_ids": True, "logprobs": True}


class CallSink:
    """A conversation's call records, in completion order (thread-safe). on_call(n) after every record."""

    def __init__(self, tag: str = "", on_call: Callable[[int], None] | None = None, require_ids: bool = False):
        self.tag, self.on_call, self.require_ids = tag, on_call, require_ids
        self.calls: list[dict] = []
        self.fatal: str | None = None
        self._lock = threading.Lock()
        self.listeners: list[Callable[[dict], None]] = []   # e.g. src.experience.stream.ExperienceStream.on_call

    def add(self, rec: dict) -> None:
        with self._lock:
            self.calls.append(rec)
            n = len(self.calls)
            if n == 1 and self.require_ids and not (rec.get("ids_logprobs_aligned") and rec.get("prompt_token_ids")):
                self.fatal = ("token capture is on but the first model call carries no aligned token ids / logprobs "
                              "(does the request ask for them -- litellm_extra_body return_prompt_token_ids -- and does the engine "
                              "return them?)")
        for fn in self.listeners:
            try:
                fn(rec)
            except Exception:
                pass
        if self.on_call is not None:
            try:
                self.on_call(n)
            except Exception:
                pass

    def snapshot(self) -> list[dict]:
        with self._lock:
            return list(self.calls)


class CapturingLLM(LLM):
    """openhands.sdk.LLM that records every accepted completion into its sink (shared by model_copy)."""

    _sink: Any = PrivateAttr(default=None)
    _tokens: bool = PrivateAttr(default=True)
    _tito: Any = PrivateAttr(default=None)  # src/agents/tito.py TitoClient (opt-in), shared with the condenser's copy
    _template_kwargs: Any = PrivateAttr(default=None)  # chat_template_kwargs for SGLang (e.g. preserve_thinking)

    def attach(self, sink: CallSink, tokens: bool = True, tito=None, template_kwargs: dict | None = None) -> "CapturingLLM":
        self._sink, self._tokens, self._tito, self._template_kwargs = sink, tokens, tito, template_kwargs or None
        return self

    def _transport_call(self, *, messages, enable_streaming: bool = False, **kwargs):
        """TITO: a call that extends this stream's previous one is sent as SGLang `input_ids` (the messages and tools
        still go along, for SGLang's tool-call / reasoning parsing); OpenHands' messages are not changed."""
        _TL.tito = None
        if self._template_kwargs:  # text mode and TITO alike: SGLang renders (and parses) with these
            eb = dict(kwargs.get("extra_body") or {})
            eb["chat_template_kwargs"] = {**(eb.get("chat_template_kwargs") or {}), **self._template_kwargs}
            kwargs["extra_body"] = eb
        if self._tito is not None and not enable_streaming:
            try:
                ids, req = self._tito.prepare(self.usage_id, messages, kwargs.get("tools"))
            except Exception as e:  # TITO must never break a call: render as without it
                from .tito import TitoRequest
                ids, req = None, TitoRequest("", (), False, f"render_error: {type(e).__name__}")
            _TL.tito = req
            if ids is not None:
                kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}), "input_ids": ids}
        return super()._transport_call(messages=messages, enable_streaming=enable_streaming, **kwargs)

    def completion(self, *args, **kwargs):
        _TL.t0 = time.time()
        return super().completion(*args, **kwargs)

    def _build_completion_result(self, resp):
        out = super()._build_completion_result(resp)
        if self._sink is not None:
            try:
                sampling = {k: getattr(self, k, None) for k in ("temperature", "top_p", "top_k", "max_output_tokens")}
                rec = call_record(resp, usage_id=self.usage_id, tokens=True, t0=getattr(_TL, "t0", None),
                                  sampling=sampling)
                req = getattr(_TL, "tito", None)
                if self._tito is not None and req is not None:
                    msg = (resp.choices[0].message.model_dump() if hasattr(resp.choices[0].message, "model_dump")
                           else dict(resp.choices[0].message))
                    self._tito.record(self.usage_id, req, rec.get("prompt_token_ids"), rec.get("response_token_ids"),
                                      msg)
                    rec["tito"] = {"stitched": req.stitched, "reason": req.reason, "n_input_ids": req.n_input_ids,
                                   "n_prefix": req.n_prefix}
                    if req.stitched and rec.get("n_prompt_ids") is not None and rec["n_prompt_ids"] != req.n_input_ids:
                        rec["tito"]["prompt_ids_differ"] = True  # SGLang did not sample on what was sent
                if not self._tokens:
                    rec["prompt_token_ids"] = rec["response_token_ids"] = rec["response_logprobs"] = None
                self._sink.add(rec)
            except Exception as e:  # capture must never break the agent
                self._sink.add({"id": getattr(resp, "id", None), "ts": time.time(), "usage_id": self.usage_id,
                                "capture_error": f"{type(e).__name__}: {e}", "ids_logprobs_aligned": False})
        return out


def tool_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {"_value": v}
    except Exception:
        return {"_raw": raw}
