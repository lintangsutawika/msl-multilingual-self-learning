"""Token-in-token-out (TITO) for the external lab agent's model calls (opt-in: --ak tito=on / LAB_TITO=1).

Without TITO, SGLang renders every call's messages from scratch: the model's earlier turns come back as the chat
template's rendering of the messages OpenHands parsed from them. Qwen3.5's template renders an earlier assistant turn
as '<think>\\n' + reasoning + '\\n</think>\\n\\n' + content + its tool calls re-serialised; OpenHands does not send the
reasoning back, and the model's own whitespace / tool-call text / several tool calls / a cut completion differ from the
re-rendering, so the next prompt no longer extends prompt + completion and the trainer starts a new segment (2.6
segments per experiment in text mode). With TITO a call whose messages extend the previous call's is sampled on

    previous prompt ids + previous sampled ids [+ the end token, if the completion was cut] + suffix

sent as SGLang's `input_ids`, where `suffix` is the model's own chat template's rendering of the new messages and
the generation prompt: the text after the previous assistant turn's end marker in a render of the whole conversation
(the same boundary rules as platoon's gateway/tito.py: TitoSession / TitoStitcher). Earlier tokens are never
re-rendered: what the model sees is unchanged except that its own earlier turns are its sampled tokens. The messages
(and tools) are still sent, for SGLang's tool-call and reasoning parsing; OpenHands' view of the conversation is
unchanged. Anything else -- the condenser rewrote the history, a new user message makes the template re-render earlier
turns (Qwen3.5 drops past thinking after a new user query), the tools changed, the reply was not echoed back, the
completion ended on another stop token -- is rendered from scratch by SGLang as without TITO and starts a new stream.
Every decision is counted with its reason (TitoStats; per call in the trajectory's metrics.extra.tito).

Rendering: the tokenizer's own chat template (transformers apply_chat_template), on the messages normalised as SGLang
does before templating (tool-call arguments parsed from JSON; tools as their `function` objects).
"""
from __future__ import annotations

import copy
import json
import threading
from dataclasses import dataclass, field
from typing import Any

TITO_REASONS = ("stitched", "first", "request_changed", "history_changed", "reply_dropped_or_changed",
                "no_new_messages", "rerender_differs", "no_end_marker", "unclean_boundary", "other_stop_token",
                "render_error", "no_tokens")


def _dumps(v: Any) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False, default=str)


def _without_none(v: Any) -> Any:
    """None fields and prompt-caching markers dropped (they move between calls without changing the text)."""
    if isinstance(v, dict):
        return {str(k): _without_none(x) for k, x in v.items() if x is not None and k not in ("cache_control",)}
    if isinstance(v, (list, tuple)):
        return [_without_none(x) for x in v]
    return v


def content_text(c: Any) -> str:
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in c)
    return str(c)


def _args(a: Any) -> Any:
    if isinstance(a, str):
        try:
            return json.loads(a)
        except Exception:
            return a
    return a


def normalize_messages(messages: list[dict]) -> list[dict]:
    """The messages as SGLang templates them: tool-call arguments parsed from their JSON strings."""
    out = []
    for m in messages:
        m = copy.deepcopy(dict(m))
        tcs = m.get("tool_calls")
        if tcs:
            new = []
            for tc in tcs:
                tc = dict(tc)
                fn = dict(tc.get("function") or {})
                fn["arguments"] = _args(fn.get("arguments"))
                tc["function"] = fn
                new.append(tc)
            m["tool_calls"] = new
        out.append(m)
    return out


def normalize_tools(tools: list | None) -> list | None:
    if not tools:
        return None
    return [t.get("function", t) if isinstance(t, dict) else t for t in tools]


def canonical_messages(messages: list[dict]) -> tuple[str, ...]:
    return tuple(_dumps(_without_none(m)) for m in normalize_messages(messages))


def canonical_reply(message: dict, with_reasoning: bool = False) -> str:
    """An assistant turn by role, content (trimmed) and tool calls (name, parsed arguments; ids ignored). Reasoning
    is compared only when both sides carry it: OpenHands does not echo it, and the stream keeps the sampled reasoning
    tokens anyway."""
    calls = []
    for tc in message.get("tool_calls") or ():
        fn = tc.get("function") or {}
        calls.append([fn.get("name"), _args(fn.get("arguments"))])
    d = {"role": message.get("role"), "content": content_text(message.get("content")).strip(), "tool_calls": calls}
    if with_reasoning:
        d["reasoning"] = content_text(message.get("reasoning_content")).strip()
    return _dumps(d)


class ChatRenderer:
    """The model's chat template + tokenizer (transformers), as SGLang renders requests."""

    def __init__(self, tokenizer_path: str, tokenizer=None):
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.tokenizer = tokenizer
        stops = []
        for name in ("<|im_end|>", "<|endoftext|>"):
            i = tokenizer.convert_tokens_to_ids(name)
            if isinstance(i, int) and i != getattr(tokenizer, "unk_token_id", None) and i >= 0:
                stops.append(i)
        if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in stops:
            stops.append(tokenizer.eos_token_id)
        self.stop_tokens = stops
        self.stop_texts = {t: tokenizer.decode([t]) for t in stops}

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def render_text(self, messages: list[dict], tools: list | None, add_generation_prompt: bool, **template_kwargs) -> str:
        return self.tokenizer.apply_chat_template(normalize_messages(messages), tools=normalize_tools(tools),
                                                  tokenize=False, add_generation_prompt=add_generation_prompt,
                                                  **template_kwargs)

    def template_knows(self, name: str) -> bool:
        """Whether the chat template reads this kwarg (Qwen3.6's reads preserve_thinking; Qwen3.5-9B's does not)."""
        return name in str(getattr(self.tokenizer, "chat_template", "") or "")


@dataclass
class TitoSession:
    key: str
    messages: tuple[str, ...]
    reply: str
    tokens: list[int] = field(repr=False)
    cut: bool


@dataclass
class TitoRequest:
    key: str
    messages: tuple[str, ...]
    stitched: bool
    reason: str
    n_input_ids: int | None = None
    n_prefix: int | None = None


class TitoStats:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = 0
        self.stitched = 0
        self.reasons: dict[str, int] = {}

    def count(self, r: TitoRequest) -> None:
        with self.lock:
            self.calls += 1
            self.stitched += int(r.stitched)
            self.reasons[r.reason] = self.reasons.get(r.reason, 0) + 1

    def summary(self) -> dict:
        with self.lock:
            return {"calls": self.calls, "stitched": self.stitched, "reasons": dict(sorted(self.reasons.items()))}


class TitoClient:
    """Per-conversation TITO state: one stream per usage_id (the agent's; the condenser's summary calls are their own
    one-call streams). Shared by an LLM and its model_copy (the condenser copy)."""

    def __init__(self, renderer: ChatRenderer, template_kwargs: dict | None = None, stitch: str = "suffix"):
        """stitch: "suffix" (default) appends the template's rendering of the NEW messages (in context) to the raw
        stream whatever the template would do to earlier turns; "extend" (conservative) also requires the full
        re-render to extend the previous history render (platoon's rule: a real user turn that makes Qwen drop past
        thinking falls back)."""
        if stitch not in ("suffix", "extend"):
            raise ValueError(f"tito_stitch must be suffix or extend, got {stitch!r}")
        self.stitch_mode = stitch
        self.r = renderer
        self.kw = dict(template_kwargs or {})  # chat_template_kwargs sent with every call (e.g. preserve_thinking)
        self.sessions: dict[str, TitoSession] = {}
        self.stats = TitoStats()
        self._clean = {t: self.r.encode(txt + "\n<x>") == [t, *self.r.encode("\n<x>")]
                       for t, txt in self.r.stop_texts.items()}

    def request_key(self, tools: list | None) -> str:
        return _dumps({"tools": normalize_tools(tools), "template_kwargs": self.kw})

    def _end_marker(self, text: str):
        best = None
        for tok, marker in self.r.stop_texts.items():
            if not marker:
                continue
            at = text.rfind(marker)
            if at >= 0 and (best is None or at + len(marker) > best[0]):
                best = (at + len(marker), tok)
        return best

    def _suffix_start(self, full: str, history: str):
        """(index in `full` just after the last historical assistant turn's end marker, that end token), or None."""
        opener = "<|im_start|>assistant"
        gen = full.rfind(opener)              # the generation prompt's assistant turn
        last = full.rfind(opener, 0, gen)     # the echoed assistant turn
        if gen < 0 or last < 0:
            return None
        first = None  # the earliest end marker after the echoed turn's opener
        for tok, marker in self.r.stop_texts.items():
            if not marker:
                continue
            at = full.find(marker, last)
            if 0 <= at < gen and (first is None or at < first[0]):
                first = (at, tok, len(marker))
        if first is None:
            return None
        best = (first[0] + first[2], first[1])
        # the history render must end the same way (its last assistant turn closed by the same marker)
        hm = self._end_marker(history)
        if hm is None or history[hm[0]:].strip() or hm[1] != best[1]:
            return None
        return best

    def prepare(self, stream: str, messages: list[dict], tools: list | None) -> tuple[list[int] | None, TitoRequest]:
        """(input_ids or None, the request's TITO record) for a call on `stream`."""
        key, canon = self.request_key(tools), canonical_messages(messages)
        s = self.sessions.get(stream)
        if s is None:
            return None, TitoRequest(key, canon, False, "first")
        ids, reason, n_prefix = self._stitch(s, messages, tools, key, canon)
        return ids, TitoRequest(key, canon, ids is not None, reason, len(ids) if ids else None, n_prefix)

    def _stitch(self, s: TitoSession, messages, tools, key, canon):
        n = len(s.messages)
        if key != s.key:
            return None, "request_changed", None
        if canon[:n] != s.messages:
            return None, "history_changed", None
        if len(canon) <= n or canonical_reply(messages[n]) != s.reply:
            return None, "reply_dropped_or_changed", None
        if len(canon) == n + 1:
            return None, "no_new_messages", None
        try:
            full = self.r.render_text(messages, tools, True, **self.kw)
            history = self.r.render_text(messages[: n + 1], tools, False, **self.kw)
        except Exception:
            return None, "render_error", None
        if self.stitch_mode == "extend":
            if not full.startswith(history):
                return None, "rerender_differs", None
            m = self._end_marker(history)
            if m is None or history[m[0]:].strip():
                return None, "no_end_marker", None
            cut_at, end_tok = m
        else:
            # suffix: the text after the echoed assistant turn's end marker IN THE FULL RENDER (so the new messages are
            # rendered with their neighbours: Qwen groups consecutive tool messages into one user turn and closes it
            # by what follows), whatever the template did to the earlier turns. The new messages hold no assistant
            # turn, so the echoed turn is the last one before the generation prompt's.
            m = self._suffix_start(full, history)
            if m is None:
                return None, "no_end_marker", None
            cut_at, end_tok = m
        if not self._clean.get(end_tok, False):
            return None, "unclean_boundary", None
        toks = list(s.tokens)
        if s.cut:
            toks.append(end_tok)  # the turn the template closes: a prompt token (masked in training)
        elif not toks or toks[-1] != end_tok:
            return None, "other_stop_token", None
        return toks + self.r.encode(full[cut_at:]), "stitched", len(toks)

    def record(self, stream: str, req: TitoRequest, prompt_ids: list[int] | None, response_ids: list[int] | None,
               reply: dict) -> None:
        """After a sampled call: its stream (prompt + sampled ids exactly as SGLang returned them)."""
        self.stats.count(req)
        if not prompt_ids or response_ids is None:
            self.sessions.pop(stream, None)  # no ids: nothing to extend (counted on the next call as "first")
            return
        self.sessions[stream] = TitoSession(key=req.key, messages=req.messages, reply=canonical_reply(reply),
                                            tokens=list(prompt_ids) + list(response_ids),
                                            cut=not response_ids or response_ids[-1] not in self.r.stop_texts)
