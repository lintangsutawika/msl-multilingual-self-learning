"""Token payloads of the experience service: append-only per-experience files of compressed frames, one frame per
model call, with each call's prompt stored as a delta (docs/agents/EXPERIENCE_AND_CREDIT.md §3.7).

Frame = 1 codec byte (b"z" zstd, b"d" zlib) + the compressed JSON of the step, in which `prompt_token_ids` is replaced
by `p_base` (how many leading tokens it shares with the previous call's prompt + completion) and `p_suffix` (the rest).
Every KEYFRAME-th call stores its whole prompt (p_base 0), so a reader seeks to the last keyframe at or before a step.
Reconstruction is exact: prompt = (prev prompt + prev completion)[:p_base] + p_suffix.

zstd needs the `zstandard` module (not in the venvs: PYTHONPATH=~/msl-experience-deps/py3.X); without it frames are
written with zlib and either codec is read back by its byte.
"""
from __future__ import annotations

import json
import zlib

KEYFRAME = 32

import threading

try:  # pragma: no cover - depends on the environment
    import zstandard as _zstd
except Exception:  # noqa: BLE001
    _zstd = None

# zstandard's ZstdCompressor / ZstdDecompressor are NOT thread-safe: the frontend decodes several claims at once (one
# asyncio.to_thread per group), and one shared decompressor raised "Data corruption detected" in E2 run 4. One per thread.
_tls = threading.local()


def _zc():
    if getattr(_tls, "zc", None) is None:
        _tls.zc = _zstd.ZstdCompressor(level=3)
    return _tls.zc


def _zd():
    if getattr(_tls, "zd", None) is None:
        _tls.zd = _zstd.ZstdDecompressor()
    return _tls.zd


def default_codec() -> str:
    return "zstd" if _zstd is not None else "zlib"


def _compress(b: bytes, codec: str) -> bytes:
    if codec == "zstd":
        if _zstd is None:
            raise RuntimeError("codec zstd needs the zstandard module")
        return b"z" + _zc().compress(b)
    return b"d" + zlib.compress(b, 6)


def _decompress(frame: bytes) -> bytes:
    tag, body = frame[:1], frame[1:]
    if tag == b"z":
        if _zstd is None:
            raise RuntimeError("a zstd frame needs the zstandard module (PYTHONPATH=~/msl-experience-deps/py3.X)")
        return _zd().decompress(body)
    if tag == b"d":
        return zlib.decompress(body)
    raise ValueError(f"unknown frame codec {tag!r}")


def common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    # fast path: the usual case is that b extends a completely
    if n and a[:n] == b[:n]:
        return n
    while i < n and a[i] == b[i]:
        i += 1
    return i


def encode(step: dict, prev_full: list[int] | None, keyframe: bool, codec: str) -> tuple[bytes, list[int]]:
    """(frame, this call's full sequence = prompt + completion) for one step."""
    prompt = list(step.get("prompt_token_ids") or [])
    base = 0 if (keyframe or prev_full is None) else common_prefix(prev_full, prompt)
    body = {k: v for k, v in step.items() if k != "prompt_token_ids"}
    body["p_none"] = step.get("prompt_token_ids") is None
    body["p_base"], body["p_suffix"] = base, prompt[base:]
    frame = _compress(json.dumps(body, separators=(",", ":")).encode(), codec)
    return frame, prompt + list(step.get("completion_token_ids") or [])


def decode(frame: bytes, prev_full: list[int] | None) -> tuple[dict, list[int]]:
    body = json.loads(_decompress(frame))
    base, suffix = body.pop("p_base"), body.pop("p_suffix")
    p_none = body.pop("p_none", False)
    if base and prev_full is None:
        raise ValueError("a delta frame without its previous call")
    prompt = (prev_full[:base] if base else []) + suffix
    if base and len(prev_full) < base:
        raise ValueError("a delta frame longer than its previous call")
    body["prompt_token_ids"] = None if p_none else prompt
    return body, prompt + list(body.get("completion_token_ids") or [])


def read_frames(path: str, frames: list) -> list[dict]:
    """The steps of a claim's manifest, read straight from its payload file (shared filesystem): frames are
    [seq, offset, length] in seq order, from seq 0 (deltas chain from the first call)."""
    out, prev = [], None
    with open(path, "rb") as fh:
        for i, (seq, off, ln) in enumerate(frames):
            if seq != i:
                raise ValueError(f"{path}: frame {i} has seq {seq}")
            fh.seek(off)
            b = fh.read(ln)
            if len(b) != ln:
                raise ValueError(f"{path}: frame {seq} is short ({len(b)} of {ln} bytes)")
            step, prev = decode(b, prev)
            out.append(step)
    return out
