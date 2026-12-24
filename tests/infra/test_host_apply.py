"""src/infra/weights/host_apply.py: the host-side delta apply (sglang-miles /pull_weights semantics in MSL code),
on a tiny synthetic checkpoint and stream (the real 9B stream is checked in infra-work/host_apply_check.py)."""
from __future__ import annotations

import json
import struct
import sys
import zlib
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
zstd = pytest.importorskip("zstandard")

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.infra.weights.host_apply import ChecksumError, HostCheckpoint  # noqa: E402


def _st_write(path: Path, tensors: dict[str, bytes], meta: dict | None = None) -> None:
    header, off = {}, 0
    for name, b in tensors.items():
        header[name] = {"dtype": "U8", "shape": [len(b)], "data_offsets": [off, off + len(b)]}
        off += len(b)
    if meta:
        header["__metadata__"] = meta
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(tensors.values()))


def _adler(b: bytes) -> str:
    return f"{zlib.adler32(b, 1):08x}"


@pytest.fixture
def stream(tmp_path):
    rng = np.random.default_rng(0)
    base = tmp_path / "base"
    base.mkdir()
    w = {"a": rng.integers(0, 255, 64, dtype=np.uint8).tobytes(), "b": rng.integers(0, 255, 32, dtype=np.uint8).tobytes()}
    _st_write(base / "model-00001-of-00001.safetensors", w)
    (base / "config.json").write_text("{}")
    src = tmp_path / "delta"
    states = [dict(w)]
    for v in (1, 2, 3):
        new = {k: (np.frombuffer(x, np.uint8) ^ rng.integers(0, 4, len(x), dtype=np.uint8)).tobytes()
               for k, x in states[-1].items()}
        vd = src / f"weight_v{v:06d}"
        vd.mkdir(parents=True)
        if v == 2:      # overwrite encoding: u32 count, u32 positions, values
            deltas, sums = {}, {}
            for k in new:
                old, nb = np.frombuffer(states[-1][k], np.uint8), np.frombuffer(new[k], np.uint8)
                pos = np.nonzero(old != nb)[0].astype("<u4")
                deltas[k] = zstd.ZstdCompressor().compress(struct.pack("<I", len(pos)) + pos.tobytes() + nb[pos].tobytes())
                sums[k] = _adler(new[k])
            enc = "overwrite"
        else:
            deltas = {k: zstd.ZstdCompressor().compress((np.frombuffer(new[k], np.uint8) ^
                                                          np.frombuffer(states[-1][k], np.uint8)).tobytes())
                      for k in new}
            sums = {k: _adler(new[k]) for k in new}
            enc = "xor"
        _st_write(vd / "model-00000-of-00001.safetensors", deltas, sums)
        (vd / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"version": f"{v:06d}", "delta_encoding": enc, "compression_format": "zstd",
                         "checksum_format": "adler32"},
            "weight_map": {k: "model-00000-of-00001.safetensors" for k in new}}))
        states.append(new)
    return base, src, states


def _tensors(d: Path) -> dict[str, bytes]:
    p = d / "model-00001-of-00001.safetensors"
    n = struct.unpack("<Q", p.read_bytes()[:8])[0]
    header = json.loads(p.read_bytes()[8:8 + n])
    raw = p.read_bytes()[8 + n:]
    return {k: raw[v["data_offsets"][0]:v["data_offsets"][1]] for k, v in header.items() if k != "__metadata__"}


def test_pull_applies_xor_and_overwrite_and_verifies(tmp_path, stream):
    base, src, states = stream
    h = HostCheckpoint(tmp_path / "local", workers=4)
    r = h.pull(base, src, 2, "s1")
    assert r["seeded"] and [a["version"] for a in r["applied"]] == [1, 2] and _tensors(h.dir) == states[2]
    assert (h.dir / "config.json").exists()
    r = h.pull(base, src, 3, "s1")
    assert not r["seeded"] and [a["version"] for a in r["applied"]] == [3] and _tensors(h.dir) == states[3]
    assert h.pull(base, src, 3, "s1")["applied"] == []


def test_new_stream_reseeds_instead_of_noop(tmp_path, stream):
    """F1: a restarted trainer's stream (versions from 1 again) must not be a no-op on a host at a later version."""
    base, src, states = stream
    h = HostCheckpoint(tmp_path / "local")
    h.pull(base, src, 3, "s1")
    r = h.pull(base, src, 1, "s2")
    assert r["seeded"] and _tensors(h.dir) == states[1] and h.state()["stream_id"] == "s2"


def test_checksum_mismatch_marks_dirty_then_reseeds(tmp_path, stream):
    base, src, states = stream
    h = HostCheckpoint(tmp_path / "local")
    h.pull(base, src, 1, "s1")
    idx = src / "weight_v000002" / "model.safetensors.index.json"
    good = idx.read_text()
    shard = src / "weight_v000002" / "model-00000-of-00001.safetensors"
    raw = shard.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    header["__metadata__"]["a"] = "deadbeef"
    h2 = json.dumps(header).encode()
    shard.write_bytes(struct.pack("<Q", len(h2)) + h2 + raw[8 + n:])
    with pytest.raises(ChecksumError):
        h.pull(base, src, 2, "s1")
    assert h.state().get("dirty")
    shard.write_bytes(raw)
    idx.write_text(good)
    r = h.pull(base, src, 2, "s1")
    assert r["seeded"] and _tensors(h.dir) == states[2]
