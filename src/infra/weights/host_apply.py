"""Host-side apply of the disk-delta stream (docs/port/infra-ownership.md S7): what sglang-miles' /pull_weights does
(srt/weight_sync/local_checkpoint.py), in MSL code, so lent engines need only stock SGLang (update_weights_from_disk).

    HostCheckpoint(local_dir).pull(base_dir, source_dir, target_version, stream_id)

* local_dir holds one host-local HF checkpoint (all engines of the host reload from it) plus .msl_sync/state.json
  {stream_id, version}; a per-host flock serializes pulls (several callers on one host: one does the work);
* a different stream_id (the trainer restarted: a new stream from v1) re-seeds from the base, never applies a new
  stream's deltas onto another stream's bytes (sglang-miles keys only by the version number: F1);
* each delta version is applied in place, tensors in parallel (mmap; numpy XOR / overwrite + zstd release the GIL),
  every tensor verified against the publisher's checksum (adler32 stdlib; xxh3-128 / blake3 when installed); a
  mismatch raises and leaves the state at the last good version... after marking the dir dirty (re-seed next time:
  XOR deltas are not idempotent).

Needs numpy and zstandard (the SGLang images have both); runs inside the image (the pool's node agent).
"""
from __future__ import annotations

import fcntl
import json
import mmap
import os
import shutil
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SYNC_DIR = ".msl_sync"
NUM_WORKERS = min(32, os.cpu_count() or 8)


def _header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return n, json.loads(f.read(n))


def tensor_locations(ckpt: Path) -> dict[str, tuple[Path, int, int]]:
    out = {}
    for path in sorted(Path(ckpt).glob("*.safetensors")):
        n, header = _header(path)
        for name, info in header.items():
            if name != "__metadata__":
                b, e = info["data_offsets"]
                out[name] = (path, 8 + n + b, e - b)
    return out


def _hash(algorithm: str, buf) -> str | None:
    if algorithm == "adler32":
        return f"{zlib.adler32(buf, 1):08x}"
    try:
        if algorithm == "xxh3-128":
            import xxhash
            return xxhash.xxh3_128(buf).hexdigest()
        if algorithm == "blake3":
            import blake3
            return blake3.blake3(buf).hexdigest()
    except ImportError:
        return None
    return None


def version_dir(source_dir: str | Path, v: int) -> Path:
    return Path(source_dir) / f"weight_v{int(v):06d}"


class ChecksumError(RuntimeError):
    pass


class HostCheckpoint:
    def __init__(self, local_dir: str | Path, workers: int = NUM_WORKERS):
        self.dir = Path(local_dir)
        self.sync = self.dir / SYNC_DIR
        self.workers = workers

    # ------------------------------------------------------------------ state
    def state(self) -> dict[str, Any]:
        try:
            return json.loads((self.sync / "state.json").read_text())
        except (OSError, ValueError):
            return {}

    def _set_state(self, **st: Any) -> None:
        self.sync.mkdir(parents=True, exist_ok=True)
        tmp = self.sync / f".state.{os.getpid()}.tmp"
        tmp.write_text(json.dumps({**st, "t": time.time()}))
        os.replace(tmp, self.sync / "state.json")

    @contextmanager
    def _lock(self):
        self.sync.mkdir(parents=True, exist_ok=True)
        with open(self.sync / "lock", "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    # ------------------------------------------------------------------ pull
    def pull(self, base_dir: str | Path, source_dir: str | Path, target_version: int, stream_id: str) -> dict:
        """Bring the host copy to `target_version` of stream `stream_id`. Returns {seeded, applied: [...], s}."""
        t0 = time.time()
        with self._lock():
            st = self.state()
            seeded = False
            if st.get("stream_id") != stream_id or st.get("dirty") or st.get("version") is None \
                    or int(st["version"]) > int(target_version):
                self._seed(Path(base_dir))
                self._set_state(stream_id=stream_id, version=0)
                st, seeded = self.state(), True
            applied = []
            for v in range(int(st["version"]) + 1, int(target_version) + 1):
                self._set_state(stream_id=stream_id, version=v - 1, dirty=True)
                info = self.apply(version_dir(source_dir, v))
                self._set_state(stream_id=stream_id, version=v)
                applied.append({"version": v, **info})
        return {"seeded": seeded, "applied": applied, "s": round(time.time() - t0, 3)}

    def _seed(self, base: Path) -> None:
        """local_dir := an exact copy of the base checkpoint's files (state dir kept)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        names = set()
        for e in os.scandir(base):
            if e.is_file():
                names.add(e.name)
                shutil.copyfile(e.path, self.dir / e.name)
                if os.path.getsize(self.dir / e.name) != e.stat().st_size:
                    raise RuntimeError(f"short copy of {e.name}")
        for e in os.scandir(self.dir):
            if e.is_file() and e.name not in names:
                os.remove(e.path)

    def apply(self, vdir: Path) -> dict:
        index = json.loads((vdir / "model.safetensors.index.json").read_text())
        meta = index.get("metadata", {})
        encoding = meta.get("delta_encoding")
        if encoding is None:
            raise ValueError(f"{vdir} is a full checkpoint, not a delta (seed from it instead)")
        algorithm = meta.get("checksum_format", "xxh3-128")
        locs = tensor_locations(self.dir)
        import numpy as np
        import zstandard

        jobs = []          # (dest path, offset, nbytes, delta file, delta offset, delta nbytes, checksum)
        for fname in sorted(set(index.get("weight_map", {}).values())):
            n, header = _header(vdir / fname)
            sums = header.pop("__metadata__", {}) or {}
            for name, info in header.items():
                if name not in locs:
                    raise KeyError(f"{vdir.name} names {name!r}, not in the host checkpoint")
                b, e = info["data_offsets"]
                path, off, nbytes = locs[name]
                jobs.append((name, path, off, nbytes, vdir / fname, 8 + n + b, e - b, sums.get(name)))
        maps: dict[Path, mmap.mmap] = {}
        files = []
        try:
            for path in {j[1] for j in jobs}:
                f = open(path, "r+b")
                files.append(f)
                maps[path] = mmap.mmap(f.fileno(), 0)

            def one(job):
                name, path, off, nbytes, dfile, doff, dlen, want = job
                with open(dfile, "rb") as df:
                    df.seek(doff)
                    blob = df.read(dlen)
                delta = zstandard.ZstdDecompressor().decompress(blob, max_output_size=5 * nbytes + 8)
                # the view must be gone before anything raises: a live view keeps the mmap from closing
                problem, unchecked = None, 0
                view = np.frombuffer(maps[path], dtype=np.uint8, count=nbytes, offset=off)
                try:
                    if encoding == "xor":
                        d = np.frombuffer(delta, dtype=np.uint8)
                        if d.size != nbytes:
                            problem = ValueError(f"{name}: xor delta of {d.size} bytes for {nbytes}")
                        else:
                            np.bitwise_xor(view, d, out=view)
                    elif encoding == "overwrite":
                        (count,) = struct.unpack("<I", delta[:4])
                        pos = np.frombuffer(delta, dtype="<u4", count=count, offset=4)
                        view[pos] = np.frombuffer(delta, dtype=np.uint8, offset=4 + 4 * count)
                    else:
                        problem = ValueError(f"unknown delta encoding {encoding!r}")
                    if problem is None and want:
                        got = _hash(algorithm, view)
                        if got is None:
                            unchecked = 1
                        elif got != want:
                            problem = ChecksumError(f"checksum mismatch for {name} in {vdir.name}")
                finally:
                    del view
                if problem is not None:
                    raise problem
                return unchecked

            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                unchecked = sum(ex.map(one, jobs))
            for m in maps.values():
                m.flush()
        finally:
            for m in maps.values():
                m.close()
            for f in files:
                f.close()
        return {"tensors": len(jobs), "unchecked": unchecked}
