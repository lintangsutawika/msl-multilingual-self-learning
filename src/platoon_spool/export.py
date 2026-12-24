"""HF exports of a TRAINER_BACKEND=platoon run in MSL's naming (src.infra.weights.stream.DeltaExporter underneath).

MSL's MILES trainer writes hf/step_<rollout_id>: step_N = the weights after N + 1 optimizer steps (LATEST
{version: N + 1, path: step_N}); MSL's eval scripts read those names. The backend's disk-delta stream has v0 = base,
v1 = platoon's launch push and v(k+1) = the weights after k steps, so step_N = v(N + 2): version_offset 2. Every
changed version from step_0 on is exported (DeltaExporter skips k = 0), plus the last one at the end.

    python3 -m src.platoon_spool.export --run-dir <trainer run>/backend --out <trainer run>/hf [--follow] [--every K]

Runs in the backend's SIF (numpy, zstandard): src/platoon_spool/backend.py exporter-argv.

LoRA backends (run.json gateway.train_mode "lora"; docs/port/lora-lending.md): the backend's disk-lora sync writes
every sampler version as a PEFT dir <adapter_dir>/<name>/ with version.json {"version": v} (same numbering: v1 = the
launch push, v(k+1) = after k steps), and retires (deletes) a version once it unloads it. LoraExporter hard-links
each version's files into hf/step_<v - 2> (same filesystem: no copy; the link survives the retirement) with
HF_EXPORT.json {"adapter": true, ...}: hf/step_N is the adapter (adapter_config.json + adapter_model.safetensors) on
the base model in HF_EXPORT.json "base". Host python, stdlib only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

VERSION_OFFSET = 2


def make_exporter(run_dir: Path, out: Path, every: int):
    from src.infra.trainer_job.run import TrainerRun
    from src.infra.weights.stream import DeltaExporter, versions

    class MslExporter(DeltaExporter):
        def poll(self, *, final: bool = False) -> list[int]:
            self.ensure()
            done = []
            for v in versions(self.deltas):
                if v <= self.version:
                    continue
                if v != self.version + 1:
                    raise RuntimeError(f"missing delta v{self.version + 1} (next is v{v})")
                t0 = time.time()
                info = self.apply(v)
                self.log(f"[export] applied v{v}: {info['tensors']} tensors in {time.time() - t0:.1f}s")
                done.append(v)
                k = self.step_of(v)
                if self.every and k >= 0 and k % self.every == 0 and self.changed(v):
                    self.snapshot(v)
            if final:
                last = self.last_changed(self.version)
                if self.step_of(last) >= 0:
                    self.snapshot(last)
            return done

    run = TrainerRun.load(run_dir / "run.json")
    m = run["model"]
    offset = int((run.get("export") or {}).get("version_offset", VERSION_OFFSET))   # mainline full FT: 3
    return MslExporter(base=m["hf_checkpoint"], deltas=run.paths.delta_dir, work=run.paths.export_work, out=out,
                       every=every, policy_file=out / "latest.json", run_id=run.run_id, base_model=m.get("name"),
                       version_offset=offset, log=lambda s: print(s, flush=True))


class LoraExporter:
    """hf/step_N = adapter version N + VERSION_OFFSET (hard links), latest.json -> the newest exported step."""

    FILES_SKIP = (".tmp",)

    def __init__(self, adapter_dir: Path, out: Path, every: int, run_id: str, base: str, base_model: str | None,
                 log=lambda s: print(s, flush=True)):
        self.adapter_dir, self.out, self.every = Path(adapter_dir), Path(out), max(1, int(every or 1))
        self.run_id, self.base, self.base_model, self.log = run_id, base, base_model, log
        self.last_seen: int | None = None
        self.last_digest: str | None = None
        self.last_changed: int | None = None    # newest version whose adapter differs from the one before it

    @staticmethod
    def digest(src: Path) -> str | None:
        """sha1 of the version's adapter tensors (platoon's final save re-publishes the last step's weights)."""
        import hashlib
        h = hashlib.sha1()
        try:
            for f in sorted(src.glob("adapter_model*.safetensors")):
                with open(f, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 24), b""):
                        h.update(chunk)
        except FileNotFoundError:
            return None
        return h.hexdigest()

    def versions(self) -> dict[int, Path]:
        out = {}
        for vf in self.adapter_dir.glob("*/version.json"):
            if vf.parent.name.startswith("."):
                continue
            try:
                out[int(json.loads(vf.read_text())["version"])] = vf.parent
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return out

    def step_of(self, v: int) -> int:
        return v - VERSION_OFFSET

    def export(self, v: int, src: Path) -> Path | None:
        k = self.step_of(v)
        dest = self.out / f"step_{k}"
        if dest.exists():
            return dest
        import os
        import shutil
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.out / f".step_{k}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        try:
            for f in sorted(src.iterdir()):
                if f.is_file() and not f.name.endswith(self.FILES_SKIP):
                    try:
                        os.link(f, tmp / f.name)
                    except OSError:
                        shutil.copy2(f, tmp / f.name)
        except FileNotFoundError:   # retired while we linked: lost unless it was linked before
            shutil.rmtree(tmp, ignore_errors=True)
            self.log(f"[export] v{v} was retired before it could be exported")
            return None
        meta = json.loads((tmp / "version.json").read_text())
        _write_json(tmp / "HF_EXPORT.json", {"version": v, "step": k, "run_id": self.run_id, "adapter": True,
                                             "lora_name": meta.get("name"), "base": self.base,
                                             "exported_at": time.time()})
        os.replace(tmp, dest)
        _write_json(self.out / "latest.json", {"id": f"{self.run_id}-step{k}", "path": str(dest), "adapter": True,
                                               "base": self.base, "base_model": self.base_model, "version": v,
                                               "step": k})
        self.log(f"[export] adapter v{v} = step {k} -> {dest}")
        return dest

    def poll(self, *, final: bool = False) -> list[int]:
        vs = self.versions()
        done = []
        for v in sorted(vs):
            if self.last_seen is not None and v <= self.last_seen:
                continue
            if self.last_seen is not None and v != self.last_seen + 1:
                self.log(f"[export] versions v{self.last_seen + 1}..v{v - 1} were never seen (exporter too slow?)")
            d = self.digest(vs[v])
            changed = d is None or d != self.last_digest
            self.last_digest = d
            k = self.step_of(v)
            if not changed:
                self.log(f"[export] v{v} = v{v - 1} (same adapter): not exported")
            else:
                self.last_changed = v
                if k >= 0 and k % self.every == 0:
                    self.export(v, vs[v])
            self.last_seen = v
            done.append(v)
        if final and self.last_changed is not None and self.step_of(self.last_changed) >= 0 \
                and self.last_changed in vs:
            self.export(self.last_changed, vs[self.last_changed])
        return done

    def run(self, stop, interval: float = 10.0) -> None:
        while not stop():
            self.poll()
            time.sleep(interval)
        self.poll(final=True)


def _write_json(path: Path, data: dict) -> None:
    import os
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def make_lora_exporter(run_dir: Path, out: Path, every: int) -> LoraExporter:
    run = json.loads((run_dir / "run.json").read_text())
    adapters = json.loads((run_dir / "rollout.json").read_text()).get("adapter_dir")
    if not adapters:
        raise SystemExit(f"{run_dir}/rollout.json lacks adapter_dir (a LoRA backend config writes it)")
    return LoraExporter(Path(adapters), out, every, run_id=run.get("run_id", "backend"),
                        base=run["model"]["hf_checkpoint"], base_model=run["model"].get("name"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=None)
    ap.add_argument("--follow", action="store_true")
    ap.add_argument("--interval", type=float, default=30.0)
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    every = a.every if a.every is not None else int(json.loads((run_dir / "run.json").read_text())
                                                    .get("export", {}).get("every", 1))
    lora = (json.loads((run_dir / "run.json").read_text()).get("gateway") or {}).get("train_mode") == "lora"
    ex = make_lora_exporter(run_dir, Path(a.out), every) if lora else make_exporter(run_dir, Path(a.out), every)
    if a.follow:
        final = run_dir / "export" / "FINAL"
        ex.run(stop=lambda: final.exists() or (run_dir / "STOP").exists(),
               interval=min(a.interval, 10.0) if lora else a.interval)
    else:
        ex.poll(final=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
