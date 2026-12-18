"""HF exports of a TRAINER_BACKEND=platoon run in MSL's naming (harnessforge's DeltaExporter underneath).

MSL's MILES trainer writes hf/step_<rollout_id>: step_N = the weights after N + 1 optimizer steps (LATEST
{version: N + 1, path: step_N}); MSL's eval scripts read those names. The backend's disk-delta stream has v0 = base,
v1 = platoon's launch push and v(k+1) = the weights after k steps, so step_N = v(N + 2): version_offset 2. Every
changed version from step_0 on is exported (harnessforge skips k = 0), plus the last one at the end.

    python3 -m src.platoon_spool.export --run-dir <trainer run>/backend --out <trainer run>/hf [--follow] [--every K]

Runs in the backend's SIF (numpy, zstandard): src/platoon_spool/backend.py exporter-argv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

VERSION_OFFSET = 2


def make_exporter(run_dir: Path, out: Path, every: int):
    from harnessforge.train.config import TrainRun
    from harnessforge.train.export import DeltaExporter, versions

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

    run = TrainRun.load(run_dir / "run.json")
    m = run["model"]
    return MslExporter(base=m["hf_checkpoint"], deltas=run.paths.delta_dir, work=run.paths.export_work, out=out,
                       every=every, policy_file=out / "latest.json", run_id=run.run_id, base_model=m.get("name"),
                       version_offset=VERSION_OFFSET, log=lambda s: print(s, flush=True))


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
    ex = make_exporter(run_dir, Path(a.out), every)
    if a.follow:
        final = run_dir / "export" / "FINAL"
        ex.run(stop=lambda: final.exists() or (run_dir / "STOP").exists(), interval=a.interval)
    else:
        ex.poll(final=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
