"""src/infra/trainer_job against harnessforge's gateway (S3 gate): the same serve_tinker arguments and the same
container for the run.json of two real backend runs (fixtures/trainer_job: trainer-defaults-smoke1 = 9B full FT,
trainer-lora35-smoke2 = 35B LoRA; golden output frozen from harnessforge-main by infra-work/gen_golden.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.infra.trainer_job import TrainerRun  # noqa: E402
from src.infra.trainer_job.__main__ import exporter_argv  # noqa: E402
from src.infra.trainer_job.container import container_argv, serve_args  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "trainer_job"


def _run(tmp_path: Path, name: str) -> TrainerRun:
    raw = json.loads((FIX / f"{name}.run.json").read_text())
    d = tmp_path / raw["run_id"]
    d.mkdir()
    (d / "run.json").write_text(json.dumps({**raw, "runs_root": str(tmp_path)}))
    (d / "rollout.json").write_text((FIX / f"{name}.rollout.json").read_text())
    return TrainerRun.load(d / "run.json")


@pytest.mark.parametrize("name", ["full9b", "lora35b"])
def test_serve_args_match_harnessforge(tmp_path, name):
    run = _run(tmp_path, name)
    gold = json.loads((FIX / f"{name}.golden.json").read_text())
    got = [a.replace(str(tmp_path), "@ROOT@") for a in serve_args(run, port=12345)]
    assert got == gold["serve_args"]


@pytest.mark.parametrize("name", ["full9b", "lora35b"])
def test_container_matches_harnessforge_but_repo_instead_of_hf_src(tmp_path, name):
    run = _run(tmp_path, name)
    gold = json.loads((FIX / f"{name}.golden.json").read_text())["container"]
    got = [a.replace(str(tmp_path), "@ROOT@") for a in
           container_argv(run, node_local="/local/JOB", ifname="ib0", master="10.0.0.1")]

    def split(argv):
        binds = [argv[i + 1] for i, a in enumerate(argv) if a == "--bind"]
        env = dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv) if a == "--env")
        return binds, env, argv[-1]
    gb, ge, gsif = split(gold)
    b, e, sif = split(got)
    assert sif == gsif
    # harnessforge bound its own checkout and put it on PYTHONPATH; MSL binds (and imports from) the repo instead
    assert [str(REPO) if x == "@HFSRC@" else x for x in gb] == b
    assert ge.pop("PYTHONPATH").replace("@HFSRC@", str(REPO)) == e.pop("PYTHONPATH")
    assert ge == e


def test_exporter_argv(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    full = exporter_argv(str(_run(tmp_path / "a", "full9b").dir), "/o")
    assert full[:3] == ["singularity", "exec", "--nv"] and "src.platoon_spool.export" in full and "--follow" in full
    assert f"PYTHONPATH={REPO}:/root/miles:" in " ".join(full)
    lora = exporter_argv(str(_run(tmp_path / "b", "lora35b").dir), "/o")
    assert lora[:2] == ["env", f"PYTHONPATH={REPO}"] and "src.platoon_spool.export" in lora
