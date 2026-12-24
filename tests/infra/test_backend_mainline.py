"""BACKEND_MILES=mainline (src/platoon_spool/backend.py): the trainer engine attaches to MSL's sink, never a lent
engine. Its serve_tinker args must be exactly the msl-kl args transformed the way the GPU-validated cases were
(infra-work/make_cases.py; mainline's full argument validation passed on an H200 in miles-dev-202612110843.sif):
the sink as the only engine, no --rollout-external / key file / version offset, no disk-lora (LoRA: no transfer
mode, no adapter dir, no keep; targets as mainline's groups attn,mlp)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.infra.trainer_job import TrainerRun  # noqa: E402
from src.infra.trainer_job.container import container_argv, serve_args  # noqa: E402
from src.platoon_spool import backend  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "trainer_job"
SINK = "10.0.0.9:41234"


def _lend(name: str) -> dict:
    return json.loads((FIX / f"{name}.lend.json").read_text())


def _drop(args, flag, n=1):
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 1 + n
            continue
        out.append(args[i])
        i += 1
    return out


def _render(tmp: Path, lend: dict, monkeypatch, flavour: str) -> list[str]:
    monkeypatch.setenv("BACKEND_MILES", flavour)
    monkeypatch.setenv("MILES_TINKER_COMMIT", "any")      # the pin is checked in test_mainline_pins_miles_commit
    trainer = tmp / flavour
    rc = backend.main(["config", "--rollout-json", str(_write(tmp / f"{flavour}-lend.json", lend)),
                       "--trainer-dir", str(trainer), "--sink-addr", SINK if flavour == "mainline" else ""])
    assert rc == 0
    run = TrainerRun.load(trainer / "backend" / "run.json")
    return [a.replace(str(trainer), "@T@") for a in serve_args(run, port=1)], run


def _write(p: Path, d: dict) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d))
    return p


def _expected_from_mslkl(args: list[str], lora: bool) -> list[str]:
    for f in ("--engine-api-key-file", "--weight-version-offset", "--tinker-kl-coef", "--tinker-kl-type"):
        args = _drop(args, f)
    if lora:
        for f in ("--update-weight-transfer-mode", "--update-weight-disk-dir", "--tinker-sampler-versions-to-keep"):
            args = _drop(args, f)
        i = args.index("--target-modules")
        args = args[:i + 1] + ["attn,mlp"] + args[i + 2:]
    i = args.index("--rollout-external-engine-addrs")
    j = i + 1
    while j < len(args) and not args[j].startswith("--"):
        j += 1
    args = args[:i + 1] + [SINK, "--rollout-num-gpus", "1"] + args[j:]
    args = _drop(args, "--rollout-external", 0)
    if not lora:
        args = _drop(args, "--ref-load")        # mainline loads the HF base (GPU-validated case full9b_no_ref_load)
        i = args.index("--attention-backend") + 2   # ... through megatron-bridge, as mainline's full-FT examples
        args = args[:i] + ["--megatron-to-hf-mode", "bridge"] + args[i:]
        i = args.index("--update-weight-local-checkpoint-dir")
        args[i + 1] = backend.MAINLINE["sink_local_dir"]
    return args


@pytest.mark.parametrize("name,lora", [("full9b", False), ("lora35b", True)])
def test_mainline_args_are_the_validated_transform(tmp_path, monkeypatch, name, lora):
    monkeypatch.setenv("KL_COEF", "0")
    lend = _lend(name)
    old, _ = _render(tmp_path, lend, monkeypatch, "msl-kl")
    new, run = _render(tmp_path, lend, monkeypatch, "mainline")
    assert new == _expected_from_mslkl(old, lora)
    assert run["msl_push"]["sink"] == SINK and run["msl_push"]["label_shift"] == (0 if lora else 1)
    assert run["gateway"]["sif"].endswith("miles-dev-202612110843.sif")
    assert run["model"]["megatron_model_type"] == ("qwen3.6-35B-A3B_lora" if lora else "qwen3.5-9B")
    assert run["export"]["version_offset"] == (2 if lora else 3)
    assert (run["msl_push"]["follow_tinker_root"] or "").endswith("backend/tinker") == lora
    miles_view = json.loads((tmp_path / "mainline" / "backend" / "rollout.json").read_text())
    assert miles_view["engines"] == [SINK]                      # miles never sees a lent engine
    assert "--engine-api-key-file" not in new and "--weight-version-offset" not in new


def test_mainline_kl_flags_and_no_extra_site(tmp_path, monkeypatch):
    monkeypatch.setenv("KL_COEF", "0.01")
    new, run = _render(tmp_path, _lend("full9b"), monkeypatch, "mainline")
    i = new.index("--tinker-kl-coef")
    assert new[i + 1] == "0.01" and new[new.index("--tinker-kl-type") + 1] == "low_var_kl"
    argv = container_argv(run, node_local="/local/J")
    xs = str(Path.home() / "hf-dev/train/extra-site-mainline")       # tinker==0.40.1 (the miles-dev image has none)
    assert "/home/aci18914wh/hf-dev/train/extra-site:" not in " ".join(argv)
    pp = next(a for a in argv if a.startswith("PYTHONPATH="))
    assert pp == f"PYTHONPATH=/root/miles:/root/Megatron-LM:{xs}:{REPO}"


def test_mainline_needs_a_sink(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKEND_MILES", "mainline")
    with pytest.raises(SystemExit, match="sink"):
        backend.mainline_run(_lend("full9b"), tmp_path, "backend", "")
    monkeypatch.setenv("BACKEND_MILES", "other")
    with pytest.raises(SystemExit, match="msl-kl or mainline"):
        backend.miles_flavour()


def test_msl_kl_default_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("BACKEND_MILES", raising=False)
    monkeypatch.setenv("KL_COEF", "0.01")
    old, run = _render(tmp_path, _lend("full9b"), monkeypatch, "msl-kl")
    assert "msl_push" not in run.raw and "--engine-api-key-file" in old and "--rollout-external" in old


def test_mainline_pins_miles_commit(tmp_path, monkeypatch):
    import subprocess
    repo = tmp_path / "mt"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "f").write_text("x")
    subprocess.run(["git", "-C", str(repo), "add", "f"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c"], check=True)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    backend.check_miles_pin(str(repo), head)
    with pytest.raises(SystemExit, match="not the pinned"):
        backend.check_miles_pin(str(repo), "0" * 40)
    (repo / "f").write_text("y")
    with pytest.raises(SystemExit, match="local changes"):
        backend.check_miles_pin(str(repo), head)
    assert backend.MAINLINE["miles_commit"].startswith("bd695fc99")
