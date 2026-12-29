"""The default stack (docs/port/README.md "Defaults and opt-outs"): the launchers pick the platoon frontend + miles-tinker
Trainer, the external LabAgent, the experience service and the run config by default, honour the opt-outs, and refuse
LoRA on the default path. Everything through the launchers' dry-run modes: no qsub, no pool / fleet / service calls."""
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# switches a test must not inherit from the shell that runs pytest
SCRUB = ("TRAINER_KIND", "TRAINER_BACKEND", "DISPATCH_AGENT_KIND", "EXPERIENCE", "CAPTURE", "RUN_CONFIG", "POOL_SPEC", "LORA_RANK",
         "MEGATRON_MODEL_TYPE", "HPCSB_FLEET_SPEC", "HPCSB_FLEET_SPEC_GPU", "NAME", "DISPATCH_EXT_TOKENS", "DRY_RUN",
         "LAB_MIXED", "LAB_PRESET", "MSL_EXT_VENV", "EXPERIENCE_STORE", "BACKEND_SCRIPT", "LEND_NODES", "MSL_STORE")


@pytest.fixture
def env(tmp_path):
    e = {k: v for k, v in os.environ.items() if k not in SCRUB and not k.startswith(("SPOOL_", "LAB_"))}
    ext = tmp_path / "ext-venv" / "bin"
    ext.mkdir(parents=True)
    (ext / "harbor").write_text("#!/bin/sh\nexit 0\n")
    (ext / "harbor").chmod(0o755)
    store = tmp_path / "runs"
    store.mkdir()
    e.update(MSL_EXT_VENV=str(tmp_path / "ext-venv"), MSL_STORE=str(store),
             EXPERIENCE_STORE=str(tmp_path / "exp"), NAME=f"pytest-defaults-{os.getpid()}")
    return e


def run(cmd, env, **extra):
    p = subprocess.run(["bash", *cmd], cwd=REPO, env={**env, **extra}, capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout + p.stderr


def setting(out, key):
    m = re.search(rf"^\s*{key}=(\S*)(?: \((\w+)[;)])?", out, re.M)
    assert m, f"{key} not in:\n{out}"
    return m.group(1), m.group(2)


# --- training launchers -----------------------------------------------------------------------------------------------
def test_labsel_defaults_to_the_new_stack(env):
    rc, out = run(["scripts/port/run_labsel.sh", "dry-run"], env)
    assert rc == 0, out
    assert setting(out, "TRAINER_KIND") == ("platoon", "default")
    assert setting(out, "DISPATCH_AGENT_KIND") == ("external", "default")
    assert setting(out, "EXPERIENCE") == ("1", "default")
    assert setting(out, "CAPTURE") == ("0", "default")
    assert setting(out, "POOL_SPEC")[0].endswith("configs/pool/msl-pool-labsel1-plat.json")
    assert setting(out, "RUN_CONFIG")[0].endswith("configs/runs/labsel1.yaml")
    assert "miles-tinker engine + platoon algorithm" in out and "src.experience.frontend" in out
    if "credit: lab" in out:  # the run config parsed (EXPERIENCE_PY present)
        assert "LabCreditEstimator" in out and "loss_norm experiment" in out and "version_shift -1" in out
        assert "batch_groups 32" in out and "group_size 4 (2 visits x 2)" in out and "lab: preset deep, experiments 9000s / 500 steps, 2 threads" in out and "kl_coef 0.01" in out and "max_staleness 6" in out
    assert out.rstrip().endswith("dry-run: OK")


def test_labsel_opt_out_is_the_old_path(env):
    rc, out = run(["scripts/port/run_labsel.sh", "dry-run"], env, TRAINER_BACKEND="miles")
    assert rc == 0, out
    assert setting(out, "TRAINER_KIND") == ("miles", "set")
    assert setting(out, "DISPATCH_AGENT_KIND") == ("installed", "default")
    assert setting(out, "EXPERIENCE") == ("0", "default")
    assert setting(out, "CAPTURE") == ("1", "default")
    assert setting(out, "POOL_SPEC")[0].endswith("configs/pool/msl-pool-labsel1.json")
    assert "scripts/trainer.sh (MILES)" in out and "src.experience.frontend" not in out


def test_trainer_kind_and_its_alias(env):
    """TRAINER_KIND is the switch; TRAINER_BACKEND stays accepted; disagreeing values are refused."""
    rc, out = run(["scripts/port/run_labsel.sh", "dry-run"], env, TRAINER_KIND="miles")
    assert rc == 0 and setting(out, "TRAINER_KIND") == ("miles", "set"), out
    assert setting(out, "POOL_SPEC")[0].endswith("configs/pool/msl-pool-labsel1.json")
    rc, out = run(["scripts/port/run_labsel.sh", "dry-run"], env, TRAINER_BACKEND="miles")
    assert rc == 0 and setting(out, "TRAINER_KIND") == ("miles", "set")
    rc, out = run(["scripts/port/run_labsel.sh", "dry-run"], env, TRAINER_KIND="platoon", TRAINER_BACKEND="miles")
    assert rc == 2 and "disagree" in out


def test_smoke_defaults_fit_two_gpu_nodes(env):
    rc, out = run(["scripts/port/run_labsel_smoke.sh", "dry-run"], env)
    assert rc == 0, out
    assert setting(out, "POOL_SPEC")[0].endswith("msl-pool-labsel-smoke-plat.json")
    assert setting(out, "RUN_CONFIG")[0].endswith("configs/runs/labsel-smoke.yaml")
    assert "HPCSB_FLEET_SPEC_GPU" not in out          # LAB_MIXED=0: no GPU sandbox hosts
    import json
    assert json.load(open(REPO / "configs/pool/msl-pool-labsel-smoke-plat.json"))["spec"]["nodes"] == 1  # + 1 Trainer


def test_explicit_switches_are_honoured(env):
    # the C4 arm A mix: platoon Trainer on the spool path with the installed agent
    rc, out = run(["scripts/port/run_labsel.sh", "dry-run"], env, TRAINER_BACKEND="platoon",
                  DISPATCH_AGENT_KIND="installed", EXPERIENCE="0")
    assert rc == 0, out
    assert setting(out, "DISPATCH_AGENT_KIND") == ("installed", "set") and setting(out, "EXPERIENCE") == ("0", "set")
    assert setting(out, "CAPTURE") == ("1", "default") and "SpoolWorkflow" in out
    # the shadow spool on the default path, when asked for
    rc, out = run(["scripts/port/run_labsel.sh", "dry-run"], env, CAPTURE="1")
    assert rc == 0 and setting(out, "CAPTURE") == ("1", "set")
    # c4_arm.sh B still is the validated arm B (shadow spool on)
    rc, out = run(["scripts/experience/c4_arm.sh", "B", "dry-run"], env)
    assert rc == 0, out
    assert setting(out, "RUN_CONFIG")[0].endswith("configs/runs/c4-B.yaml") and setting(out, "CAPTURE")[0] == "1"


def test_lora_takes_the_default_path_on_a_lora_lend_pool(env):
    """LoRA lending (docs/port/lora-lending.md): the 35B on the default path with the LoRA lend pool."""
    rc, out = run(["scripts/port/run_labsel35_smoke.sh", "dry-run"], env)
    assert rc == 0, out
    assert setting(out, "TRAINER_KIND") == ("platoon", "default") and setting(out, "EXPERIENCE") == ("1", "default")
    assert setting(out, "POOL_SPEC")[0].endswith("configs/pool/msl-pool-q36-lend.json")
    assert setting(out, "RUN_CONFIG")[0].endswith("configs/runs/labsel-35b-smoke.yaml")
    assert "LORA=pool spec" in out and "adapter v1" in out
    if "credit: lab" in out:
        assert "lr 1e-05" in out and "kl_coef 0.0" in out


@pytest.mark.parametrize("script", ["scripts/port/run_q36.sh", "scripts/port/run_q36lab3.sh", "scripts/port/run_q36_smoke.sh"])
def test_lora_refused_only_without_lora_engines(env, script):
    """The old 35B launchers' pools have no --enable-lora engines (merged-weight sync): refused on the default path,
    with the two ways out; TRAINER_KIND=miles (alias TRAINER_BACKEND) keeps the old MILES LoRA path."""
    rc, out = run([script, "dry-run"], env)
    assert rc != 0 and "no LoRA engines" in out and "msl-pool-q36-lend.json" in out and "TRAINER_BACKEND=miles" in out, out
    rc, out = run([script, "dry-run"], env, TRAINER_KIND="miles")
    assert rc == 0, out
    assert setting(out, "DISPATCH_AGENT_KIND") == ("installed", "default") and "scripts/trainer.sh" in out
    rc, out = run([script, "dry-run"], env, TRAINER_BACKEND="miles")      # the alias
    assert rc == 0, out


def test_shared_outer_lora_pool_is_refused(env):
    pool = str(REPO / "configs/pool/msl-pool-q36-lora.json")     # the old watcher path's pool: shared-outer experts
    rc, out = run(["scripts/port/launch_lab.sh", "dry-run"], env, POOL_SPEC=pool,
                  RUN_CONFIG=str(REPO / "configs/runs/labsel-35b-smoke.yaml"))
    assert rc != 0 and "shared-outer" in out and "msl-pool-q36-lend.json" in out
    rc, out = run(["scripts/port/launch_lab.sh", "dry-run"], env, POOL_SPEC=pool, MEGATRON_MODEL_TYPE="qwen3.6-35B-A3B_lora",
                  TRAINER_KIND="miles")
    assert rc == 0, out


def test_default_path_refusals(env):
    smoke = str(REPO / "configs/pool/msl-pool-labsel-smoke-plat.json")
    rc, out = run(["scripts/port/launch_lab.sh", "dry-run"], env, POOL_SPEC=smoke)          # no run config
    assert rc != 0 and "RUN_CONFIG=configs/runs/<name>.yaml" in out and "TRAINER_KIND=miles" in out
    rc, out = run(["scripts/port/launch_lab.sh", "dry-run"], env, POOL_SPEC=str(REPO / "configs/pool/msl-pool-labsel-smoke.json"),
                  RUN_CONFIG=str(REPO / "configs/runs/labsel-smoke.yaml"))                 # no single key
    assert rc != 0 and "single_key" in out
    rc, out = run(["scripts/port/launch_lab.sh", "dry-run"], env, POOL_SPEC=smoke, TRAINER_BACKEND="miles", EXPERIENCE="1",
                  RUN_CONFIG=str(REPO / "configs/runs/labsel-smoke.yaml"))
    assert rc != 0 and "EXPERIENCE=1 needs TRAINER_KIND=platoon" in out
    rc, out = run(["scripts/port/launch_lab.sh", "dry-run"], env, POOL_SPEC=smoke, MSL_EXT_VENV="/nonexistent",
                  RUN_CONFIG=str(REPO / "configs/runs/labsel-smoke.yaml"))
    assert rc != 0 and "external agent's venv" in out
    rc, out = run(["scripts/port/launch_lab.sh", "dry-run"], env, POOL_SPEC=smoke, TRAINER_BACKEND="tinker")
    assert rc == 2


def test_lora_guard_removed():
    """LoRA lending landed: no blanket LoRA refusal; check_lora_lend refuses only pools whose engines cannot take the
    trainer engine's adapters."""
    src = (REPO / "src/serve/config.py").read_text()
    assert "require_full_ft_for_lent_pool" not in src and "TODO(LoRA lending)" not in src
    chk = src[src.index("def check("):]
    assert "check_lora_lend(L)" in chk[:chk.index("\ndef ")]


def test_launch_lab_delegates_to_the_serve_cli():
    sh = (REPO / "scripts/port/launch_lab.sh").read_text()
    for frag in ('exec "$SERVE" up all', 'exec "$SERVE" up all --dry-run', 'exec "$SERVE" down all "$@"',
                 'exec "$SERVE" status', 'exec "$SERVE" up trainer --restart'):
        assert frag in sh
    assert "qsub" not in sh.split("set -euo pipefail", 1)[1]    # no job logic left in the wrapper


# --- lab evals --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("script", ["scripts/port/eval_lite_lab.sh", "scripts/port/eval_full.sh"])
def test_lab_evals_default_to_external_without_capture(env, script):
    name = f"pytest-dryrun-{os.getpid()}"
    rc, out = run([script, name, "base", "0"], env, DRY_RUN="1")
    assert rc == 0, out
    assert setting(out, "DISPATCH_AGENT_KIND") == ("external", "default")
    assert setting(out, "DISPATCH_EXT_TOKENS")[0] == "off" and setting(out, "CAPTURE")[0] == "0"
    rc, out = run([script, name, "base", "0"], env, DRY_RUN="1", DISPATCH_EXT_TOKENS="on", CAPTURE="1")
    assert rc == 0 and setting(out, "DISPATCH_EXT_TOKENS")[0] == "on" and setting(out, "CAPTURE")[0] == "1"
    rc, out = run([script, name, "base", "0"], env, DRY_RUN="1", DISPATCH_AGENT_KIND="installed")
    assert rc == 0 and setting(out, "DISPATCH_AGENT_KIND") == ("installed", "set") and setting(out, "CAPTURE")[0] == "1"
    rc, out = run([script, name, "base", "0"], env, DRY_RUN="1", MSL_EXT_VENV="/nonexistent")
    assert rc == 2 and "external agent's venv" in out
    assert not Path(f"/groups/gai51740/aci18914wh/msl/runs/{name}").exists()   # dry-run writes nothing


@pytest.mark.parametrize("script", ["scripts/port/eval_lite_lab.sh", "scripts/port/eval_full.sh"])
def test_lab_eval_passes_the_agent_to_the_job(script):
    sh = (REPO / script).read_text()
    assert ". scripts/port/lab_eval_agent.sh" in sh
    assert 'DISPATCH_AGENT_KIND="$AGENT_KIND" DISPATCH_EXT_TOKENS="$EXT_TOKENS" CAPTURE="$CAPTURE"' in sh


@pytest.mark.parametrize("script", ["scripts/port/eval_lite.sh", "scripts/port/eval_lite_cc.sh"])
def test_single_agent_and_cc_evals_unchanged(script):
    sh = (REPO / script).read_text()
    assert "DISPATCH_AGENT_KIND" not in sh and "lab_eval_agent.sh" not in sh


def test_dispatcher_fallback_unchanged(monkeypatch):
    """A bare dispatcher (no launcher) keeps installed; the launch CLI passes the kind explicitly."""
    src = (REPO / "src/rollout/dispatch.py").read_text()
    assert 'os.environ.get("DISPATCH_AGENT_KIND", "installed") == "external"' in src
    assert '"DISPATCH_AGENT_KIND": L.agent_kind, "CAPTURE": str(L.capture)' in (REPO / "src/serve/stages.py").read_text()
