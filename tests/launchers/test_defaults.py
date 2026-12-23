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
        assert "batch_experiences 49" in out and "kl_coef 0.01" in out and "max_staleness 6" in out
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


@pytest.mark.parametrize("script", ["scripts/port/run_q36.sh", "scripts/port/run_q36lab3.sh", "scripts/port/run_q36_smoke.sh"])
def test_lora_refused_on_the_default_path(env, script):
    rc, out = run([script, "dry-run"], env)
    assert rc != 0 and "REFUSED" in out and "LoRA" in out and "TRAINER_BACKEND=miles" in out, out
    rc, out = run([script, "dry-run"], env, TRAINER_BACKEND="platoon")   # explicit platoon: refused as well
    assert rc != 0 and "cannot push LoRA adapters" in out
    rc, out = run([script, "dry-run"], env, TRAINER_BACKEND="miles")      # the opt-out runs
    assert rc == 0, out
    assert setting(out, "DISPATCH_AGENT_KIND") == ("installed", "default") and "scripts/trainer.sh" in out


def test_lora_pool_spec_alone_is_refused(env):
    pool = str(REPO / "configs/pool/msl-pool-q36-lora.json")
    rc, out = run(["scripts/port/launch_lab.sh", "dry-run"], env, POOL_SPEC=pool, RUN_CONFIG=str(REPO / "configs/runs/labsel1.yaml"))
    assert rc != 0 and "pool spec msl.lora" in out and "TRAINER_BACKEND=miles" in out
    rc, out = run(["scripts/port/launch_lab.sh", "dry-run"], env, POOL_SPEC=pool, MEGATRON_MODEL_TYPE="qwen3.6-35B-A3B_lora",
                  TRAINER_BACKEND="miles")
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


def test_lora_guard_is_one_removable_check():
    """The LoRA refusal lives in require_full_ft_for_lent_pool only (TODO: LoRA lending), called from check_stack."""
    sh = (REPO / "scripts/port/launch_lab.sh").read_text()
    assert sh.count("REFUSED: this is a LoRA run") == 1 and "TODO(LoRA lending)" in sh
    fn = sh[sh.index("require_full_ft_for_lent_pool() {"):]
    assert "REFUSED: this is a LoRA run" in fn[:fn.index("\n}\n")]
    cs = sh[sh.index("check_stack() {"):]
    assert "require_full_ft_for_lent_pool || return 1" in cs[:cs.index("\n}\n")]


def test_start_checks_before_any_job():
    """`start` runs the same refusals as dry-run before it touches the fleet, the pool or qsub."""
    sh = (REPO / "scripts/port/launch_lab.sh").read_text()
    body = sh[sh.index("\nstart() {"):]
    body = body[:body.index("\n}\n")]
    first = min(body.index(k) for k in ("fleet_ctl", "pool_ctl", "qsub", "start_experience"))
    assert body.index("check_stack || exit 1") < first


def test_old_state_files_read_as_the_old_path():
    """status / stop / restart-trainer read the launch state, not this shell's defaults: a state from before the new
    defaults (no TRAINER_BACKEND / EXPERIENCE line) is a miles run without the experience service."""
    sh = (REPO / "scripts/port/launch_lab.sh").read_text()
    load = sh[sh.index("load_state() {"):]
    load = load[:load.index("\n}\n")]
    assert "TRAINER_BACKEND=miles; EXPERIENCE=0" in load and load.index("EXPERIENCE=0") < load.index('. "$STATE"')
    for k in ("DISPATCH_AGENT_KIND", "CAPTURE", "RUN_CONFIG", "RESOLVED_CONFIG"):
        assert f"\n{k}=${{{k}" in sh   # recorded in the state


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
    """A bare dispatcher (no launcher) keeps installed; the launchers pass the kind explicitly."""
    src = (REPO / "src/rollout/dispatch.py").read_text()
    assert 'os.environ.get("DISPATCH_AGENT_KIND", "installed") == "external"' in src
    assert 'DISPATCH_AGENT_KIND="$DISPATCH_AGENT_KIND" CAPTURE="$CAPTURE"' in (REPO / "scripts/port/launch_lab.sh").read_text()
