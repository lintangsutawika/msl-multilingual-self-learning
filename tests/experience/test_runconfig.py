"""Stage 1 of settings in a run config (docs/agents/EXPERIENCE_AND_CREDIT.md §3.10): round trip, equivalence with
today's environment, the conflict refusal, and the frontend reading only the config."""
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.experience import runconfig as RC  # noqa: E402

LABSEL_ENV = {"SPOOL_MAX_STALENESS": "6", "SPOOL_LAB_WINDOW": "", "SPOOL_LAB_ALPHA": "0.5",
              "SPOOL_LAB_FRONTIER_REF": "topk", "SPOOL_LAB_FRONTIER_K": "5", "SPOOL_LAB_NORMALIZE": "1",
              "SPOOL_LAB_SELECTOR": "1", "SPOOL_SEL_WEIGHT": "1", "SPOOL_SEL_NONOM_A": "-0.1",
              "SPOOL_LAB_REWARD_SPLIT": "val", "SPOOL_LAB_MIN_PEERS": "2", "SPOOL_LAB_PEER_TIMEOUT": "10800",
              "SPOOL_LAB_FALLBACK_N": "8", "SPOOL_LAB_NOVAL_R": "-0.1", "SPOOL_LAB_AUTO_SUBMIT_R_FACTOR": "1.0",
              "LAB_VALIDATE": "on", "SPOOL_LAB_FRONTIER_BONUS": "0",
              "SPOOL_TASKS_DIR": "/groups/gai51740/aci18914wh/msl/data/mle-dojo-harbor-tasks-v2-nokaggle-accum-reward/tasks",
              "SCORE_KEYS_DIR": "/groups/gai51740/aci18914wh/msl/data/mle-dojo-harbor-tasks-v2-nokaggle-accum-reward/tasks",
              "METRIC_DIRECTIONS": "/groups/gai51740/aci18914wh/msl/base/metric_directions_dojo_v2.json",
              "SPOOL_VERSION_SHIFT": "-1", "SPOOL_MAX_TOKENS": "131072", "SPOOL_LOSS_NORM": "experiment"}
SVC = {"url": "http://h:1", "run": "r", "token_file": "/tmp/t", "consumer": "platoon"}


def env_options(env):
    """Today's path: options_from_env + the service source, as the env-based frontend built them."""
    from src.lab_credit.estimator import options_from_env

    ms = int(env["SPOOL_MAX_STALENESS"])
    return asdict(options_from_env(env, max_staleness=ms, source="src.lab_credit.peers:service_source",
                                   source_options=dict(SVC)))


def test_round_trip(tmp_path):
    cfg = RC.resolve(RC.load(REPO / "configs/runs/c4-B.yaml"), SVC["url"], SVC["run"], SVC["token_file"], "/s")
    RC.dump(cfg, tmp_path / "a.yaml")
    again = RC.load(tmp_path / "a.yaml")
    assert again == cfg
    RC.dump(again, tmp_path / "b.yaml")
    assert (tmp_path / "a.yaml").read_text() == (tmp_path / "b.yaml").read_text()


def test_env_equivalent_config_gives_identical_credit_options(tmp_path):
    # the converter: today's environment -> a config -> the same credit_options
    cfg = RC.resolve(RC.from_env(LABSEL_ENV, "x"), SVC["url"], SVC["run"], SVC["token_file"])
    RC.dump(cfg, tmp_path / "x.yaml")
    assert RC.lab_options(RC.load(tmp_path / "x.yaml")) == env_options(LABSEL_ENV)
    # and the hand-written C4 arm B config is that environment (run_labsel.sh's defaults)
    c4 = RC.resolve(RC.load(REPO / "configs/runs/c4-B.yaml"), SVC["url"], SVC["run"], SVC["token_file"])
    assert RC.lab_options(c4) == env_options(LABSEL_ENV)


def test_conflict_refused_and_unknown_keys(tmp_path):
    with pytest.raises(RC.RunConfigError):
        RC.check_env({"SPOOL_LAB_ALPHA": "0.5"})
    RC.check_env({"SPOOL_LAB_WINDOW": "", "PATH": "/bin"})       # empty is not a setting
    (tmp_path / "bad.yaml").write_text("trainer: {batch: 3}\n")
    with pytest.raises(RC.RunConfigError):
        RC.load(tmp_path / "bad.yaml")
    (tmp_path / "bad2.yaml").write_text("credit: {estimator: lab, options: {alfa: 0.5}}\n")
    with pytest.raises(RC.RunConfigError):
        RC.load(tmp_path / "bad2.yaml")
    (tmp_path / "bad3.yaml").write_text("credit: {estimator: lab, options: {max_staleness: 4}}\ntrainer: {max_staleness: 6}\n")
    with pytest.raises(RC.RunConfigError):
        RC.load(tmp_path / "bad3.yaml")


def test_frontend_reads_only_the_config(tmp_path):
    """The frontend refuses SPOOL_LAB_* beside its config, and its platoon config takes every setting from the file."""
    pytest.importorskip("platoon")
    run_dir = tmp_path / "backend"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps({"model": {"name": "Qwen/Qwen3.5-9B"},
                                                  "gateway": {"max_tokens_per_datum": 131072}}))
    (run_dir / "gateway.json").write_text(json.dumps({"status": "ready", "url": "http://x:1", "ip": "x"}))
    cfg = RC.resolve(RC.load(REPO / "configs/runs/c4-B.yaml"), SVC["url"], SVC["run"], SVC["token_file"])
    RC.dump(cfg, tmp_path / "rc.yaml")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SPOOL_", "LAB_", "EXPERIENCE_", "GLOBAL_",
                                                                     "NUM_ROLLOUT", "LR"))}
    cmd = [sys.executable, "-m", "src.experience.frontend", "--run-dir", str(run_dir), "--config",
           str(tmp_path / "rc.yaml"), "--dry-run"]
    p = subprocess.run(cmd, cwd=REPO, env={**env, "SPOOL_LAB_ALPHA": "0.3"}, capture_output=True, text=True)
    assert p.returncode != 0 and "SPOOL_LAB_ALPHA" in (p.stderr + p.stdout)
    p = subprocess.run(cmd, cwd=REPO, env={**env, "GLOBAL_BATCH_SIZE": "999", "NUM_ROLLOUT": "999",
                                           "SPOOL_MAX_STALENESS": "1"}, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads((run_dir / "platoon-train.json").read_text())
    t = out["train"]
    assert (t["batch_size"], t["max_training_steps"], t["max_staleness"]) == (49, 20, 6)
    e = out["environments"][0]
    assert e["credit"] == "src.lab_credit.estimator:LabCreditEstimator"
    assert e["credit_options"] == RC.lab_options(cfg)
    assert e["workflow_kwargs"]["max_staleness"] == 6 and e["workflow_kwargs"]["experience_run"] == "r"


def test_estimator_and_service_source_read_no_spool_env(monkeypatch):
    from src.lab_credit.estimator import LabCreditEstimator, LabCreditOptions
    from src.lab_credit.peers import ServicePeerSource

    monkeypatch.setenv("SPOOL_NOW", "1.0")
    monkeypatch.setenv("SPOOL_LAB_ALPHA", "0.9")
    src = ServicePeerSource(client=None)
    assert src.now() > 1e9                     # the time, not SPOOL_NOW (replays pin it with set_clock)
    est = LabCreditEstimator(None, LabCreditOptions(alpha=0.25), source=src)
    assert est.options.alpha == 0.25 and est.shaper.rule.alpha == 0.25


def test_default_labsel_config_is_c4_arm_b_at_labsel_length():
    """configs/runs/labsel1.yaml (run_labsel.sh's default RUN_CONFIG): C4 arm B's validated credit + trainer settings,
    labsel's run length and batch (35 experiences ~= 128 segments; C4 arm B ran 49)."""
    lab = RC.resolve(RC.load(REPO / "configs/runs/labsel1.yaml"), SVC["url"], SVC["run"], SVC["token_file"])
    c4 = RC.resolve(RC.load(REPO / "configs/runs/c4-B.yaml"), SVC["url"], SVC["run"], SVC["token_file"])
    assert RC.lab_options(lab) == env_options(LABSEL_ENV) == RC.lab_options(c4)
    assert RC.estimator_ref(lab) == "src.lab_credit.estimator:LabCreditEstimator"
    t = lab["trainer"]
    assert (t["steps"], t["batch_experiences"], t["kl_coef"], t["max_staleness"]) == (100, 35, 0.01, 6)
    assert (t["loss_norm"], t["version_shift"], t["max_tokens"]) == ("experiment", -1, 131072)
    o = lab["credit"]["options"]
    assert (o["alpha"], o["frontier_ref"], o["frontier_k"], o["normalize"], o["reward_split"], o["selector"]) == \
        (0.5, "topk", 5, True, "val", True)
    assert {k: v for k, v in lab["trainer"].items() if k not in ("steps", "wandb_name", "batch_experiences")} == \
        {k: v for k, v in c4["trainer"].items() if k not in ("steps", "wandb_name", "batch_experiences")}
    assert lab["experience"] == c4["experience"]
    text = (REPO / "configs/runs/labsel1.yaml").read_text()
    assert "OPEN DECISION" not in text and "batch_experiences: 35" in text


def test_default_smoke_config_is_e2():
    sm = RC.load(REPO / "configs/runs/labsel-smoke.yaml")
    e2 = RC.load(REPO / "configs/runs/e2-labsel-smoke.yaml")
    assert sm["name"] == "labsel-smoke" and sm["trainer"]["steps"] == 3 and sm["trainer"]["batch_experiences"] == 8
    strip = lambda c: {**c, "name": None, "trainer": {**c["trainer"], "wandb_name": None}}  # noqa: E731
    assert strip(sm) == strip(e2)
