"""The run config of the experience path (stage 1 of moving settings out of the environment;
docs/agents/EXPERIENCE_AND_CREDIT.md §3.10).

    configs/runs/<name>.yaml        what a launch reads (RUN_CONFIG=...)
    <trainer run>/run-config.yaml   the resolved copy the launcher writes (service url, run, token file filled in)

Sections:
    credit       estimator (lab | engine | fixed | module:Class) and its options (lab: LabCreditOptions' fields: alpha,
                 frontier_ref, frontier_k, normalize, window, min_peers, peer_timeout, fallback_n, reward_split,
                 validate, noval_r, auto_submit_factor, frontier_bonus, selector, sel_weight, sel_nonom, score_keys_dir,
                 tasks_dir, directions_file, reward_backfill, assign_timeout_s); the frontend adds the service source
    trainer      steps, batch_experiences, lr, kl_coef, max_staleness, max_tokens, loss_norm, version_shift,
                 critic_only_steps, checkpoint_every, sample_timeout_s, wandb_{name,project,mode}
    experience   store, run, url, token_file (a path; the token never enters the config), consumer, prefetch, kinds,
                 prefer_kinds, lease_s, ready {min_peers, window, peer_timeout}

The new path (src/experience/frontend.py, ExperienceWorkflow, LabCreditEstimator) reads only this file; a SPOOL_LAB_*
variable beside it is refused (check_env), so no setting is silently overridden. options_from_env / from_env stay as
converters for replays of old runs and for writing a config equivalent to an environment.

    python -m src.experience.runconfig resolve --config C --out O [--url U --run R --token-file T --store S]
    python -m src.experience.runconfig shell --config C        # shell exports for the launcher
    python -m src.experience.runconfig from-env --name N > C   # a config equivalent to this environment
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import sys
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "name": None,
    "credit": {"estimator": "lab", "options": {}},
    "trainer": {"steps": 20, "batch_experiences": 49, "lr": 2e-6, "kl_coef": 0.01, "max_staleness": 6,
                "max_tokens": 131072, "loss_norm": "experiment", "version_shift": -1, "critic_only_steps": 0,
                "min_ready": None, "min_ready_timeout_s": 0,
                "checkpoint_every": None, "sample_timeout_s": 86400, "wandb_name": None,
                "wandb_project": "msl-lifelong", "wandb_mode": "offline"},
    "experience": {"store": None, "run": None, "url": None, "token_file": None, "consumer": "platoon", "prefetch": 4,
                   "kinds": ["experiment", "selector"], "prefer_kinds": [], "lease_s": 1800.0,
                   "ready": {"min_peers": 2, "window": None, "peer_timeout": 10800.0}},
}
ESTIMATORS = {"lab": "src.lab_credit.estimator:LabCreditEstimator", "engine": "src.credit.engine_lab:EngineLabCredit",
              "fixed": "src.credit.fixed:FixedCredit"}
CONFLICT_PREFIXES = ("SPOOL_LAB_",)


class RunConfigError(ValueError):
    pass


def _merge(base: dict, over: dict, where: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k not in base:
            raise RunConfigError(f"unknown key {where}{k}")
        if isinstance(base[k], dict) and k != "options":
            if not isinstance(v, dict):
                raise RunConfigError(f"{where}{k}: a mapping")
            out[k] = _merge(base[k], v, f"{where}{k}.")
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(path: str | os.PathLike) -> dict:
    """The config with every default filled in; unknown keys are refused; credit options are checked against the
    estimator's schema (lab: LabCreditOptions)."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return validate(_merge(DEFAULTS, raw))


def validate(cfg: dict) -> dict:
    t, x = cfg["trainer"], cfg["experience"]
    if t["loss_norm"] not in ("platoon", "experiment"):
        raise RunConfigError(f"trainer.loss_norm {t['loss_norm']!r}: platoon | experiment")
    if x["ready"]["window"] is None:
        x["ready"]["window"] = t["max_staleness"]
    if t["min_ready"] is not None and int(t["min_ready"]) < 1:
        raise RunConfigError("trainer.min_ready: >= 1 (unset = batch_experiences)")
    if cfg["credit"]["estimator"] == "lab":
        lab_options(cfg, check_only=True)
    return cfg


def dump(cfg: dict, path: str | os.PathLike) -> None:
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))


def estimator_ref(cfg: dict) -> str:
    e = cfg["credit"]["estimator"]
    return ESTIMATORS.get(e, e)


def lab_options(cfg: dict, check_only: bool = False) -> dict:
    """credit_options of `credit: lab`: the config's options + the service source; max_staleness (the window's
    default) from trainer.max_staleness."""
    from src.lab_credit.estimator import LabCreditOptions

    o = dict(cfg["credit"]["options"])
    known = {f.name for f in fields(LabCreditOptions)}
    bad = sorted(set(o) - known)
    if bad:
        raise RunConfigError(f"credit.options: unknown {bad} (LabCreditOptions)")
    if o.get("source") not in (None, "src.lab_credit.peers:service_source"):
        raise RunConfigError("credit.options.source: the experience path reads peers from the service")
    o.setdefault("max_staleness", cfg["trainer"]["max_staleness"])
    if o["max_staleness"] != cfg["trainer"]["max_staleness"]:
        raise RunConfigError("credit.options.max_staleness differs from trainer.max_staleness")
    x = cfg["experience"]
    o["source"] = "src.lab_credit.peers:service_source"
    o["source_options"] = {"url": x["url"], "run": x["run"], "token_file": x["token_file"], "consumer": x["consumer"]}
    try:
        parsed = LabCreditOptions(**o)
    except (TypeError, ValueError) as e:
        raise RunConfigError(f"credit.options: {e}") from None
    return {} if check_only else asdict(parsed)


def check_env(env=None) -> None:
    """Refuse a SPOOL_LAB_* variable beside a run config: it would look like a setting and be ignored."""
    env = os.environ if env is None else env
    hit = sorted(k for k in env if k.startswith(CONFLICT_PREFIXES) and env[k] not in ("",))
    if hit:
        raise RunConfigError(f"a run config is in use and {', '.join(hit)} {'is' if len(hit) == 1 else 'are'} set: "
                             "settings live in the config now (unset them, or put them in credit.options)")


def resolve(cfg: dict, url: str | None = None, run: str | None = None, token_file: str | None = None,
            store: str | None = None) -> dict:
    cfg = copy.deepcopy(cfg)
    x = cfg["experience"]
    for k, v in (("url", url), ("run", run), ("token_file", token_file), ("store", store)):
        if v:
            x[k] = v
    return validate(cfg)


def plugin_lab_env(cfg: dict, paths: dict) -> dict:
    """The lab credit layer's settings for the Harbor plugin's outcome decisions (rollout side; stage 2 moves the
    plugin to the config too): the run's paths + the reward split / validation that decide peer-eligibility."""
    o = cfg["credit"]["options"]
    env = {k: str(v) for k, v in paths.items() if v is not None}
    env.update(SPOOL_LAB_REWARD_SPLIT=str(o.get("reward_split", "test")),
               LAB_VALIDATE="on" if o.get("validate", True) else "off", SPOOL_SOURCE="trials",
               SPOOL_MAX_STALENESS=str(cfg["trainer"]["max_staleness"]),
               SPOOL_VERSION_SHIFT=str(cfg["trainer"]["version_shift"]),
               SPOOL_MAX_TOKENS=str(cfg["trainer"]["max_tokens"]))
    if o.get("reward_backfill"):
        env["SPOOL_REWARD_BACKFILL"] = "verifier"
    return env


def min_ready(cfg: dict) -> int:
    """How many ready experiences the trainer algorithm waits for before its first step (unset: one batch)."""
    t = cfg["trainer"]
    return int(t["min_ready"] if t["min_ready"] is not None else t["batch_experiences"])


def service_run_config(cfg: dict) -> dict:
    """The service-side run config the launcher creates and the trainer algorithm's handshake checks."""
    t, x = cfg["trainer"], cfg["experience"]
    return {"version_shift": t["version_shift"], "max_staleness": t["max_staleness"],
            "critic_only_steps": t["critic_only_steps"], "ready_policy": "lab_peers",
            "ready_options": {"window": x["ready"]["window"], "min_peers": x["ready"]["min_peers"],
                              "peer_timeout": x["ready"]["peer_timeout"]},
            "kinds": list(x["kinds"])}


def write_plugin_env(cfg: dict, rollout_dir, exclude: str, out) -> Path:
    """<rollout run>/experience-lab-env.json: the Harbor plugin's outcome settings, from the config."""
    o, r = cfg["credit"]["options"], Path(rollout_dir)
    paths = {"SPOOL_TRIALS_DIR": r / "trials", "SPOOL_RECORDS_DIR": r / "records",
             "SPOOL_LAB_INDEX_DIR": r / "lab_index", "SPOOL_SEL_DIR": r / "selections", "SPOOL_DIR": r / "spool",
             "SPOOL_TASKS_DIR": o.get("tasks_dir"), "SCORE_KEYS_DIR": o.get("score_keys_dir") or o.get("tasks_dir"),
             "METRIC_DIRECTIONS": o.get("directions_file"), "SPOOL_EXCLUDE_TASKS": exclude or None}
    Path(out).write_text(json.dumps(plugin_lab_env(cfg, paths), indent=1))
    return Path(out)


def from_env(env, name: str | None = None) -> dict:
    """A config equivalent to today's environment (SPOOL_* / LAB_* / trainer variables): the converter for old runs."""
    from src.lab_credit.config import LabConfig
    from src.lab_credit.estimator import options_from_env

    o = asdict(options_from_env(env))
    for k in ("source", "source_options", "assign_timeout_s"):
        o.pop(k, None)
    ms = LabConfig.from_env(dict(env)).max_staleness
    cfg = _merge(DEFAULTS, {"name": name, "credit": {"estimator": "lab", "options": o}})
    t = cfg["trainer"]
    t["max_staleness"] = ms if ms is not None else t["max_staleness"]
    for key, var, cast in (("max_tokens", "SPOOL_MAX_TOKENS", int), ("loss_norm", "SPOOL_LOSS_NORM", str),
                           ("version_shift", "SPOOL_VERSION_SHIFT", int), ("steps", "NUM_ROLLOUT", int),
                           ("lr", "LR", float), ("kl_coef", "KL_COEF", float),
                           ("critic_only_steps", "SPOOL_CRITIC_ONLY_STEPS", int)):
        if env.get(var) not in (None, ""):
            t[key] = cast(env[var])
    x = cfg["experience"]["ready"]
    x["min_peers"], x["peer_timeout"] = o["min_peers"], o["peer_timeout"]
    x["window"] = o["window"]
    return validate(cfg)


def shell(cfg: dict) -> str:
    """Exports the launcher needs (values from the config; nothing secret)."""
    t, x = cfg["trainer"], cfg["experience"]
    kv = {"RC_NAME": cfg["name"] or "", "RC_STORE": x["store"] or "", "RC_RUN": x["run"] or "",
          "RC_READY": json.dumps({"window": x["ready"]["window"], "min_peers": x["ready"]["min_peers"],
                                  "peer_timeout": x["ready"]["peer_timeout"]}),
          "RC_MAX_STALENESS": t["max_staleness"], "RC_VERSION_SHIFT": t["version_shift"],
          "RC_CRITIC_ONLY": t["critic_only_steps"], "RC_KINDS": json.dumps(x["kinds"]),
          "KL_COEF": t["kl_coef"], "RC_STEPS": t["steps"], "RC_BATCH": t["batch_experiences"]}
    return "\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in kv.items())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["resolve", "shell", "from-env", "check", "plugin-env"])
    ap.add_argument("--rollout-dir", default="")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--config", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--name", default=None)
    for k in ("url", "run", "token-file", "store"):
        ap.add_argument(f"--{k}", default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "from-env":
            print(yaml.safe_dump(from_env(os.environ, a.name), sort_keys=False), end="")
            return 0
        cfg = load(a.config)
        if a.cmd == "plugin-env":
            print(write_plugin_env(cfg, a.rollout_dir, a.exclude, a.out))
        elif a.cmd == "check":
            check_env()
            print("ok")
        elif a.cmd == "shell":
            print(shell(cfg))
        else:
            dump(resolve(cfg, a.url, a.run, a.token_file, a.store), a.out)
            print(a.out)
    except RunConfigError as e:
        print(f"run config: {e}", file=sys.stderr)
        return 78
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
