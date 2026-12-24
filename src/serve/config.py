"""What a launch is: the stack switches with their defaults and opt-outs, paths, run names and the refusals
(docs/port/README.md "Defaults and opt-outs"). Pure: built from an environment mapping (tests pass their own)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEF_STORE = "/groups/gai51740/aci18914wh/msl/runs"
DEF_TASKS = "/groups/gai51740/aci18914wh/msl/data/mle-dojo-harbor-tasks-v2-nokaggle/tasks"
DEF_DIRECTIONS = "/groups/gai51740/aci18914wh/msl/base/metric_directions_dojo_v2.json"
DEF_EXCLUDE = ("covid19-global-forecasting-week-2,covid19-global-forecasting-week-3,covid19-global-forecasting-week-4,"
               "demand-forecasting-kernels-only,rossmann-store-sales,walmart-recruiting-store-sales-forecasting,"
               "bike-sharing-demand,loan-default-prediction,novozymes-enzyme-stability-prediction")
DEF_EXP_PY = "/home/aci18914wh/hf-dev/train/platoon-msl-venv/bin/python"
# the trainer algorithm (platoon) must speak the trainer engine's Tinker SDK: miles-tinker mainline (BACKEND_MILES=
# mainline) accepts only tinker 0.40.1 clients -> platoon 0.7.2 + tinker 0.40.1 (+ docs/port/platoon-0.7-msl.patch)
DEF_TRAINER_PY = {"msl-kl": DEF_EXP_PY,
                  "mainline": "/home/aci18914wh/hf-dev/train/platoon-msl-main-venv/bin/python"}
# Longest trainable segment, the same on both trainers (C4 A/B): the trainer engine trains at context parallel 1.
SPOOL_MAX_TOKENS_DEFAULT = "131072"


class ConfigError(ValueError):
    """A launch that must not start; the message says what to set."""


@dataclass
class Launch:
    env: dict
    name: str
    store: Path
    tasks: str
    directions: str
    exclude: str
    queue: str
    project: str
    walltime: str
    trainer_kind: str
    agent_kind: str
    experience: bool
    capture: int
    origin: dict = field(default_factory=dict)        # switch -> "default" | "set"
    run_config: str = ""
    pool_spec: str = ""
    fleet_spec: str = ""
    fleet_spec_gpu: str = ""
    backend_run_id: str = ""
    exp_py: str = DEF_EXP_PY
    trainer_py: str = DEF_EXP_PY
    exp_store: str = ""
    ext_venv: str = ""

    @property
    def rollout_run(self) -> str:
        return f"rollout-{self.name}"

    @property
    def trainer_run(self) -> str:
        return f"trainer-{self.name}"

    @property
    def rollout_dir(self) -> Path:
        return self.store / self.rollout_run

    @property
    def trainer_dir(self) -> Path:
        return self.store / self.trainer_run

    @property
    def engine_dir(self) -> Path:   # the trainer engine's run dir (older code: "backend")
        return self.trainer_dir / "backend"

    def get(self, k: str, default: str = "") -> str:
        v = self.env.get(k)
        return default if v in (None, "") else v

    def wait_s(self, k: str, default: float) -> float:
        return float(self.get(k, str(default)))


def _set(env, k) -> bool:
    return env.get(k) not in (None, "")


def resolve(env=None) -> Launch:
    env = dict(os.environ if env is None else env)
    origin = {}
    tk, tb = env.get("TRAINER_KIND") or "", env.get("TRAINER_BACKEND") or ""
    if tk and tb and tk != tb:
        raise ConfigError(f"TRAINER_KIND={tk} and its alias TRAINER_BACKEND={tb} disagree: set one")
    kind = tk or tb
    origin["TRAINER_KIND"] = "set" if kind else "default"
    kind = kind or "platoon"
    if kind not in ("platoon", "miles"):
        raise ConfigError(f"TRAINER_KIND (alias TRAINER_BACKEND) must be miles or platoon (got {kind})")
    for k in ("DISPATCH_AGENT_KIND", "EXPERIENCE", "CAPTURE"):
        origin[k] = "set" if _set(env, k) else "default"
    agent = env.get("DISPATCH_AGENT_KIND") or ("external" if kind == "platoon" else "installed")
    if agent not in ("installed", "external"):
        raise ConfigError(f"DISPATCH_AGENT_KIND must be installed or external (got {agent})")
    exp = env.get("EXPERIENCE") or ("1" if kind == "platoon" else "0")
    if exp not in ("0", "1"):
        raise ConfigError(f"EXPERIENCE must be 0 or 1 (got {exp})")
    # the experience path never reads the forwarder spool: off unless asked (CAPTURE=1, the deprecated shadow spool)
    cap = env.get("CAPTURE") or ("0" if exp == "1" else "1")
    if cap not in ("0", "1"):
        raise ConfigError(f"CAPTURE must be 0 or 1 (got {cap})")
    name = env.get("NAME") or "lab-port"
    store = Path(env.get("MSL_STORE") or DEF_STORE)
    return Launch(
        env=env, name=name, store=store, tasks=env.get("TASKS") or DEF_TASKS,
        directions=env.get("DIRECTIONS") or DEF_DIRECTIONS, exclude=env.get("EXCLUDE") or DEF_EXCLUDE,
        queue=env.get("QUEUE") or "R9920261300", project=env.get("PROJECT") or "gai51740",
        walltime=env.get("WALLTIME") or "72:00:00", trainer_kind=kind, agent_kind=agent, experience=exp == "1",
        capture=int(cap), origin=origin, run_config=env.get("RUN_CONFIG") or "", pool_spec=env.get("POOL_SPEC") or "",
        fleet_spec=env.get("HPCSB_FLEET_SPEC") or "", fleet_spec_gpu=env.get("HPCSB_FLEET_SPEC_GPU") or "",
        backend_run_id=env.get("BACKEND_RUN_ID") or f"msl-backend-{name}",
        exp_py=env.get("EXPERIENCE_PY") or DEF_EXP_PY,
        trainer_py=env.get("PLATOON_PY") or DEF_TRAINER_PY.get(env.get("BACKEND_MILES") or "msl-kl", DEF_EXP_PY),
        exp_store=env.get("EXPERIENCE_STORE") or f"/groups/gai51740/aci18914wh/msl/experience/{name}",
        ext_venv=env.get("MSL_EXT_VENV") or str(Path.home() / "msl-ext-venv"))


def _pool(spec: str) -> dict:
    return json.loads(Path(spec).read_text())


def lora_pool(L: Launch) -> dict:
    """The pool spec's LoRA facts: {"lora": bool (engines take adapters), "shared_outer": bool}."""
    if not (L.pool_spec and Path(L.pool_spec).is_file()):
        return {"lora": False, "shared_outer": False}
    try:
        d = _pool(L.pool_spec)
    except ValueError:
        return {"lora": False, "shared_outer": False}
    ea = (d.get("spec") or {}).get("engine_args") or {}
    on = bool((d.get("msl") or {}).get("lora") or ea.get("enable-lora") or ea.get("enable_lora"))
    return {"lora": on, "shared_outer": bool(ea.get("experts-shared-outer-loras") or ea.get("experts_shared_outer_loras"))}


def lora_reason(L: Launch) -> str:
    """Why this run is LoRA ("" when it is not): LORA_RANK / MEGATRON_MODEL_TYPE (the MILES trainer's switches,
    run_q36*.sh) or the pool spec ("msl": {"lora": true}, engine_args enable-lora)."""
    r = L.env.get("LORA_RANK") or ""
    if r not in ("", "0"):
        return f"LORA_RANK={r}"
    m = L.env.get("MEGATRON_MODEL_TYPE") or ""
    if m.endswith(("_lora", "-lora")):
        return f"MEGATRON_MODEL_TYPE={m}"
    if lora_pool(L)["lora"]:
        return "pool spec msl.lora / engine_args enable-lora"
    return ""


def check_lora_lend(L: Launch) -> None:
    """LoRA on the default path (docs/port/lora-lending.md): the trainer engine (miles-tinker msl-lora, disk-lora sync)
    pushes adapters into the lent engines, so the pool's engines must take adapters (enable-lora) in the per-expert
    layout miles' multi-LoRA trains. Refused otherwise, with what to use instead."""
    if L.trainer_kind != "platoon":
        return
    why, pool = lora_reason(L), lora_pool(L)
    if why and not pool["lora"]:
        raise ConfigError(
            f"REFUSED: this is a LoRA run ({why}) but POOL_SPEC={L.pool_spec} has no LoRA engines (--enable-lora): the "
            "trainer engine pushes adapters into the lent engines. Use a LoRA lend pool (configs/pool/"
            "msl-pool-q36-lend.json) with a LoRA run config (configs/runs/labsel-35b.yaml), or TRAINER_KIND=miles (or "
            "its alias TRAINER_BACKEND=miles) for the old MILES LoRA path.")
    if pool["lora"] and pool["shared_outer"]:
        raise ConfigError(
            f"REFUSED: POOL_SPEC={L.pool_spec} uses shared-outer expert LoRAs (experts-shared-outer-loras); miles' "
            "multi-LoRA trains the per-expert layout: use configs/pool/msl-pool-q36-lend.json, or TRAINER_KIND=miles.")


def check(L: Launch) -> None:
    """The refusals of `up` (no side effects). Raises ConfigError with what to set."""
    if not L.pool_spec:
        raise ConfigError("set POOL_SPEC=<pool.json> (scripts/port/pool.sh)")
    if not Path(L.pool_spec).is_file():
        raise ConfigError(f"POOL_SPEC {L.pool_spec} not found")
    check_lora_lend(L)
    if L.trainer_kind == "platoon" and not (_pool(L.pool_spec).get("msl") or {}).get("single_key"):
        raise ConfigError(f"TRAINER_KIND=platoon ({L.origin['TRAINER_KIND']}) needs a pool spec with \"msl\": "
                          f"{{\"single_key\": true}} (miles sends one key); POOL_SPEC={L.pool_spec} has none (or opt "
                          "out: TRAINER_KIND=miles (alias TRAINER_BACKEND))")
    if L.experience:
        if L.trainer_kind != "platoon":
            raise ConfigError("EXPERIENCE=1 needs TRAINER_KIND=platoon (alias TRAINER_BACKEND; with miles set "
                              "EXPERIENCE=0 too)")
        if L.agent_kind != "external":
            raise ConfigError("EXPERIENCE=1 needs DISPATCH_AGENT_KIND=external (the installed agent: EXPERIENCE=0)")
        if not (L.run_config and Path(L.run_config).is_file()):
            raise ConfigError("the default path (EXPERIENCE=1) needs RUN_CONFIG=configs/runs/<name>.yaml, e.g. "
                              "configs/runs/labsel1.yaml (docs/agents/EXPERIENCE_AND_CREDIT.md §3.10; got "
                              f"'{L.run_config}'); or opt out: TRAINER_KIND=miles (alias TRAINER_BACKEND)")
    if L.agent_kind == "external" and not os.access(Path(L.ext_venv) / "bin" / "harbor", os.X_OK):
        raise ConfigError(f"DISPATCH_AGENT_KIND=external needs the external agent's venv: {L.ext_venv}/bin/harbor "
                          "missing (scripts/port/mk_ext_venv.sh; or DISPATCH_AGENT_KIND=installed)")
    marker = L.trainer_dir / "BACKEND"
    if marker.is_file() and marker.read_text().strip() and marker.read_text().strip() != L.trainer_kind:
        raise ConfigError(f"{L.trainer_dir} belongs to TRAINER_KIND={marker.read_text().strip()}, not "
                          f"{L.trainer_kind}: one run never has two trainers (use another NAME)")


def local_launcher(L: Launch) -> bool:
    return ((_pool(L.pool_spec)["spec"].get("launcher") or {}).get("kind") == "local")
