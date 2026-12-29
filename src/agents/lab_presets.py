"""The lab format v2 presets (docs/labsel/LAB_V2.md §3), pure: the external LabAgent (resolve_config), the dispatcher
(task groups: a visit's parallel experiments and its lab budget) and the launcher (training defaults to deep) read the
same table.

    wide  4 parallel, 60 min / 200 steps per experiment
    deep  2 parallel, 150 min / 500 steps per experiment

A visit's lab budget is the lab's run budget (LAB_TOTAL_SECONDS, LAB_TOTAL_STEPS; new experiments start while
LAB_MIN_START_SECONDS / LAB_MIN_START_STEPS are left: src/rollout/lab_runner.py continuous_cfg / plan_next)."""
from __future__ import annotations

PRESETS = {"wide": {"LAB_PARALLEL": "4", "LAB_EXP_MAX_SECONDS": "3600", "LAB_EXP_MAX_ITER": "200"},
           "deep": {"LAB_PARALLEL": "2", "LAB_EXP_MAX_SECONDS": "9000", "LAB_EXP_MAX_ITER": "500"}}


def preset_env(env: dict, preset: str | None = None) -> dict:
    """The LAB_* settings of `env` with its preset (LAB_PRESET, or `preset`) filled in where `env` sets none, as the
    LabAgent resolves them (explicit settings win; LAB_THREADS defaults to 20 / LAB_PARALLEL). {} keys of env other
    than LAB_* are left out. No preset: env's LAB_* as they are."""
    out = {k: v for k, v in env.items() if k.startswith("LAB_") and v not in (None, "")}
    p = str(preset or env.get("LAB_PRESET") or "").lower()
    if not p:
        return out
    if p not in PRESETS:
        raise ValueError(f"preset must be one of {sorted(PRESETS)}, got {p!r}")
    for k, v in PRESETS[p].items():
        out.setdefault(k, v)
    out.setdefault("LAB_THREADS", str(20 // int(out["LAB_PARALLEL"])))
    out["LAB_PRESET"] = p
    return out
