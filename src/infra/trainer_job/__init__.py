"""The trainer-engine job (miles-tinker's Tinker server on one rt_HF node, attached to engines MSL lent).

    python -m src.infra.trainer_job run --run-dir <trainer run>/backend          (inside the PBS job)
    python -m src.infra.trainer_job exporter-argv --run-dir ... --out ...      (backend.pbs; JSON argv)
"""
from .run import RunPaths, TrainerRun

__all__ = ["RunPaths", "TrainerRun"]
