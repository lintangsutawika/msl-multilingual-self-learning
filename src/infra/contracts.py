"""Types shared by the pool and the job launcher (from harnessforge.contracts, trimmed to what MSL uses: the policy /
pool spec and the batch-job types; the eval types and TrialRecord are dropped)."""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class PolicyRef:
    """A model checkpoint the pool can serve. `path` is an HF-format directory (or hub id);
    `base_model` gives the tokenizer/chat template/parsers when `path` is a fine-tune."""
    id: str
    path: str
    base_model: str | None = None


@dataclass(frozen=True)
class PoolSpec:
    nodes: int = 4                      # configurable; one launcher job per node
    gpus_per_node: int = 8
    engine: str = "sglang"
    tp: int = 1                          # tensor parallel per engine (dp = gpus_per_node // tp)
    served_name: str = "policy"          # model name clients send
    max_context: int | None = None
    engine_args: dict[str, Any] = field(default_factory=dict)
    launcher: dict[str, Any] = field(default_factory=dict)   # queue/account/walltime/...


@runtime_checkable
class ModelPool(Protocol):
    """A long-lived set of inference engines behind one OpenAI-compatible endpoint.

    Serves harness evaluations and, during training, acts as the rollout engine: `load` swaps
    every engine to a new policy (e.g. after a GRPO run, or each RL step). Trials record which
    policy served them (TrialRecord.policy), so a swap mid-evaluation is detectable."""

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def endpoint(self) -> str: ...                      # OpenAI base URL, e.g. http://host:port/v1
    def policy(self) -> PolicyRef: ...
    def load(self, policy: PolicyRef, *, drain: bool = True) -> None: ...
    def health(self) -> dict[str, Any]: ...


# ----------------------------------------------------------------------------- launching
class JobState(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"


@dataclass(frozen=True)
class JobSpec:
    """A batch job described in Python (no hand-written job scripts)."""
    name: str
    command: Sequence[str]
    nodes: int = 1
    gpus: int = 0                        # per node
    cpus: int = 0                        # per node
    walltime: str = "4:00:00"
    env: dict[str, str] = field(default_factory=dict)
    log: Path | None = None
    options: dict[str, Any] = field(default_factory=dict)   # queue, account, resource type, host


@dataclass(frozen=True)
class JobStatus:
    state: JobState
    exit_code: int | None = None
    hosts: tuple[str, ...] = ()


@runtime_checkable
class Launcher(Protocol):
    def submit(self, spec: JobSpec) -> str: ...
    def status(self, job_id: str) -> JobStatus: ...
    def cancel(self, job_id: str) -> None: ...
