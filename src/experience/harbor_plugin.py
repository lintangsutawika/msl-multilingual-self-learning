"""The rewards path: a Harbor job plugin that posts each trial's outcome to the experience service when the trial ends
(docs/agents/EXPERIENCE_AND_CREDIT.md §3.3-§3.4).

    harbor run ... --plugin src.experience.harbor_plugin:ExperiencePlugin \
        --pk url=http://<host>:8740 --pk run=<run> --pk token_file=<store>/runs/<run>/token \
        [--pk mode=lab --pk lab_env=<env.json>] [--pk backfill_steps=true]

Harbor 0.22.0 emits TrialEvent.END from Trial._finalize after result.json is written, with the full TrialResult
(verifier_result included); a cancelled trial emits CANCEL. A plugin's on_job_start(job) registers both
(job.on_trial_ended, job.add_hook), as Harbor's own Hub uploader does: no wrapper and no Harbor patch.

mode=lab: the outcome is LabCredit's own decision for the MSL trial (src/experience/outcomes.lab_outcome) with the
lab credit layer configured from lab_env (a JSON of SPOOL_* / LAB_* settings; source trials) laid over os.environ.
mode=plain: scored with the verifier's reward, or the Harbor exception as error / timeout / cancelled.

backfill_steps: when the service holds fewer steps than the trial's ATIF trajectories (the agent's stream failed), the
plugin sends the missing ones (idempotent by seq) and ends the experience: the trial dir stays a complete source.
A failure here is logged and never fails the trial.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

from harbor.models.job.plugin import BaseJobPlugin
from harbor.trial.hooks import TrialEvent, TrialHookEvent

from .client import ExperienceClient
from .outcomes import lab_outcome, step_from_call

logger = logging.getLogger(__name__)


def _bool(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def trial_layout(event: TrialHookEvent) -> tuple[Path, str, Path]:
    """(Harbor trial dir, MSL trial name, MSL trials root): the dispatcher runs one Harbor job per MSL trial, so the
    job dir (Harbor's trials_dir) is runs/<run>/trials/<trial>."""
    tdir = Path(event.config.trials_dir) / event.config.trial_name
    return tdir, tdir.parent.name, tdir.parent.parent


def plain_outcome(event: TrialHookEvent, cancelled: bool = False) -> dict:
    r = event.result
    finished = (r.finished_at.timestamp() if getattr(r, "finished_at", None) else None) or __import__("time").time()
    if cancelled:
        return {"status": "cancelled", "reason": "cancelled", "finished_at": finished}
    vr = getattr(r, "verifier_result", None)
    rewards = getattr(vr, "rewards", None) if vr is not None else None
    if rewards:
        reward = rewards.get("reward", next(iter(rewards.values())))
        return {"status": "scored", "reward": float(reward), "finished_at": finished, "facts": {"rewards": rewards}}
    exc = getattr(r, "exception_info", None)
    kind = getattr(exc, "exception_type", None) or "no_verifier_result"
    status = "timeout" if "Timeout" in str(kind) else "error"
    return {"status": status, "failure_kind": str(kind), "reason": str(kind), "finished_at": finished}


def backfill(client, trial_dir: Path, exp: str) -> int:
    """Send the trial's ATIF steps the service lacks (the agent's stream failed); end the experience."""
    from src.lab_credit.trials import trajectory_calls

    calls = []
    for f in sorted(trial_dir.glob("agent/trajectories/*.json")):
        try:
            calls += trajectory_calls(json.loads(f.read_text()))
        except Exception as e:  # noqa: BLE001
            logger.warning("experience plugin: unreadable %s: %s", f, e)
    gap = any(c.get("capture_gap") for c in calls)
    calls = [c for c in calls if not c.get("capture_gap")]
    try:
        have = client.experience(exp)
    except Exception:  # noqa: BLE001 - never opened (the stream was off)
        client.open(exp)
        have = client.experience(exp)
    n = have.get("n_steps", 0)
    if have.get("end") is None and len(calls) > n:
        steps = [step_from_call(c, i) for i, c in enumerate(calls)][n:]
        for i in range(0, len(steps), 16):
            client.add_steps(exp, steps[i:i + 16])
    if have.get("end") is None:
        client.end(exp, len(calls), ended_by="plugin", capture_gap=gap)
    return max(0, len(calls) - n)


class ExperiencePlugin(BaseJobPlugin):
    def __init__(self, url: str, run: str, token_file: str, mode: str = "lab", lab_env: str | None = None,
                 backfill_steps: Any = True, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.client = ExperienceClient.from_options(url, run, token_file)
        self.mode, self.lab_env, self.backfill_steps = mode, lab_env, _bool(backfill_steps)
        self._lab = None

    def lab(self, trials_root: Path):
        if self._lab is None:
            from src.lab_credit import LabConfig, LabCredit

            env = dict(os.environ)
            if self.lab_env:
                env.update(json.loads(Path(self.lab_env).read_text()))
            env["SPOOL_TRIALS_DIR"] = str(trials_root)
            env.setdefault("SPOOL_SOURCE", "trials")
            env["SPOOL_SEG_INDEX"] = "off"
            self._lab = LabCredit(LabConfig.from_env(env), log=lambda m: logger.info("%s", m))
        return self._lab

    def post(self, event: TrialHookEvent, cancelled: bool = False) -> None:
        tdir, trial, root = trial_layout(event)
        exc = getattr(getattr(event, "result", None), "exception_info", None)
        if self.mode == "lab" and "Cancelled" in str(getattr(exc, "exception_type", "") or ""):
            # a cancelled lab trial is no outcome (Harbor job resume reruns it under the same name, and its stream
            # resets the experience); never resumed, it stays ungraded: never ready, never a peer
            logger.warning("experience plugin: %s was cancelled: no outcome", trial)
            return
        if self.backfill_steps and self.mode == "lab":
            n = backfill(self.client, tdir, trial)
            if n:
                logger.warning("experience plugin: %s: %d steps backfilled from the trial dir", trial, n)
        if self.mode == "lab":
            got = lab_outcome(self.lab(root), trial)
            if got is None:
                logger.warning("experience plugin: %s has no result.json at END", trial)
                return
            meta, outcome = got
        else:
            meta, outcome = {"task": event.task_name, "kind": "episode"}, plain_outcome(event, cancelled)
        self.client.outcome(trial if self.mode == "lab" else event.config.trial_name, outcome, meta)

    async def on_job_start(self, job) -> None:
        async def ended(event: TrialHookEvent) -> None:
            try:
                await asyncio.to_thread(self.post, event)
            except Exception as e:  # noqa: BLE001 - never fail the trial
                logger.error("experience plugin: outcome of %s not posted: %s", event.config.trial_name, e)

        async def cancelled(event: TrialHookEvent) -> None:
            if self.mode == "lab":
                return  # the lab outcome follows from the trial dir at END (_finalize runs after a cancel too)
            try:
                await asyncio.to_thread(self.post, event, True)
            except Exception as e:  # noqa: BLE001
                logger.error("experience plugin: cancel of %s not posted: %s", event.config.trial_name, e)

        job.on_trial_ended(ended)
        job.add_hook(TrialEvent.CANCEL, cancelled)

    async def on_job_end(self, job_result) -> None:
        return None
