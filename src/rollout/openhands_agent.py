"""Harbor's stock openhands-sdk agent plus an LLM-summarizing context condenser.

Harbor's runner builds ``Agent(llm, tools, agent_context)`` without a condenser, so a
long trial's prompt grows until it hits the model's context (MLE-Bench trials reach
150k+ tokens). This agent uploads the same runner with one addition: when
CONDENSER_MAX_EVENTS is set (an agent env, ``--ae``), the agent gets OpenHands'
``LLMSummarizingCondenser``, which replaces older history with an LLM-written summary
once the conversation exceeds that many events, keeping the first CONDENSER_KEEP_FIRST
events (system prompt + task). The summary call goes through the same relay session,
so it is recorded in the spool like any other call.

When TERMINAL_MAX_TIMEOUT is set, no terminal action may block longer than that many
seconds, whatever timeout the model asked for.

    harbor run -a src.rollout.openhands_agent:CondensingOpenHandsSDK \\
        --ae CONDENSER_MAX_EVENTS=120 ...
"""
import os
from pathlib import Path

from harbor.agents.installed import openhands_sdk as _sdk
from harbor.agents.installed.openhands_sdk import OpenHandsSDK

_HOOK = "    agent = Agent(**agent_kwargs)\n"
_CONDENSER = """\
    # msl: summarize older history past CONDENSER_MAX_EVENTS events so long runs stay
    # within the model's (and the trainer's) context.
    if os.environ.get("CONDENSER_MAX_EVENTS"):
        from openhands.sdk.context.condenser import LLMSummarizingCondenser

        agent_kwargs["condenser"] = LLMSummarizingCondenser(
            llm=llm.model_copy(update={"usage_id": "condenser"}),
            max_size=int(os.environ["CONDENSER_MAX_EVENTS"]),
            keep_first=int(os.environ.get("CONDENSER_KEEP_FIRST", "4")),
        )
        print(f"Condenser: max {os.environ['CONDENSER_MAX_EVENTS']} events")

    # msl: cap how long one terminal action may block at TERMINAL_MAX_TIMEOUT seconds. The
    # agent learned to poke a stuck shell (C-c, empty input, `echo ''`) with 3600-10000s
    # timeouts, idling a trial for hours (2026-11-05). OpenHands' own cap
    # (OH_RUNTIME_IDLE_TIMEOUT_SECONDS) skips exactly those inputs, so clamp every action
    # here. Only execution is capped; the model's tool call stays as generated.
    if os.environ.get("TERMINAL_MAX_TIMEOUT"):
        from openhands.tools.terminal.impl import TerminalExecutor

        _cap = float(os.environ["TERMINAL_MAX_TIMEOUT"])
        _run = TerminalExecutor.__call__

        def _capped(self, action, conversation=None):
            if action.timeout is not None and action.timeout > _cap:
                action = action.model_copy(update={"timeout": _cap})
            return _run(self, action, conversation)

        TerminalExecutor.__call__ = _capped
        print(f"Terminal timeout: max {_cap:g}s")
"""


def runner_source() -> str:
    text = (Path(_sdk.__file__).parent / "openhands_sdk_runner.py").read_text()
    if _HOOK not in text:
        raise RuntimeError("harbor's openhands_sdk_runner.py changed: no `agent = Agent(**agent_kwargs)` line")
    return text.replace(_HOOK, _CONDENSER + _HOOK, 1)


_RUN_HOOK = "    conversation.send_message(args.instruction)\n    conversation.run()\n"
_AUTO_CONTINUE = r"""    # msl LITE_AUTO_CONTINUE=1 (src.rollout.openhands_agent.LiteOpenHandsSDK): when the agent ends the conversation
    # (finish / plain-text turn / stuck) while wall-clock time and steps remain, send it a follow-up user message in
    # the SAME conversation and run again. Steps (agent.step calls) count across continuations toward MAX_ITERATIONS;
    # the wall-clock budget is LITE_AGENT_SECONDS from the runner's start (harbor's agent timeout still kills at the
    # task timeout). Stops after LITE_MAX_CONTINUES continuations or when < LITE_MIN_REMAINING_S remain.
    conversation.send_message(args.instruction)
    if os.environ.get("LITE_AUTO_CONTINUE") == "1":
        import time as _t
        _t0 = _RUNNER_T0
        _budget = float(os.environ.get("LITE_AGENT_SECONDS", "43200"))
        _cap = int(os.environ.get("MAX_ITERATIONS") or 3000)
        _maxc = int(os.environ.get("LITE_MAX_CONTINUES", "50"))
        _minrem = float(os.environ.get("LITE_MIN_REMAINING_S", "600"))
        _nsteps = [0]
        try:
            _orig_step = type(agent).step

            def _counted_step(self, *a, **k):
                _nsteps[0] += 1
                return _orig_step(self, *a, **k)

            type(agent).step = _counted_step
        except Exception as _e:  # noqa: BLE001
            print(f"[auto-continue] cannot count steps ({_e}); using the per-run cap only")
        _logf = "/logs/agent/auto_continue.jsonl"

        def _ac_log(**kw):
            line = json.dumps({"ts": _t.time(), **kw})
            print(f"[auto-continue] {line}", flush=True)
            try:
                with open(_logf, "a") as _f:
                    _f.write(line + "\n")
            except OSError:
                pass

        def _fmt(sec):
            sec = max(0, int(sec))
            return f"{sec // 3600} h {sec % 3600 // 60:02d} min"

        _cont, _errs = 0, 0
        while True:
            conversation.max_iteration_per_run = max(1, _cap - _nsteps[0])
            try:
                conversation.run()
                _errs = 0
            except Exception as _e:  # noqa: BLE001 - e.g. an LLM error: retry while budget remains
                _errs += 1
                _ac_log(event="run_error", error=f"{type(_e).__name__}: {str(_e)[:300]}", n_errors=_errs)
                if _errs >= 3:
                    raise
            _used = _t.time() - _t0
            _status = str(getattr(conversation.state, "execution_status", "?"))
            _left = _budget - _used
            _sleft = _cap - _nsteps[0]
            _why = ("steps" if _sleft <= 0 else "time" if _left < _minrem else "continues" if _cont >= _maxc else None)
            if _why:
                _ac_log(event="stop", reason=_why, status=_status, elapsed_s=round(_used), steps=_nsteps[0],
                        continues=_cont)
                break
            _cont += 1
            _pred = "/workspace/predictions.csv"
            try:
                with open(_pred, "rb") as _f:
                    _rows = sum(1 for _ in _f) - 1
                _have = f"It currently exists ({_rows} data rows) and is your answer so far."
            except OSError:
                _have = "It does NOT exist yet, so right now you would score nothing: write it."
            _ac_log(event="continue", n=_cont, status=_status, elapsed_s=round(_used), steps=_nsteps[0],
                    left_s=round(_left), steps_left=_sleft)
            conversation.send_message(
                f"The run is not over. You still have {_fmt(_left)} of wall-clock time and {_sleft} agent steps "
                f"(used so far: {_fmt(_used)} and {_nsteps[0]} steps). Your final submission is whatever "
                f"/workspace/predictions.csv holds when the time or steps run out. {_have} Keep improving your "
                f"solution: check your own validation score, try stronger models, features, tuning or ensembling, "
                f"and keep /workspace/predictions.csv holding your best model's predictions for every test id in the "
                f"sample submission format. Do not stop early; the run ends automatically.")
    else:
        conversation.run()
"""


def lite_runner_source() -> str:
    """runner_source() with the auto-continue loop (LITE_AUTO_CONTINUE) in place of the single run."""
    text = runner_source()
    if _RUN_HOOK not in text:
        raise RuntimeError("harbor's openhands_sdk_runner.py changed: no send_message(args.instruction) / run() pair")
    text = text.replace(_RUN_HOOK, _AUTO_CONTINUE, 1)
    return text.replace("def main():\n", "_RUNNER_T0 = __import__('time').time()\n\n\ndef main():\n", 1)


class CondensingOpenHandsSDK(OpenHandsSDK):
    # Pin the in-sandbox openhands-sdk/-tools install (harbor installs the latest by default). 1.63.0 (2026-11-19)
    # imports litellm.llms.openai.chat.gpt_5_transformation, which the resolved litellm lacks, so every agent died
    # at import. All runs up to then used 1.62.0. Override with OPENHANDS_SDK_VERSION.
    def __init__(self, *args, version=None, **kwargs):
        super().__init__(*args, version=version or os.environ.get("OPENHANDS_SDK_VERSION", "1.62.0"), **kwargs)

    def runner_text(self) -> str:
        return runner_source()

    async def install(self, environment) -> None:
        await super().install(environment)
        local = self.logs_dir / "run_agent.py"
        local.write_text(self.runner_text())
        await environment.upload_file(source_path=local, target_path="/installed-agent/run_agent.py")
        await environment.exec(command="chmod +x /installed-agent/run_agent.py", user="root")


ARCHIVE_MOUNT = "/var/lib/msl-lab/.archive-mount"  # src/rollout/dispatch.py mounts the trial's record snapshot here


class LabOpenHandsSDK(CondensingOpenHandsSDK):
    """MSL asynchronous accumulating lab (docs/accum/DESIGN.md): one trial = ONE experiment on one task. The runner
    (src/rollout/lab_runner.py) runs one fresh-context conversation on the trial's model session; it reads and extends
    the task's record through the `experiments` command (src/rollout/experiments_cli.py). The task's finished
    experiments are a root-owned copy at /var/lib/msl-lab/archive (the dispatcher's snapshot of
    runs/<run>/records/<task> taken when the trial started, mounted at ARCHIVE_MOUNT and copied there by
    root at install)."""

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        """Lab format v2 isolation (LAB_ISOLATE, default 1; docs/labsel/LAB_V2.md §5): the runner runs as the sandbox's
        root, and each experiment's terminals run as the task's agent user (LAB_EXP_USER = harbor's default user, e.g.
        `agent` in training tasks, root in the Lite tasks) inside a PID namespace of their own, so an experiment's
        `kill -9 -1` or `pkill python` cannot reach the runner or its siblings. LAB_ISOLATE=0: as before (the runner
        and every experiment run as the agent user)."""
        if os.environ.get("LAB_ISOLATE", "1") == "0":
            return await super().exec_as_agent(environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec)
        user = getattr(environment, "default_user", None)
        env = {**(env or {}), "LAB_EXP_USER": str(user if user is not None else "root")}
        return await self._exec(environment, command, user="root", env=env, cwd=cwd, timeout_sec=timeout_sec)

    async def install(self, environment) -> None:
        await super().install(environment)
        here = Path(__file__).resolve().parent
        await environment.upload_file(source_path=here / "lab_runner.py", target_path="/installed-agent/run_agent.py")
        for name in ("lab_template.md", "lab_workflow.md", "lab_workflow_noval.md", "original_workflow.md", "lab_selector.md"):  # the lab prompt (see lab_runner.lab_prompt)
            await environment.upload_file(source_path=here / "prompts" / name, target_path=f"/installed-agent/{name}")
        await environment.upload_file(source_path=here / "experiments_cli.py", target_path="/usr/local/bin/experiments")
        await environment.upload_file(source_path=here / "lab_validate_wrapper.sh", target_path="/tmp/msl-validate-wrapper")
        await environment.exec(command="chmod 755 /installed-agent/run_agent.py /usr/local/bin/experiments && chmod 644 /installed-agent/*.md && "
                               "mkdir -p /var/lib/msl-lab/store && chmod 1777 /var/lib/msl-lab /var/lib/msl-lab/store && "
                               # The task's finished experiments: the dispatcher bind-mounts its snapshot (on /groups) at
                               # ARCHIVE_MOUNT. Lustre refuses the pod's non-root users there whatever the modes (smoke
                               # 2026-12-12), so root copies it to a local, root-owned, world-readable archive.
                               f"if [ -d {ARCHIVE_MOUNT} ]; then mkdir -p /var/lib/msl-lab/archive && "
                               f"cp -a {ARCHIVE_MOUNT}/. /var/lib/msl-lab/archive/ && rm -f /var/lib/msl-lab/archive/.lock && "
                               "chown -R root:root /var/lib/msl-lab/archive && chmod -R a+rX,go-w /var/lib/msl-lab/archive; fi && "
                               # /workspace: create and enter, but not list, so siblings cannot find each other's
                               # random-named folders; root keeps full access for grading. LAB_LIST_WORKSPACE=1 turns it off.
                               + ("" if os.environ.get("LAB_LIST_WORKSPACE") == "1" else "chmod 1733 /workspace && ")
                               + (# LAB_VALIDATE=off: remove the validation oracle (command, root helper, sudo rule,
                                  # stub), as the Lite eval does; agents validate on their own split.
                                  "rm -f /usr/local/bin/validate /usr/local/bin/validate.orig /usr/local/bin/validate-root "
                                  "/workspace/validate.py /etc/sudoers.d/validate"
                                  if os.environ.get("LAB_VALIDATE", "on") == "off" else
                                  "if [ -x /usr/local/bin/validate ] && [ ! -e /usr/local/bin/validate.orig ]; then "
                                  "mv /usr/local/bin/validate /usr/local/bin/validate.orig; fi && "
                                  "install -m 755 /tmp/msl-validate-wrapper /usr/local/bin/validate"),
                               user="root")


class LiteOpenHandsSDK(CondensingOpenHandsSDK):
    """MLE-bench Lite, MLExpert protocol (scripts/port/eval_lite.sh): the single-agent condensing runner. Unless
    LITE_VALIDATE=1 (in the dispatcher's environment), the task image's validation oracle is removed before the agent
    starts (the `validate` command, its root helper and sudo rule, the /workspace/validate.py stub), so the agent must
    validate on its own split; the instruction (scripts/port/make_lite_tasks.py --validate off) does not mention it."""

    def runner_text(self) -> str:
        return lite_runner_source()

    async def install(self, environment) -> None:
        await super().install(environment)
        if os.environ.get("LITE_VALIDATE", "0") != "1":
            await environment.exec(command="rm -f /usr/local/bin/validate /usr/local/bin/validate-root "
                                   "/usr/local/bin/validate.orig /workspace/validate.py /etc/sudoers.d/validate",
                                   user="root")
