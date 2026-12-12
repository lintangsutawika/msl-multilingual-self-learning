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


class CondensingOpenHandsSDK(OpenHandsSDK):
    # Pin the in-sandbox openhands-sdk/-tools install (harbor installs the latest by default). 1.63.0 (2026-11-19)
    # imports litellm.llms.openai.chat.gpt_5_transformation, which the resolved litellm lacks, so every agent died
    # at import. All runs up to then used 1.62.0. Override with OPENHANDS_SDK_VERSION.
    def __init__(self, *args, version=None, **kwargs):
        super().__init__(*args, version=version or os.environ.get("OPENHANDS_SDK_VERSION", "1.62.0"), **kwargs)

    async def install(self, environment) -> None:
        await super().install(environment)
        local = self.logs_dir / "run_agent.py"
        local.write_text(runner_source())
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

    async def install(self, environment) -> None:
        await super().install(environment)
        here = Path(__file__).resolve().parent
        await environment.upload_file(source_path=here / "lab_runner.py", target_path="/installed-agent/run_agent.py")
        for name in ("lab_template.md", "lab_workflow.md", "lab_workflow_noval.md", "original_workflow.md"):  # the lab prompt (see lab_runner.lab_prompt)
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
