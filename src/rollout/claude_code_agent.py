"""Claude Code as the MLE-bench Lite agent (scripts/port/eval_lite_cc.sh), on the MSL SGLang pool.

    harbor run -a src.rollout.claude_code_agent:LiteClaudeCode -m litellm_proxy/<served model> \\
        --ae LLM_BASE_URL=http://llm:<port>/sessions/<trial>/v1 --ae LLM_API_KEY=<relay secret> ...

Harbor's stock claude-code agent (harbor.agents.installed.claude_code.ClaudeCode) installs Claude Code with its
bootstrap installer and runs ONE `claude --print`; this subclass keeps its post-run trajectory conversion (the
session files under <agent logs>/sessions -> trajectory.json) and replaces install and run:

  install  Node.js (official tarball, NODE_VERSION) + `npm install -g @anthropic-ai/claude-code@CC_VERSION` into
           /opt/msl-cc, outside the agent's Python and PATH; the task image's validate oracle is removed unless
           LITE_VALIDATE=1 (as LiteOpenHandsSDK).
  run      src/rollout/cc_runner.py in the sandbox: `claude -p` with stream-json output, bypassed permissions,
           --max-turns = steps left, resumed with a time/steps-left note when it ends early (LITE_AUTO_CONTINUE),
           killed at the wall-clock budget. The model: ANTHROPIC_BASE_URL = the trial's forwarder session (the
           forwarder translates Anthropic Messages <-> chat completions, src/relay/anthropic_shim.py).

Knobs (dispatcher env, passed with DISPATCH_AGENT_ENV): CC_VERSION (default 2.1.332, npm "stable" on 2026-12-13),
NODE_VERSION (22.24.0), CC_EGRESS_GUARD (1 = log / refuse the claude process tree's outbound hosts), CC_DEBUG (1 =
--debug-file logs), CC_API_TIMEOUT_S (1800), CC_DISALLOWED_TOOLS (WebSearch), CC_EXTRA_ARGS, MAX_GEN_TOKENS (Claude
Code's max output tokens; the forwarder caps at the same value), plus LITE_AUTO_CONTINUE, LITE_AGENT_SECONDS,
LITE_MAX_CONTINUES, LITE_MIN_REMAINING_S, MAX_ITERATIONS, TERMINAL_MAX_TIMEOUT (as the OpenHands Lite agent).
"""
import json
import os
import shlex
from pathlib import Path

from harbor.agents.installed.claude_code import ClaudeCode

HERE = Path(__file__).resolve().parent
CC_VERSION = "2.1.332"
NODE_VERSION = "22.24.0"
PREFIX = "/opt/msl-cc"


def install_command(cc_version: str, node_version: str) -> str:
    node = f"node-v{node_version}-linux-x64"
    return (
        "set -euo pipefail; "
        f"if [ ! -x {PREFIX}/npm/bin/claude ] || ! {PREFIX}/npm/bin/claude --version 2>/dev/null | grep -q {shlex.quote(cc_version)}; then "
        f"mkdir -p {PREFIX} && cd {PREFIX} && rm -rf node npm && "
        f"curl -fsSL --retry 5 --retry-delay 5 https://nodejs.org/dist/v{node_version}/{node}.tar.gz -o node.tgz && "
        f"tar -xzf node.tgz && mv {node} node && rm -f node.tgz && "
        f"PATH={PREFIX}/node/bin:$PATH npm install -g --prefix {PREFIX}/npm --no-audit --no-fund --loglevel=error "
        f"@anthropic-ai/claude-code@{cc_version}; fi; "
        f"{PREFIX}/npm/bin/claude --version"
    )


class LiteClaudeCode(ClaudeCode):
    def __init__(self, *args, version=None, **kwargs):
        super().__init__(*args, version=version or os.environ.get("CC_VERSION", CC_VERSION), **kwargs)

    @property
    def model_connection(self):
        # The model is reached through the forwarder session URL in the agent env (LLM_BASE_URL / LLM_API_KEY), not
        # through harbor's Anthropic connection resolution (which would look for Anthropic keys).
        from harbor.agents.model_connection import ResolvedModelConnection

        return ResolvedModelConnection()

    def get_version_command(self) -> str | None:
        return f"{PREFIX}/npm/bin/claude --version"

    async def install(self, environment) -> None:
        cmd = install_command(self._version or CC_VERSION, os.environ.get("NODE_VERSION", NODE_VERSION))
        res = await environment.exec(command=cmd, user="root")
        (self.logs_dir / "setup").mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "setup" / "cc_install.txt").write_text(
            f"rc={res.return_code}\n--- stdout\n{res.stdout or ''}\n--- stderr\n{res.stderr or ''}\n")
        if res.return_code != 0:
            raise RuntimeError(f"Claude Code install failed (rc {res.return_code}): {(res.stderr or res.stdout or '')[-800:]}")
        await environment.upload_file(source_path=HERE / "cc_runner.py", target_path="/installed-agent/cc_runner.py")
        await environment.exec(command="chmod 755 /installed-agent/cc_runner.py", user="root")
        if os.environ.get("LITE_VALIDATE", "0") != "1":
            await environment.exec(command="rm -f /usr/local/bin/validate /usr/local/bin/validate-root "
                                   "/usr/local/bin/validate.orig /workspace/validate.py /etc/sudoers.d/validate",
                                   user="root")

    async def run(self, instruction: str, environment, context) -> None:
        local = self.logs_dir / "instruction.md"
        local.write_text(self.render_instruction(instruction))
        await environment.upload_file(source_path=local, target_path="/installed-agent/instruction.md")
        res = await environment.exec(
            command="mkdir -p /logs/agent && python3 /installed-agent/cc_runner.py /installed-agent/instruction.md "
                    "> /logs/agent/cc_runner.txt 2>&1",
            user="root")
        if res.return_code != 0:
            raise RuntimeError(f"cc_runner exited {res.return_code}; see agent/cc_runner.txt")

    def populate_context_post_run(self, context) -> None:
        try:
            super().populate_context_post_run(context)
        except Exception as e:  # noqa: BLE001 - the trajectory is a convenience; the transcript is the record
            self.logger.debug(f"trajectory conversion failed: {e}")
        f = self.logs_dir / "steps.json"
        if f.is_file():
            try:
                s = json.loads(f.read_text())
                md = dict(getattr(context, "metadata", None) or {})
                md.update(n_steps=s.get("steps"), n_tool_calls=s.get("tool_calls"), n_continues=s.get("continues"),
                          cc_segments=s.get("segments"))
                context.metadata = md
            except Exception as e:  # noqa: BLE001
                self.logger.debug(f"steps.json: {e}")
