"""Harbor probe agent for sandbox debugging (no LLM): uploads the task's solution dir as the oracle does, then records
ids, mounts and permissions as root and as the task's agent user into <trial>/agent/probe.txt. Prints no file contents.

    harbor run -p TASK -a scripts.opcd.probe_agent:ProbeAgent -e src.sandbox.hpc_sandbox_env:HpcSandboxEnvironment
"""
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trial.paths import EnvironmentPaths

CMDS = [
    "id", "umask", "ls -ld / /work /logs /logs/agent /logs/verifier /solution /tmp",
    "ls -la /solution | head", "ls -la /work | head", "stat -c '%a %U %n' /solution/solve.sh",
    "grep -E ' / | /solution| /work| /tmp' /proc/mounts | head", "getent passwd 65534",
    "test -x /solution/solve.sh && echo exec-ok || echo exec-NO", "sh -c 'echo hi > /work/.probe && echo write-work-ok'",
]


class ProbeAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "probe"

    def version(self) -> str:
        return "1"

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        paths = EnvironmentPaths.for_os(environment.os)
        out = []
        try:
            await environment.upload_dir(source_dir=self._task_dir() / "solution", target_dir=str(paths.solution_dir))
        except Exception as exc:  # noqa: BLE001
            out.append(f"upload failed: {exc}")
        for user in ("root", None):
            for c in CMDS:
                r = await environment.exec(command=c, user=user) if user else await environment.exec(command=c)
                out.append(f"[{user or 'default'}] $ {c}\n{(r.stdout or '')[-800:]}{(r.stderr or '')[-400:]}rc={r.return_code}")
        (self.logs_dir / "probe.txt").write_text("\n".join(out))

    def _task_dir(self):
        import os
        from pathlib import Path
        return Path(os.environ["PROBE_TASK"])
