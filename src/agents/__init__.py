"""MSL agents that run on the host and drive the sandbox through Harbor's environment (docs/agents/EXTERNAL_LAB_AGENT.md).

    lab_openhands_agent.LabAgent   the lab (experiments, selector, watchdog) as an external Harbor agent
    bridge                         thread -> asyncio bridge for environment.exec, with latency stats
    remote_tmux                    OpenHands' terminal (TerminalExecutor / TerminalSession / TmuxPanePool) on a tmux
                                   server in the sandbox (libtmux routed through environment.exec)
    remote_file_editor             OpenHands' FileEditor run in the sandbox as a one-shot helper
    capture                        CapturingLLM: exact prompt / response ids, logprobs, weight version per call
    atif                           per-conversation ATIF trajectories + the lab's root trajectory
    record_store                   the training-only lab record across visits (flock, append at experiment end)
    sandbox/                       helpers uploaded into the sandbox (lab_sandbox.py, oh_file_editor.py)

The installed agents (src/rollout/openhands_agent.py: LabOpenHandsSDK & co.) are unchanged and stay the default.
"""
