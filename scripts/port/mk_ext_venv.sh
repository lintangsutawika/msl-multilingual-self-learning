#!/bin/bash
# The external lab agent's host venv (docs/agents/EXTERNAL_LAB_AGENT.md §11): harbor 0.22.0 at the MSL pin + the
# OpenHands SDK / tools 1.62.0 (as the in-sandbox installs) + the litellm they need (>=1.104.3,<1.106; the MSL venv
# keeps 1.99.0 for the installed agents and the running jobs: never upgrade it). Run as a CPU job:
#   qsub -q R9920261300 -P gai51740 -v RTYPE=rt_HC -l select=1 -l walltime=01:00:00 scripts/port/mk_ext_venv.sh
# Built 2026-12-19: harbor 0.22.0 (c178c20), openhands-sdk/tools 1.62.0, litellm 1.105.7, libtmux 0.70.0, pydantic
# 2.14.4 (~/msl-ext-venv). The dispatcher uses it only with DISPATCH_AGENT_KIND=external (MSL_EXT_VENV).
# The MSL venv's hand-edited harbor files (trial.py config scrub, installed openhands_sdk{,_runner}.py, mini_swe_agent.py,
# singularity.py) are NOT applied here: the external agent uses none of them (no secret in --ak, own LLM / trajectories).
set -euxo pipefail
V=${MSL_EXT_VENV:-$HOME/msl-ext-venv}
OLD=$HOME/msl-multilingual-self-learning/.venv/lib/python3.13/site-packages
export PATH=$HOME/.local/bin:$PATH
[ -x $V/bin/python ] || uv venv --python 3.13 $V
P=$V/bin/python
uv pip install --python $P \
  "harbor[modal] @ git+https://github.com/harbor-framework/harbor.git@c178c20710c362ef806c5d5d18852f95b21ca34b" \
  "openhands-sdk==1.62.0" "litellm>=1.104.3,<1.106" authlib \
  httpx aiohttp websockets pytest pytest-asyncio pyyaml numpy \
  "libtmux>=0.62.0" "tree-sitter>=0.25" "tree-sitter-bash>=0.25" "binaryornot>=0.6.0" cachetools "func-timeout>=4.3.5" \
  "psutil>=7.2.2"
# tools without their heavy optional deps (browser-use, tom-swe): terminal / file_editor / task_tracker only
uv pip install --python $P --no-deps "openhands-tools==1.62.0"
SP=$($P -c 'import site; print(site.getsitepackages()[0])')
cp -a $OLD/hpc_sandbox $OLD/hpc_sandbox-0.6.0.dist-info $SP/   # no index source; as in the MSL venv
$P -c 'import openhands.tools.terminal, openhands.tools.file_editor, openhands.tools.task_tracker, harbor.agents.base'
# compute nodes have no tmux: the tests (tests/extagent) use a copy of the login node's (copy it from a login node):
#   mkdir -p $V/tmux/lib $V/tmux/bin && cp /usr/bin/tmux $V/tmux/ && cp -L /lib64/libevent_core-2.1.so.7 /lib64/libtinfo.so.6 $V/tmux/lib/
#   + $V/tmux/bin/tmux = a wrapper setting LD_LIBRARY_PATH
