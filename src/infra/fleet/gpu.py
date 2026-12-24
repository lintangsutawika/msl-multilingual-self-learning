"""GPU sandboxes for a sandbox host on a GPU node: one GPU (and a fixed NUMA-local CPU set) per sandbox.

Enabled by the fleet spec (nothing changes without it):

    "provider_options": {..., "gpu": "nv", "shm_mb": 65536},
    "gpu_pinning": {"cpus_per_sandbox": 20}          # optional "gpus": [0, 1, ...] (nvidia-smi indices; default all)
                                                     # optional "sandboxes_per_gpu": k (default 1, see below)

- **Shared GPUs (`sandboxes_per_gpu` = k > 1).** Every GPU gets k * cpus_per_sandbox NUMA-local CPUs, split into k
  disjoint sets of cpus_per_sandbox; each (GPU, CPU set) pair is one sandbox unit (`share_units`), so the host has up
  to k x GPUs slots. The k sandboxes of a GPU all get its UUID (nvidia-container-cli binds the same device into each;
  CUDA's default compute mode lets several processes share a GPU, as several processes of one sandbox do) and see it
  as device 0. Nothing caps a sandbox's GPU memory: the tenants are told their share (~1/k). New sandboxes go to the
  GPU with the fewest sandboxes.

- **--nv for pod services.** hpc-sandbox passes `gpu="nv"` only to plain instances; a pod's service is a
  `singularity exec` of its own (`SingularityService._runtime_command`), which never gets `--nv`. `enable` swaps
  the inner provider's service class for `GpuSingularityService`, which adds `--nv`, creates the bind targets of
  the NVIDIA tools in the (writable) rootfs and sets NVIDIA_VISIBLE_DEVICES for Singularity from the sandbox's
  `HF_SANDBOX_GPU_UUID` (ABCI's GPU nodes run `use nvidia-container-cli = yes`: with --containall, nvidia-container-cli
  binds exactly the GPUs NVIDIA_VISIBLE_DEVICES names, its /dev/nvidiaN and /proc/driver/nvidia/gpus entry, and
  none when it is unset; it needs --writable in a user namespace, which services have).
- **One GPU per sandbox.** The host owns `slots` = its GPUs. A start takes a free GPU (its UUID goes into the
  sandbox env); right after the container is up, `HIDE_SCRIPT` runs in it as root to check that its own
  /dev/nvidiaN is there and to remove any other GPU it can see (the legacy, non-nvccli --nv binds them all: it unmounts
  and deletes the other /dev/nvidiaN, which a user namespace cannot mknod back, and masks their
  /proc/driver/nvidia/gpus entries). nvidia-smi and CUDA see exactly one device (index 0); CUDA_VISIBLE_DEVICES is
  left unset. A sandbox whose check fails is stopped (the start fails, the client retries elsewhere).
- **CPUs.** Each GPU gets a fixed set of `cpus_per_sandbox` logical CPUs on its own NUMA node (whole cores with
  their hyperthread siblings). Rootless pods have no cgroups, so the host re-pins every thread in the sandbox's PID
  namespace to that set every `PIN_EVERY_S` seconds (children inherit it; `nproc`, OpenMP, torch and loky follow
  the affinity mask; os.cpu_count() still reports the node).
- **/dev/shm.** `shm_mb` (provider option, src.infra.fleet.pods) sizes the service's /dev/shm (hpc-sandbox's
  default is Docker's 64 MB, too small for PyTorch DataLoader workers).
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger("msl.fleet.gpu")

PIN_EVERY_S = 5.0
#: NVIDIA tools Singularity's --nv binds into the container (nvbin in its nvliblist.conf); a --writable rootfs
#: needs the targets to exist
NV_TOOLS = ("nvidia-smi", "nvidia-debugdump", "nvidia-persistenced", "nvidia-cuda-mps-control",
            "nvidia-cuda-mps-server")

HIDE_SCRIPT = r"""
set -u
keep_minor="$1"; keep_bus="$2"
for d in /dev/nvidia[0-9]*; do
  [ -e "$d" ] || continue
  n="${d#/dev/nvidia}"
  [ "$n" = "$keep_minor" ] && continue
  umount "$d" 2>/dev/null; rm -f "$d" || exit 3
done
[ -e "/dev/nvidia$keep_minor" ] || { echo "no /dev/nvidia$keep_minor in the container" >&2; exit 4; }
P=/proc/driver/nvidia/gpus
if [ -d "$P/$keep_bus" ] && [ "$(ls "$P" | wc -l)" -gt 1 ]; then
  mkdir -p /run/hf-gpu/keep && mount --bind "$P/$keep_bus" /run/hf-gpu/keep \
    && mount -t tmpfs -o mode=555 hf-gpu "$P" && mkdir "$P/$keep_bus" && mount --bind /run/hf-gpu/keep "$P/$keep_bus" \
    && umount /run/hf-gpu/keep || { echo "could not mask $P" >&2; exit 5; }
fi
ls /dev | grep '^nvidia' | tr '\n' ' '; echo; ls "$P"
"""


def _service_class():
    from hpc_sandbox.singularity import SingularityService, make_mount_point

    class GpuSingularityService(SingularityService):
        """A pod service started with `singularity exec --nv`."""

        def _prepare_service_rootfs(self) -> None:
            super()._prepare_service_rootfs()
            rootfs = self._session.rootfs
            for tool in NV_TOOLS:
                if not (rootfs / "usr/bin" / tool).exists():
                    make_mount_point(rootfs, f"/usr/bin/{tool}", directory=False)

        def _runtime_environment(self) -> dict[str, str]:
            env = super()._runtime_environment()
            env["NVIDIA_VISIBLE_DEVICES"] = self.spec.env.get("HF_SANDBOX_GPU_UUID") or "all"
            env.setdefault("NVIDIA_DRIVER_CAPABILITIES", "compute,utility")
            return env

        def _runtime_command(self, argv: list[str]) -> list[str]:
            cmd = super()._runtime_command(argv)
            i = cmd.index("exec")
            return [*cmd[:i + 1], "--nv", *cmd[i + 1:]]

    return GpuSingularityService


def enable(provider: Any) -> None:
    """Give a (PodSingularityProvider's) inner hpc-sandbox provider GPU pod services."""
    inner = getattr(provider, "inner", None)
    if inner is None or type(inner).__name__ != "SingularityProvider":
        raise ValueError(f"GPU pod services need the singularity runtime, not {type(inner).__name__}")
    inner.service_type = _service_class()


# ---------------------------------------------------------------------------------------------------------- topology
def _read(path: str | Path) -> str:
    return Path(path).read_text().strip()


def _cpu_list(text: str) -> list[int]:
    out: list[int] = []
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def discover(cpus_per_sandbox: int = 20, gpus: list[int] | None = None) -> list[dict[str, Any]]:
    """This node's GPUs (nvidia-smi order) with their device minor, PCI bus id, NUMA node and a CPU set each."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id,uuid", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True, timeout=60).stdout
    allowed = os.sched_getaffinity(0)
    rows = []
    for line in out.strip().splitlines():
        idx, bus, uuid = (x.strip() for x in line.split(","))
        if gpus is not None and int(idx) not in gpus:
            continue
        # nvidia-smi: 00000000:0A:00.0; /proc and /sys: 0000:0a:00.0
        dom, rest = bus.split(":", 1)
        pbus = f"{dom[-4:]}:{rest}".lower()
        info = _read(f"/proc/driver/nvidia/gpus/{pbus}/information")
        minor = int(re.search(r"Device Minor:\s*(\d+)", info).group(1))
        try:
            numa = int(_read(f"/sys/bus/pci/devices/{pbus}/numa_node"))
        except (OSError, ValueError):
            numa = -1
        rows.append({"index": int(idx), "bus": pbus, "minor": minor, "numa": max(numa, 0), "uuid": uuid})
    # whole cores (thread siblings together), grouped by NUMA node, in CPU order
    cores: dict[int, list[list[int]]] = {}
    seen: set[int] = set()
    for cpu in sorted(allowed):
        if cpu in seen:
            continue
        sib = [c for c in _cpu_list(_read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"))
               if c in allowed]
        seen.update(sib)
        node = next((int(p.name[4:]) for p in Path(f"/sys/devices/system/cpu/cpu{cpu}").glob("node[0-9]*")), 0)
        cores.setdefault(node, []).append(sib)
    nodes = sorted(cores)
    for g in rows:
        node = g["numa"] if g["numa"] in cores else nodes[0]
        cpus: list[int] = []
        while len(cpus) < cpus_per_sandbox:
            pool = cores[node] or next((cores[n] for n in nodes if cores[n]), None)
            if not pool:
                raise RuntimeError(f"not enough CPUs for {len(rows)} GPU sandboxes x {cpus_per_sandbox}")
            cpus += pool.pop(0)
        g["cpus"] = sorted(cpus[:cpus_per_sandbox])
    return rows


def share_units(gpus: list[dict[str, Any]], per_gpu: int = 1) -> list[dict[str, Any]]:
    """Sandbox units for `sandboxes_per_gpu` = per_gpu: each GPU (from `discover`, with its CPU set) becomes per_gpu
    units that share the GPU (same uuid/minor/bus) and split its CPU set into equal disjoint parts. A unit's "slot"
    names it ("<gpu index>" when per_gpu == 1, as before, else "<gpu index>.<k>"). Units are ordered round-robin over
    the GPUs (unit k of every GPU before unit k+1), so the first free unit spreads sandboxes over the GPUs."""
    per_gpu = max(1, int(per_gpu))
    out: list[dict[str, Any]] = []
    for k in range(per_gpu):
        for g in gpus:
            n = len(g["cpus"]) // per_gpu
            if n < 1:
                raise RuntimeError(f"GPU {g['index']}: {len(g['cpus'])} CPUs cannot be split {per_gpu} ways")
            out.append({**g, "cpus": g["cpus"][k * n:(k + 1) * n],
                        "slot": str(g["index"]) if per_gpu == 1 else f"{g['index']}.{k}"})
    return out


# ---------------------------------------------------------------------------------------------------------- pinning
def container_pid(sandbox: Any) -> int | None:
    """The PID (host view) of the sandbox's container process: PodSandbox -> hpc-sandbox PodService."""
    inner = getattr(sandbox, "_inner", None)
    for obj in (inner, sandbox):
        pid = getattr(obj, "_container", None) or getattr(obj, "_instance_pid", None)
        if pid:
            return int(pid)
    return None


def pin(pid_ns_of: dict[str, tuple[int, list[int]]]) -> int:
    """Set the CPU affinity of every thread in each sandbox's PID namespace. `pid_ns_of`: {sandbox id: (container
    pid, cpus)}. Returns how many threads were changed."""
    targets: dict[str, set[int]] = {}
    for sid, (pid, cpus) in pid_ns_of.items():
        try:
            targets[os.readlink(f"/proc/{pid}/ns/pid")] = set(cpus)
        except OSError:
            continue
    if not targets:
        return 0
    changed = 0
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            want = targets.get(os.readlink(f"/proc/{entry.name}/ns/pid"))
        except OSError:
            continue
        if want is None:
            continue
        try:
            tids = os.listdir(f"/proc/{entry.name}/task")
        except OSError:
            continue
        for tid in tids:
            try:
                if os.sched_getaffinity(int(tid)) != want:
                    os.sched_setaffinity(int(tid), want)
                    changed += 1
            except OSError:
                pass
    return changed
