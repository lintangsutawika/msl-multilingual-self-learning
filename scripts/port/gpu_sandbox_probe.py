"""Probe 2 (rt_HF): harnessforge-litegpu PodSingularityProvider(gpu=nv, shm_mb) + gpu.discover/HIDE_SCRIPT/pin."""
import asyncio, os, time, json
from platoon.sandbox.base import SandboxSpec
from harnessforge.evals.pods import PodSingularityProvider
from harnessforge.sandboxhost import gpu as G

IMG = "/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared/f74d0ad3d4fd6dd8.sif"

async def sh(sb, cmd, t=1800):
    t0 = time.time()
    r = await sb.exec(["/bin/bash", "-c", cmd], timeout_s=t)
    print(f"$ {cmd[:200]}  [{time.time()-t0:.1f}s rc={r.exit_code}]\n{(r.stdout or '')[-2500:]}{(r.stderr or '')[-1500:]}", flush=True)
    return r

async def main():
    gpus = G.discover(20)
    print(json.dumps(gpus))
    p = PodSingularityProvider(fakeroot=True, gpu="nv", allow_network_none=True, shm_mb=65536,
                               image_cache="/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/cache",
                               scratch_root=os.environ["HPC_SANDBOX_SCRATCH"])
    sbs = []
    for g in gpus[2:4]:
        spec = SandboxSpec(image=IMG, workdir="/workspace", env={"OMP_NUM_THREADS": "20", "HF_SANDBOX_GPU_UUID": g["uuid"]}, mounts=[], network="host",
                           memory_mb=225280, labels={"probe": "2"})
        sb = await p.start(spec)
        r = await sb.exec(["/bin/sh", "-c", G.HIDE_SCRIPT, "hide", str(g["minor"]), g["bus"]], cwd="/", timeout_s=60)
        print("hide", g["index"], r.exit_code, r.stdout, r.stderr, flush=True)
        pid = G.container_pid(sb)
        print("container pid", pid, "pinned", G.pin({"x": (pid, g["cpus"])}), flush=True)
        sbs.append((sb, g))
    try:
        sb, g = sbs[0]
        await sh(sb, "nvidia-smi -L; nvidia-smi --query-gpu=index,pci.bus_id,driver_version,memory.total --format=csv; ls /dev | grep nvidia; ls /proc/driver/nvidia/gpus; df -h /dev/shm; nproc; python3 -c 'import os;print(sorted(os.sched_getaffinity(0)))'")
        await sh(sb, "time pip install --no-cache-dir -q torch torchvision 2>&1 | grep -v notice | tail -3; python3 -c 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count(), torch.get_num_threads()); x=torch.randn(8192,8192,device=\"cuda\"); torch.cuda.synchronize(); import time; t=time.time(); [x@x for _ in range(50)]; torch.cuda.synchronize(); print(\"50 matmuls\", round(time.time()-t,3), torch.cuda.get_device_name(0), torch.cuda.mem_get_info())'")
        await sh(sb, "python3 - <<'PY'\nimport torch, torch.multiprocessing as mp\nfrom torch.utils.data import DataLoader, TensorDataset\nds=TensorDataset(torch.randn(20000,3,64,64))\nn=0\nfor b in DataLoader(ds,batch_size=256,num_workers=8): n+=1\nprint('dataloader ok', n)\nPY")
        await sh(sb, "sleep 8; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; (python3 -c 'import time,torch; x=torch.randn(1000,1000,device=\"cuda\"); time.sleep(20)' &) ; sleep 10; nvidia-smi --query-gpu=index,memory.used --format=csv; python3 -c 'import os;print(len(os.sched_getaffinity(0)))'")
        sb2, g2 = sbs[1]
        await sh(sb2, "nvidia-smi -L; nvidia-smi --query-gpu=index,pci.bus_id,memory.used --format=csv")
        # pinning of a process started after the hide (inherits the exec's affinity until the next pin pass)
        await sh(sb, "python3 -c 'import os;print(\"fresh exec affinity\", len(os.sched_getaffinity(0)))'; (sleep 30 &); sleep 1; grep Cpus_allowed_list /proc/[0-9]*/status | sort -u -t: -k3 | head")
        pid = G.container_pid(sb); print("repin changed", G.pin({"x": (pid, g["cpus"])}))
        await sh(sb, "grep -h Cpus_allowed_list /proc/[0-9]*/status | sort | uniq -c")
        # can root in the sandbox undo the hiding?
        await sh(sb, "umount /proc/driver/nvidia/gpus && ls /proc/driver/nvidia/gpus; nvidia-smi -L; mknod /dev/nvidia0 c 195 0 && echo MKNOD-OK || echo mknod-refused")
    finally:
        for sb, _ in sbs:
            await sb.stop()

asyncio.run(main())
