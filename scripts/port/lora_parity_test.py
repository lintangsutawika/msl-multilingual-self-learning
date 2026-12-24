"""Stage (b) of LoRA lending (docs/port/lora-lending.md): the miles-tinker LoRA backend's gap and one step on a fixed
batch of recorded 35B calls (scripts/port/lora_parity_client.py), on its own LoRA lend pool. Run in an rt_HC job from
the repo root (it qsubs a pool node and the backend: 2 rt_HF):

    PARITY_SPOOL=<spool dir> <py> scripts/port/lora_parity_test.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path.cwd()
OUT = Path(os.environ.get("PARITY_OUT", "/groups/gai51740/aci18914wh/msl/lora-lend/stage-b"))
SPOOL = os.environ.get("PARITY_SPOOL", "/groups/gai51740/aci18914wh/msl/runs/labeval-q36-base/spool")
RUN = "msl-backend-lora-b"
CTRL_PY = os.environ.get("POOL_PYTHON", "/home/aci18914wh/hf-dev/remote-sandboxes/venv/bin/python")
PLATOON_PY = os.environ.get("PLATOON_PY", "/home/aci18914wh/hf-dev/train/platoon-msl-venv/bin/python")
MILES_SRC = os.environ.get("MILES_TINKER_SRC", "/home/aci18914wh/hf-dev/train/miles-tinker-msl-lora")
sys.path[:0] = [str(REPO / "src/pool"), str(REPO)]
import msl_lend  # noqa: E402
import msl_pool as mp  # noqa: E402


def log(*a):
    print(f"[lora-b {time.strftime('%H:%M:%S')}]", *a, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads((REPO / "configs/pool/msl-pool-q36-lend.json").read_text())
    spec["pool_id"] = "msl-pool-q36lendb"          # its own pool: stage (c) may hold msl-pool-q36lend
    spec_path = OUT / "pool.json"
    spec_path.write_text(json.dumps(spec, indent=1))
    cfg = mp.read_spec(spec_path)
    env_pool = {**os.environ, "POOL_SPEC": str(spec_path), "POOL_PYTHON": CTRL_PY}
    trainer = OUT / "trainer-run"
    result = OUT / "parity-backend.json"
    result.unlink(missing_ok=True)
    job = None
    try:
        r = subprocess.run(["bash", "scripts/port/pool.sh", "start"], env=env_pool, capture_output=True, text=True)
        log(f"pool start rc={r.returncode}")
        assert r.returncode == 0, r.stderr[-2000:]
        rec = msl_lend.lend(cfg, [0], to=RUN, run_dir=trainer, spec_path=str(spec_path), drain_timeout=300)
        log(f"lent {len(rec['engines'])} engines")
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(("PBS_", "CUDA_", "NVIDIA_", "OMPI_")) and k not in ("RTYPE", "TMPDIR")}
        env = {**clean, "ROLLOUT_JSON": str(trainer / "rollout.json"), "TRAINER_DIR": str(trainer),
               "BACKEND_RUN_ID": RUN, "POOL_SPEC": str(spec_path), "MSL_REPO": str(REPO),
               "MILES_TINKER_SRC": MILES_SRC, "WALLTIME": "02:00:00", "KL_COEF": "0", "EXPORT": "0",
               "SPOOL_LOSS_NORM": "experiment", "SPOOL_VERSION_SHIFT": "-1",
               "FRONTEND_CMD": f"{PLATOON_PY} scripts/port/lora_parity_client.py --run-dir {trainer}/backend "
                               f"--spool {SPOOL} --out {result} --fresh-sample {os.environ.get('PARITY_FRESH', '0')}"}
        r = subprocess.run(["qsub", "-N", "msllora-b-backend", "-j", "oe", "-o", str(OUT / "backend.OU"), "-P",
                            "gai51740", "-q", "R9920261300", "-V", "-v", "RTYPE=rt_HF", "-l", "select=1", "-l",
                            "walltime=02:00:00", "scripts/port/backend.pbs"], env=env, capture_output=True,
                           text=True, cwd=REPO)
        job = r.stdout.strip()
        assert r.returncode == 0 and job, r.stderr
        log(f"backend job {job}")
        t0 = time.time()
        while "job_state = F" not in subprocess.run(["qstat", "-xf", job], capture_output=True, text=True).stdout:
            if time.time() - t0 > 7000:
                raise SystemExit("backend job did not end in time")
            time.sleep(20)
        log(f"backend job ended after {time.time() - t0:.0f}s; result: "
            f"{result.read_text()[:3000] if result.exists() else 'none'}")
        rj = json.loads((trainer / "rollout.json").read_text())
        log(f"rollout.json {rj.get('status')} base_reloaded={rj.get('base_reloaded')}")
    finally:
        if job:
            subprocess.run(["qdel", job], capture_output=True)
        try:
            if mp.pool_dir(cfg).pool().get("lent"):
                msl_lend.unlend(cfg, to=RUN, run_dir=trainer)
        except Exception as e:
            log(f"final unlend: {e}")
        r = subprocess.run(["bash", "scripts/port/pool.sh", "stop"], env=env_pool, capture_output=True, text=True)
        log(f"pool stop rc={r.returncode}")


if __name__ == "__main__":
    main()
