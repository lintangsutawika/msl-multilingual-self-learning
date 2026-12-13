"""Mixed GPU/CPU sandboxes (docs/labsel/DESIGN.md §8): task -> pool routing (selectors always CPU), per-pool caps, the
scheduler's GPU-task oversampling share, per-pool launch overrides (fleet, task dir, CPUs / RAM / threads), the
prompt's hardware text per pool (scripts/port/make_gpu_tasks.py + lab_runner.lab_prompt), and the GPU host's
shared-GPU units (harnessforge-labselgpu gpu.share_units)."""
import importlib, importlib.util, json, random, sys, types
from collections import Counter
from pathlib import Path

import pytest

from tests.labsel.test_runner_sel import lr  # noqa: F401  (fixture)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "port"))
import make_gpu_tasks  # noqa: E402

GPU_ENV = {"HPCSB_FLEET_SPEC_GPU": "/f/gpu.json", "DISPATCH_TASKS_DIR_GPU": "/t/gpu",
           "LAB_INFLIGHT_GPU": "8", "LAB_INFLIGHT_CPU": "12"}


@pytest.fixture
def dp(monkeypatch):
    monkeypatch.setenv("DISPATCH_LAB", "1"); monkeypatch.setenv("LAB_SELECTOR", "1")
    monkeypatch.setenv("DISPATCH_LAB_RECORD", "1"); monkeypatch.setenv("DISPATCH_LAB_SCHED", "1")
    sys.modules.pop("src.rollout.dispatch", None)
    m = importlib.import_module("src.rollout.dispatch")
    m.log = lambda msg: None
    return m


# --- routing and caps --------------------------------------------------------------------------------------------------
def test_routing(dp):
    p = dp.Pools(GPU_ENV, "/t/cpu", {"nlp": "r"})
    assert p.pool("nlp") == "gpu" and p.pool("titanic") == "cpu"
    assert p.pool("nlp", selector=True) == "cpu"                          # selectors always on the CPU pool
    assert p.task_dir("nlp") == Path("/t/gpu/nlp") and p.task_dir("titanic") == Path("/t/cpu/titanic")
    assert p.task_dir("nlp", selector=True) == Path("/t/cpu/nlp")
    # no GPU fleet: everything on the CPU pool, as before
    q = dp.Pools({}, "/t/cpu", {"nlp": "r"})
    assert q.pool("nlp") == "cpu" and q.task_dir("nlp") == Path("/t/cpu/nlp") and q.overrides("cpu") == {}


def test_load_tasks_skips_comments(dp, tmp_path):
    f = tmp_path / "g.json"; f.write_text(json.dumps({"_comment": "x", "a": "why", "b": "why"}))
    assert dp.Pools.load_tasks(f) == {"a": "why", "b": "why"}


def test_per_pool_caps(dp):
    p = dp.Pools(GPU_ENV, "/t/cpu", {"nlp": "r"})
    assert p.room("gpu", {"gpu": 7}) and not p.room("gpu", {"gpu": 8})
    assert p.room("cpu", {"gpu": 8, "cpu": 11}) and not p.room("cpu", {"cpu": 12})
    assert dp.Pools({"HPCSB_FLEET_SPEC_GPU": "/f"}, "/t", {}).room("gpu", {"gpu": 999})   # 0 = no own cap


def test_pick_skips_full_pool(dp):
    s = dp.LabScheduler(["g1", "g2", "c1", "c2"], inflight=16, per_task=4, quota=100, gap=0, rng=random.Random(0),
                        gpu_tasks={"g1", "g2"}, gpu_frac=0.5)
    full = lambda t: t not in {"g1", "g2"}                                # the GPU pool is at its cap
    picks = [s.pick({}, float(i), ok=full) for i in range(6)]
    assert set(picks) <= {"c1", "c2"} and None not in picks[:2]
    assert s.pick({"c1": 4, "c2": 4}, 99.0, ok=full) is None              # only GPU tasks have room: wait
    assert s.pick({"c1": 4, "c2": 4}, 100.0) in {"g1", "g2"}


def test_gpu_tasks_never_exceed_gpu_cap_in_loop(dp):
    """The dispatcher's launch step in miniature: pick with the pool predicate, launch, finish some, repeat."""
    tasks = [f"g{i}" for i in range(6)] + [f"c{i}" for i in range(20)]
    gpu = {t for t in tasks if t.startswith("g")}
    p = dp.Pools(GPU_ENV, "/t/cpu", {t: "r" for t in gpu})
    s = dp.LabScheduler(tasks, inflight=20, per_task=4, quota=8, gap=0, rng=random.Random(1), gpu_tasks=gpu, gpu_frac=0.4)
    rng, running, peak = random.Random(2), [], Counter()
    for step in range(400):
        while len(running) < 20:
            ri = Counter(p.pool(t) for t in running)
            t = s.pick(Counter(running), float(step), ok=lambda x: p.room(p.pool(x), ri))
            if t is None:
                break
            running.append(t)
        c = Counter(p.pool(t) for t in running)
        peak["gpu"] = max(peak["gpu"], c["gpu"]); peak["cpu"] = max(peak["cpu"], c["cpu"])
        assert c["gpu"] <= 8 and c["cpu"] <= 12
        for t in list(running):
            if rng.random() < 0.3:
                running.remove(t)
    assert peak["gpu"] == 8 and peak["cpu"] == 12                         # both pools are used up to their caps


# --- oversampling ------------------------------------------------------------------------------------------------------
def test_oversampling_share(dp):
    tasks = [f"g{i}" for i in range(5)] + [f"c{i}" for i in range(20)]   # natural GPU share 20%
    gpu = {t for t in tasks if t.startswith("g")}
    s = dp.LabScheduler(tasks, inflight=40, per_task=4, quota=3, gap=0, rng=random.Random(0), gpu_tasks=gpu, gpu_frac=0.4)
    assert s.n_active == 10 and s.gpu_target == 4
    shares = []
    for i in range(3000):
        s.pick({}, float(i))
        g, n = s.share()
        shares.append(g)
        assert n == 10
    assert set(shares) == {4}                                             # always 4 of 10 active tasks (40%)
    v = s.visits
    assert v[True] / (v[True] + v[False]) == pytest.approx(0.4, abs=0.02)
    # every task is still visited (rotation, revisits): GPU tasks ~ 2.7x as often per task as CPU tasks
    assert v[True] / 5 > 2 * v[False] / 20


def test_oversampling_fewer_gpu_tasks_than_target(dp):
    tasks = ["g0", "g1"] + [f"c{i}" for i in range(20)]
    s = dp.LabScheduler(tasks, inflight=40, per_task=4, quota=3, gap=0, rng=random.Random(0),
                        gpu_tasks={"g0", "g1"}, gpu_frac=0.4)
    for i in range(500):
        s.pick({}, float(i))
        g, n = s.share()
        assert g <= 2 and n == 10                                         # all GPU tasks active, CPU tasks fill up


def test_no_gpu_tasks_is_the_old_scheduler(dp):
    a = dp.LabScheduler(list("abcdefgh"), inflight=8, per_task=2, quota=3, gap=0, rng=random.Random(5))
    b = dp.LabScheduler(list("abcdefgh"), inflight=8, per_task=2, quota=3, gap=0, rng=random.Random(5),
                        gpu_tasks=set(), gpu_frac=0.4)
    assert [a.pick({}, float(i)) for i in range(200)] == [b.pick({}, float(i)) for i in range(200)]


# --- launch overrides per pool -----------------------------------------------------------------------------------------
def test_launch_overrides_per_pool(dp, tmp_path, monkeypatch):
    calls = []
    real = dp.subprocess.Popen

    def fake(cmd, **kw):
        if cmd[0] != "timeout":
            return real(cmd, **kw)
        calls.append((cmd, kw["env"]))
        return types.SimpleNamespace()
    monkeypatch.setattr(dp.subprocess, "Popen", fake)
    for k, v in {"LAB_CPUS": "2", "LAB_MEMORY_MB": "16384", "HPCSB_FLEET_SPEC": "/f/cpu.json"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("LAB_THREADS", raising=False)
    run = tmp_path / "run"
    for t in ("nlp", "titanic"):
        (run / "records" / t / "e1").mkdir(parents=True); (run / "records" / t / "e1" / "record.json").write_text("{}")
    cpu_dir, gpu_dir = tmp_path / "cpu", tmp_path / "gpu"
    for d in (cpu_dir, gpu_dir):
        for t in ("nlp", "titanic"):
            (d / t / "environment" / "public").mkdir(parents=True)
    env = {**GPU_ENV, "DISPATCH_TASKS_DIR_GPU": str(gpu_dir)}
    a = types.SimpleNamespace(run_dir=run, tasks_dir=str(cpu_dir), model="m", agent="x", max_iterations=10,
                              condenser_max_events=0, terminal_max_timeout=0, llm_timeout=0, agent_timeout_multiplier=0,
                              jobs_dir=run / "trials", trial_timeout=100, sock_dir=tmp_path,
                              pools=dp.Pools(env, str(cpu_dir), {"nlp": "r"}))
    ep = {"RELAY_URL": "http://r", "RELAY_SECRET": "s", "AGENT_URL": "http://a"}
    (tmp_path / "logs").mkdir()
    dp.launch("nlp", "nlp__1213101010x1", ep, a, tmp_path / "logs")
    dp.launch("titanic", "titanic__1213101010x2", ep, a, tmp_path / "logs")
    dp.launch("nlp", "nlp__1213101010sel1", ep, a, tmp_path / "logs", selector=True)
    (g_cmd, g_env), (c_cmd, c_env), (s_cmd, s_env) = calls

    def arg(cmd, flag):
        return cmd[cmd.index(flag) + 1]
    assert arg(g_cmd, "-p") == str(gpu_dir / "nlp") and g_env["HPCSB_FLEET_SPEC"] == "/f/gpu.json"
    assert arg(g_cmd, "--override-cpus") == "5" and arg(g_cmd, "--override-memory-mb") == "56320"
    assert {"LAB_CPUS=5", "LAB_MEMORY_MB=56320", "LAB_THREADS=5"} <= set(g_cmd)
    assert arg(c_cmd, "-p") == str(cpu_dir / "titanic") and c_env["HPCSB_FLEET_SPEC"] == "/f/cpu.json"
    assert arg(c_cmd, "--override-cpus") == "2" and arg(c_cmd, "--override-memory-mb") == "16384"
    assert "LAB_CPUS=2" in c_cmd and not any(x.startswith("LAB_THREADS=") for x in c_cmd)
    # a selector of a GPU task runs on the CPU pool, from the CPU tree
    assert arg(s_cmd, "-p") == str(cpu_dir / "nlp") and s_env["HPCSB_FLEET_SPEC"] == "/f/cpu.json"
    assert arg(s_cmd, "--override-cpus") == "2" and "LAB_MODE=selector" in s_cmd


# --- prompt hardware text per pool -------------------------------------------------------------------------------------
DOJO = """# Task

Classify tweets.

# Metric direction

Higher is better.

# Workflow

single agent workflow

# Rules
- Only `validate` may be used to get scores. Do not look for, read, or reconstruct the answers.
- Compute: 4 CPUs, 16 GB RAM, no GPU, 2 hours in total.
- Keep iterating until your score stops improving, then make sure `/workspace/predictions.csv` holds your best model's
  predictions for the full test set.
"""


def test_prompt_hardware_per_pool(lr, monkeypatch):
    m, lab, tmp = lr
    monkeypatch.setenv("LAB_CPUS", "2"); monkeypatch.setenv("LAB_MEMORY_MB", "16384")
    p = m.lab_prompt(DOJO, Path("/workspace/e"), 3600)
    assert "- Compute: 2 CPUs, 16 GB RAM, no GPU, about 60 minutes for this experiment." in p
    gpu_instr = make_gpu_tasks.render_instruction(DOJO, share=4, cpus=5, memory_gb=55)
    monkeypatch.setenv("LAB_CPUS", "5"); monkeypatch.setenv("LAB_MEMORY_MB", "56320")
    p = m.lab_prompt(gpu_instr, Path("/workspace/e"), 3600)
    assert ("- Compute: 5 CPUs, 55 GB RAM and one NVIDIA H200 GPU (141 GB) shared with up to 3 other experiments running "
            "at the same time on the SAME GPU: keep your GPU memory to about 1/4 of it (~35 GB) and your CPU use to "
            "n_jobs=5 (num_workers<=5). PyTorch / torchvision / torchaudio with CUDA are installed. about 60 minutes "
            "for this experiment.") in p
    assert "no GPU" not in p


def test_gpu_variant_files():
    df = "FROM python:3.12-slim\nRUN pip install x\nWORKDIR /workspace\nCOPY public/ /workspace/public/\n"
    out = make_gpu_tasks.render_dockerfile(df)
    assert out.index(make_gpu_tasks.TORCH_STEP) < out.index("WORKDIR /workspace")
    toml = "[environment]\ncpus = 4\nmemory_mb = 16384\nstorage_mb = 20480\n"
    assert make_gpu_tasks.render_toml(toml, 5, 55) == "[environment]\ncpus = 5\nmemory_mb = 56320\nstorage_mb = 20480\n"
    with pytest.raises(ValueError):
        make_gpu_tasks.render_instruction("# Rules\n- Compute: 2 GPUs\n", 4, 5, 55)


def test_gpu_task_list_is_valid():
    d = json.loads((REPO / "configs" / "labsel" / "gpu_tasks_dojo.json").read_text())
    tasks = {k: v for k, v in d.items() if not k.startswith("_")}
    assert len(tasks) >= 15 and all(isinstance(v, str) and len(v) > 20 for v in tasks.values())


# --- GPU host: shared-GPU units ----------------------------------------------------------------------------------------
HF_GPU = Path("/home/aci18914wh/hf-dev/train/harnessforge-labselgpu/src/harnessforge/sandboxhost/gpu.py")


@pytest.mark.skipif(not HF_GPU.is_file(), reason="harnessforge-labselgpu not on this machine")
def test_share_units():
    spec = importlib.util.spec_from_file_location("hf_gpu", HF_GPU)
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    gpus = [{"index": i, "uuid": f"GPU-{i}", "minor": i, "bus": f"b{i}", "numa": i // 4,
             "cpus": list(range(20 * i, 20 * i + 20))} for i in range(8)]
    u = g.share_units(gpus, 4)
    assert len(u) == 32 and [x["index"] for x in u[:8]] == list(range(8))      # round-robin over GPUs
    for i in range(8):
        mine = [x for x in u if x["index"] == i]
        assert len(mine) == 4 and {x["uuid"] for x in mine} == {f"GPU-{i}"}
        cpus = [c for x in mine for c in x["cpus"]]
        assert all(len(x["cpus"]) == 5 for x in mine) and sorted(cpus) == gpus[i]["cpus"]   # disjoint split
    assert len({x["slot"] for x in u}) == 32
    one = g.share_units(gpus, 1)
    assert [x["slot"] for x in one] == [str(i) for i in range(8)] and one[0]["cpus"] == gpus[0]["cpus"]
