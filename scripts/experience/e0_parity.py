"""E0 gate (docs/agents/EXPERIENCE_AND_CREDIT.md §6): a finished run replayed through the experience service gives
datums byte-equal to today's frontend (SpoolWorkflow / TrialWorkflow) under the same advantages.

    python scripts/experience/e0_parity.py --preset accum1|c3plat1 --store DIR --out OUT.json [--polls ...] [--jobs N]

1. Ingest: every experiment and selector of the run into a fresh store, through the live paths (outcomes.lab_outcome =
   the Harbor plugin's decision; steps as the agent streams them). c3plat1 is first converted to the external agent's
   trial-dir trajectories (as tests/extagent/c3plat1_parity.py) and ingested from those (source trials).
2. At each poll (step, now): today's workflow claims every ready segment (SpoolWorkflow for accum1's spool,
   TrialWorkflow for c3plat1's trajectories; tinker datums), grouped by experiment with its advantage.
3. ExperienceWorkflow at policy version = step claims the same experiences (consumer poll<k>), converts them with
   platoon's converter and credits them with FixedCredit = those advantages, through GroupRolloutWorkflow's real group
   path; its rows must equal the reference datums of the experiment, byte for byte (JSON of every field).
Prints counts; exit 1 on any difference. Read only on the run (state in --store / a temp dir).
"""
import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
G = "/groups/gai51740/aci18914wh/msl"

PRESETS = {
    "accum1": {
        "run": f"{G}/runs/rollout-accum1", "source": "spool",
        # C1's polls (~/wbq/lab/platoon/parity/new_accum1.json): step@local time
        "polls": ["10@2026-12-12 13:46:50", "40@2026-12-12 17:00:41", "80@2026-12-13 04:30:42"],
        "env": dict(SPOOL_TASKS_DIR=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle-accum/tasks",
                    SCORE_KEYS_DIR=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle-accum/tasks",
                    METRIC_DIRECTIONS=f"{G}/base/metric_directions_dojo_v2.json", SPOOL_MAX_STALENESS="6",
                    SPOOL_LAB_MIN_PEERS="2", SPOOL_LAB_PEER_TIMEOUT="10800", SPOOL_LAB_FRONTIER_BONUS="0",
                    SPOOL_LAB_NOVAL_R="-0.1", LAB_VALIDATE="on", SPOOL_LAB_REWARD_SPLIT="val",
                    SPOOL_LAB_AUTO_SUBMIT_R_FACTOR="1.0", SPOOL_LAB_WINDOW="4", SPOOL_LAB_ALPHA="0",
                    SPOOL_REWARD_BACKFILL="verifier", SPOOL_VERSION_SHIFT="0"),
    },
    "c3plat1": {
        "run": f"{G}/runs/rollout-c3plat1", "source": "trials", "polls": None,
        "env": dict(SPOOL_TASKS_DIR=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle/tasks",
                    SCORE_KEYS_DIR=f"{G}/data/mle-dojo-harbor-tasks-v2-nokaggle/tasks",
                    METRIC_DIRECTIONS=f"{G}/base/metric_directions_dojo_v2.json", SPOOL_MAX_STALENESS="4",
                    SPOOL_LAB_MIN_PEERS="2", SPOOL_LAB_PEER_TIMEOUT="10800", LAB_VALIDATE="on",
                    SPOOL_LAB_REWARD_SPLIT="val", SPOOL_LAB_ALPHA="0.5", SPOOL_LAB_FRONTIER_REF="topk",
                    SPOOL_LAB_FRONTIER_K="5", SPOOL_LAB_NORMALIZE="1", SPOOL_LAB_SELECTOR="1", SPOOL_SEL_WEIGHT="1",
                    SPOOL_SEL_NONOM_A="-0.1", SPOOL_MAX_TOKENS="131072", SPOOL_VERSION_SHIFT="-1"),
    },
}


def convert_c3plat1(run: Path, tmp: Path) -> Path:
    """The spool as external-agent trial dirs (tests/extagent/c3plat1_parity.py's conversion)."""
    from src.lab_credit.spool import read_calls
    from src.lab_credit.trials import to_trajectory

    conv = tmp / "trials"
    for f in sorted((run / "spool").glob("*.jsonl")):
        trial = f.stem
        src_dirs = sorted(p for p in (run / "trials" / trial).glob("*") if p.is_dir())
        dst = conv / trial / (src_dirs[0].name if src_dirs else "x")
        (dst / "agent" / "trajectories").mkdir(parents=True, exist_ok=True)
        if src_dirs:
            s = src_dirs[0]
            for name in ("result.json", "verifier", "infra_failure.json"):
                if (s / name).exists():
                    os.symlink(s / name, dst / name)
            for name in ("trajectory.json", "selection.json"):
                if (s / "agent" / name).exists():
                    os.symlink(s / "agent" / name, dst / "agent" / name)
        tag = "selector" if "sel" in trial.split("__")[-1] else "exp"
        (dst / "agent" / "trajectories" / f"{tag}.json").write_text(
            json.dumps(to_trajectory(read_calls(f), trial, tag)))
    for d in (run / "trials").iterdir():
        if d.is_dir() and not (conv / d.name).exists():
            os.symlink(d, conv / d.name)
    return conv


def lab_env(preset: dict, run: Path, tmp: Path, trials: Path | None) -> dict:
    env = dict(SPOOL_DIR=str(run / "spool"), SPOOL_TRIALS_DIR=str(trials or run / "trials"),
               SPOOL_RECORDS_DIR=str(run / "records"), SPOOL_LAB_INDEX_DIR=str(run / "lab_index"),
               SPOOL_SEL_DIR=str(run / "selections"), SPOOL_STATE=f"{tmp}/consumed.json",
               SPOOL_LAB_FIXED=f"{tmp}/fixed.json", SPOOL_SEG_INDEX=f"{tmp}/seg_index.jsonl",
               SPOOL_SOURCE=preset["source"], SPOOL_LOSS_NORM="platoon", **preset["env"])
    return env


def make_lab(env: dict, tag: str, tmp: Path):
    from src.lab_credit import LabConfig, LabCredit

    e = dict(env, SPOOL_STATE=f"{tmp}/{tag}/consumed.json", SPOOL_LAB_FIXED=f"{tmp}/{tag}/fixed.json",
             SPOOL_SEG_INDEX=f"{tmp}/{tag}/seg_index.jsonl")
    (tmp / tag).mkdir(parents=True, exist_ok=True)
    return LabCredit(LabConfig.from_env(e), log=lambda m: None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--polls", default="")
    ap.add_argument("--skip-ingest", action="store_true")
    a = ap.parse_args()
    for k in list(os.environ):
        if k.startswith(("SPOOL_", "LAB_")):
            del os.environ[k]
    preset = PRESETS[a.preset]
    run = Path(preset["run"])
    tmp = Path(tempfile.mkdtemp(prefix="e0_", dir=os.environ.get("TMPDIR") or "/tmp"))
    trials = convert_c3plat1(run, tmp) if a.preset == "c3plat1" else None
    env = lab_env(preset, run, tmp, trials)

    from platoon.train.config_defs import WorkflowConfig
    from src.credit.fixed import FixedCredit
    from src.experience.client import LocalClient
    from src.experience.ingest import ingest_run
    from src.experience.store import Store
    from src.experience.workflow import ExperienceWorkflow
    from src.platoon_spool.workflow import SpoolWorkflow, TrialWorkflow, datum_to_dict

    store = Store(a.store)
    shift = int(env["SPOOL_VERSION_SHIFT"])
    ms = int(env["SPOOL_MAX_STALENESS"])
    run_id = f"e0-{a.preset}"
    if not store.db.execute("SELECT 1 FROM runs WHERE run=?", (run_id,)).fetchone():
        store.create_run(run_id, {"version_shift": shift, "max_staleness": ms, "ready_policy": "lab_peers",
                                  "clock": "client", "ready_options": {
                                      "window": int(env.get("SPOOL_LAB_WINDOW") or ms), "min_peers": 2,
                                      "peer_timeout": 10800}})
    client = LocalClient(store, run_id)
    report = {"preset": a.preset, "run": str(run), "polls": [], "diffs": []}
    t0 = time.time()
    if not a.skip_ingest:
        # every outcome (peers); steps of the experiments a poll claims (accum1's spool is 200 GB), below
        report["ingest"] = ingest_run(client, make_lab(env, "ingest", tmp), log=lambda m: print(m, flush=True),
                                      steps=a.preset != "accum1")
    report["ingest_s"] = round(time.time() - t0)
    st = store.db.execute("SELECT COUNT(*), SUM(n_steps), SUM(payload_end) FROM experiences WHERE run=?",
                          (run_id,)).fetchone()
    report["store"] = {"experiences": st[0], "steps": st[1], "payload_bytes": st[2]}
    print(f"store: {report['store']}", flush=True)

    if preset["polls"] is None:  # c3plat1: c3plat1_parity's polls, relative to the spool's last write
        mt = max(f.stat().st_mtime for f in (run / "spool").glob("*.jsonl"))
        polls = [(0, mt + 60), (3, mt + 60), (8, mt + 3600 * 6), (20, mt + 3600 * 24)]
    else:
        polls = [(int(p.split("@")[0]), datetime.strptime(p.split("@")[1], "%Y-%m-%d %H:%M:%S").timestamp())
                 for p in (a.polls.split(",") if a.polls else preset["polls"])]
    cfg = WorkflowConfig(group_size=1, filter_zero_advantage_datums=False)
    max_tokens = int(env.get("SPOOL_MAX_TOKENS") or 262144)
    for k, (step, now) in enumerate(polls):
        t1 = time.time()
        lab = make_lab(env, f"poll{k}", tmp)
        Ref = TrialWorkflow if preset["source"] == "trials" else SpoolWorkflow
        ref = Ref(lab=lab, persist=False, datum_form="tinker")
        ref.version = step
        os.environ["SPOOL_NOW"] = str(now)
        by_exp: dict[str, dict] = {}
        n_ref = 0
        while (got := ref.claim_datum()) is not None:
            seg, adv, datum = got
            trial = lab.seg_trial[seg[0]["id"]]
            e = by_exp.setdefault(trial, {"adv": adv, "rows": []})
            if e["adv"] != adv:
                report["diffs"].append(f"poll {k}: {trial} has two advantages")
            e["rows"].append(json.dumps(datum_to_dict(datum), sort_keys=True))
            n_ref += 1
        wf = ExperienceWorkflow(rollout_fn=None, get_task_fn=None, config=cfg,
                                model_info=SimpleNamespace(llm=SimpleNamespace(version=step)), log_path=None,
                                client=client, consumer=f"poll{k}", version_shift=shift, max_staleness=ms,
                                critic_only_steps=0, max_tokens=max_tokens, heartbeat=False)
        wf.version, wf.stale_filter, wf._released = step, "datum", True
        wf.entry_credit = {None: FixedCredit(options={"advantages": {x: e["adv"] for x, e in by_exp.items()}})}
        missing = [x for x in by_exp if not store.db.execute("SELECT 1 FROM experiences WHERE run=? AND exp=?",
                                                             (run_id, x)).fetchone()]
        if missing:
            report["diffs"].append(f"poll {k}: {len(missing)} experiments not in the store, e.g. {missing[:3]}")
        exps = [x for x in by_exp if x not in missing]
        from src.experience.ingest import ingest_steps
        ilab = make_lab(env, "ingest", tmp)
        n_steps = sum(ingest_steps(client, ilab, x) for x in exps)
        print(f"poll {k}: {n_steps} steps ingested for {len(exps)} experiments ({time.time() - t1:.0f}s)", flush=True)
        wf._queue.extend(client.take(f"poll{k}", exps=exps, policy_version=step, now=now))
        n_new = n_eq = 0
        for _ in exps:
            out = asyncio.run(wf.arun_episode({"task_id": "draw"}))
            rows = [json.dumps(datum_to_dict(d), sort_keys=True) for d in out]
            key = wf.last_exp
            n_new += len(rows)
            want = by_exp[key]["rows"]
            if rows == want:
                n_eq += len(rows)
            else:
                report["diffs"].append(f"poll {k}: {key}: {len(rows)} rows vs {len(want)}"
                                       + ("" if len(rows) != len(want) else " (contents differ)"))
        report["polls"].append({"step": step, "now": now, "experiments": len(by_exp), "ref_datums": n_ref,
                                "new_datums": n_new, "equal": n_eq, "secs": round(time.time() - t1)})
        print(f"poll {k} step {step}: {len(by_exp)} experiments, {n_ref} reference datums, {n_new} new, {n_eq} "
              f"byte-equal ({time.time() - t1:.0f}s)", flush=True)
    report["result"] = "PASS" if not report["diffs"] and all(p["equal"] == p["ref_datums"] == p["new_datums"]
                                                             for p in report["polls"]) else "FAIL"
    print("RESULT:", report["result"], len(report["diffs"]), "differences")
    for d in report["diffs"][:20]:
        print("  ", d)
    Path(a.out).write_text(json.dumps(report, indent=1))
    store.close()
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if report["result"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
