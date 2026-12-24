"""python -m src.serve: the CLI of the production launch sequence (see src/serve/__init__.py, src/serve/stages.py).
Environment: the launch's switches and paths (NAME, POOL_SPEC, RUN_CONFIG, TRAINER_KIND, ...; src/serve/config.py)."""
from __future__ import annotations

import argparse
import json
import sys
import time

from src.serve import config as C
from src.serve import stages as S
from src.serve.ops import Ops

COMPONENTS_UP = (*S.ORDER, "all")
COMPONENTS_DOWN = (*S.DOWN_ORDER, "all")


def log(msg: str) -> None:
    print(f"[serve {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def describe(L: C.Launch) -> list[str]:
    o = L.origin
    lines = [f"launch dry-run: NAME={L.name} (runs {L.rollout_run}, {L.trainer_run})",
             f"  TRAINER_KIND={L.trainer_kind} ({o['TRAINER_KIND']}; alias TRAINER_BACKEND)",
             f"  DISPATCH_AGENT_KIND={L.agent_kind} ({o['DISPATCH_AGENT_KIND']})",
             f"  EXPERIENCE={int(L.experience)} ({o['EXPERIENCE']})",
             f"  CAPTURE={L.capture} ({o['CAPTURE']})",
             f"  POOL_SPEC={L.pool_spec}",
             f"  HPCSB_FLEET_SPEC={L.fleet_spec}" + (f" HPCSB_FLEET_SPEC_GPU={L.fleet_spec_gpu}" if L.fleet_spec_gpu else ""),
             f"  LORA={C.lora_reason(L)}"]
    if L.trainer_kind == "platoon":
        lines.append(f"  trainer job: {L.get('BACKEND_SCRIPT', 'scripts/port/backend.pbs')} (Trainer: miles-tinker "
                     f"engine + platoon algorithm) on lent nodes {L.get('LEND_NODES', 'all')} -> {L.backend_run_id}; "
                     "no weight watcher")
    else:
        lines.append("  trainer job: scripts/trainer.sh (MILES); weight watcher LATEST -> pool")
    if L.experience:
        lines.append(f"  RUN_CONFIG={L.run_config}")
        lines.append(f"  trainer algorithm: src.experience.frontend (ExperienceWorkflow) on the experience service "
                     f"(store {L.exp_store})")
        if L.run_config:
            try:
                from src.experience import runconfig as RC

                c = RC.load(L.run_config)
                t, opt = c["trainer"], c["credit"]["options"]
                lines.append(f"  credit: {c['credit']['estimator']} ({RC.estimator_ref(c)})")
                d = c["dispatch"]
                lab = RC.lab_settings(L.env)
                lines.append(f"  groups: group_size {d['group_size']} ({RC.visits_per_group(c, L.env)} visits x "
                             f"{RC.visit_parallel(c, L.env)}), ready {RC.group_options(c) or 'per experience (lab_peers)'}")
                lines.append(f"  lab: preset {lab.get('LAB_PRESET')}, experiments {lab.get('LAB_EXP_MAX_SECONDS')}s / "
                             f"{lab.get('LAB_EXP_MAX_ITER')} steps, {lab.get('LAB_THREADS')} threads; a visit's budget "
                             f"{lab.get('LAB_TOTAL_SECONDS') or 41400}s / {lab.get('LAB_TOTAL_STEPS') or 3000} steps")
                lines.append(f"  trainer: steps {t['steps']}, batch_groups {t['batch_groups']}, lr {t['lr']}, "
                             f"kl_coef {t['kl_coef']}, max_staleness {t['max_staleness']}, loss_norm {t['loss_norm']}, "
                             f"version_shift {t['version_shift']}, max_tokens {t['max_tokens']}, "
                             f"min_ready {RC.min_ready(c)}")
                lines.append("  credit options: " + ", ".join(f"{k} {opt[k]}" for k in (
                    "alpha", "frontier_ref", "frontier_k", "normalize", "reward_split", "selector") if k in opt))
            except Exception as e:  # noqa: BLE001 - shown, and check() refuses a missing file
                lines.append(f"  run config: {e}")
    elif L.trainer_kind == "platoon":
        lines.append(f"  trainer algorithm: src.platoon_spool.frontend (SpoolWorkflow, deprecated) on the spool; "
                     f"SPOOL_LOSS_NORM={L.get('SPOOL_LOSS_NORM', 'experiment')} "
                     f"SPOOL_VERSION_SHIFT={L.get('SPOOL_VERSION_SHIFT', '-1')}")
    return lines + S.plan_lines(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.serve", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("up")
    u.add_argument("component", choices=COMPONENTS_UP)
    u.add_argument("--dry-run", action="store_true", help="print the resolved settings and the staged plan; no jobs")
    u.add_argument("--restart", action="store_true", help="trainer / dispatch: replace a dead (trainer) or live "
                                                          "(dispatch) job")
    u.add_argument("--user", default="main", help="dispatch: another user (own rollout dir + experience run)")
    u.add_argument("--wait", action="store_true", help="dispatch: wait until the client serves")
    u.add_argument("--wait-ready", action="store_true", help="train: block until the threshold is met")
    d = sub.add_parser("down")
    d.add_argument("component", choices=COMPONENTS_DOWN)
    d.add_argument("--services", action="store_true", help="also the durable / shared ones: service, pool, fleet")
    d.add_argument("--drain", action="store_true", help="dispatch: no new trials; wait for the running ones")
    d.add_argument("--user", default=None)
    s = sub.add_parser("status")
    s.add_argument("--json", action="store_true")
    sub.add_parser("_autostop")
    a = ap.parse_args(argv)
    try:
        L = C.resolve()
    except C.ConfigError as e:
        log(str(e))
        return 2
    if a.cmd == "up" and a.dry_run:
        print("\n".join(describe(L)), flush=True)
        try:
            C.check(L)
        except C.ConfigError as e:
            log(str(e))
            print("dry-run: REFUSED")
            return 1
        print("dry-run: OK")
        return 0
    x = S.Ctx(L, Ops(log), log)
    try:
        if not (a.cmd == "up" and a.component in ("inference", "all")):
            x.adopt()
        if a.cmd == "up":
            fn = {"inference": S.up_inference, "experience": S.up_experience, "all": S.up_all}.get(a.component)
            if fn:
                fn(x)
            elif a.component == "trainer":
                S.up_trainer(x, restart=a.restart)
            elif a.component == "train":
                S.up_train(x, wait_ready=a.wait_ready)
            else:
                S.up_dispatch(x, user=a.user, restart=a.restart, wait=a.wait)
            log(f"up {a.component}: done (stages passed: {', '.join(k for k in S.ORDER if k in x.st.stages)})")
        elif a.cmd == "down":
            c = a.component
            if c == "all":
                S.down_all(x, services=a.services, drain=a.drain)
            elif c == "dispatch":
                S.down_dispatch(x, user=a.user, drain=a.drain)
            elif c == "algorithm":
                S.down_algorithm(x)
            elif c == "trainer":
                S.down_algorithm(x)
                S.down_trainer(x)
            elif c == "experience":
                S.down_experience(x, services=a.services)
            else:
                S.down_inference(x, services=a.services)
        elif a.cmd == "status":
            out = S.status(x)
            if a.json:
                print(json.dumps(out, indent=1, default=str))
            else:
                for k, v in out.items():
                    print(f"{k}: {json.dumps(v, default=str)}")
        else:
            S.autostop(x)
    except (C.ConfigError, S.StageError) as e:
        log(f"FAILED: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
