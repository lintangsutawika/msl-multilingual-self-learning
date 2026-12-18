"""Offline parity of the lab_accum trainer paths on a finished rollout run (read only; C1 of the platoon port).

    python parity_spool.py --repo R --run RUNDIR --out OUT.json --polls STEP@ISO[,...] [--config accum1|labsel]
        [--new] [--datums tinker|dict|none] [--seg-index FILE] [--batch 128]

Replays the trainer's polls in ONE process: at each poll (SPOOL_NOW = ISO local time, trainer step STEP) it takes the
ready list of src.trainer.spool_rollout at --repo, forms the batch as generate_rollout does (oldest 128, MILES Samples
through _to_sample with a stub Sample class, episode ids as rollout_id), then consumes it and freezes its advantages.
Recorded per poll: the ready list (trial, first call id, calls, tokens, advantage), the stale segments of the scanned
experiments (from the scan's facts), the batch's Samples (token / loss-mask / logprob digests, reward), the log lines.

--new (the lab_credit refactor): rewards from the verifier's function (SPOOL_REWARD_BACKFILL=verifier: accum1 was
graded before the verifier wrote rewards), and with --datums the SpoolWorkflow's claims of the same step are built as
platoon datums and checked token for token against the Samples (claims = batch, same order and advantages; datum =
Sample shifted by one, mask / logprobs / advantages on the model's tokens; checkpoint_version = min weight_version + 1);
the plain-list form is checked against platoon's datum too.

State (consumed, fixed advantages, own scores, scan index) goes to a temp dir, never the run dir. Scores only are
printed (no answers, no keys).
"""
import argparse, contextlib, enum, hashlib, importlib, io, json, os, shutil, struct, sys, tempfile, time, types
from datetime import datetime
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--polls", required=True)
ap.add_argument("--config", default="accum1", choices=["accum1", "labsel"])
ap.add_argument("--new", action="store_true")
ap.add_argument("--datums", default="none", choices=["tinker", "dict", "none"])
ap.add_argument("--seg-index", default="")
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--tasks", default="/groups/gai51740/aci18914wh/msl/data/mle-dojo-harbor-tasks-v2-nokaggle-accum/tasks")
ap.add_argument("--directions", default="/groups/gai51740/aci18914wh/msl/base/metric_directions_dojo_v2.json")
ap.add_argument("--saturated", default="/groups/gai51740/aci18914wh/msl/base/saturated_tasks_dojo_accum.json")
a = ap.parse_args()

G = "/groups/gai51740/aci18914wh/msl"
run = Path(a.run)
tmp = Path(tempfile.mkdtemp(prefix="parity_"))
env = dict(SPOOL_DIR=str(run / "spool"), SPOOL_TRIALS_DIR=str(run / "trials"), SPOOL_REWARD="lab_accum",
           SPOOL_STATE=f"{tmp}/consumed.json", SPOOL_OWN_SCORES=f"{tmp}/own_scores.json", SPOOL_TASKS_DIR=a.tasks,
           SCORE_KEYS_DIR=a.tasks, METRIC_DIRECTIONS=a.directions, SPOOL_SATURATED=f"@{a.saturated}", SPOOL_LAB_FIXED=f"{tmp}/fixed.json",
           SPOOL_SEG_INDEX=f"{tmp}/seg_index.jsonl", SPOOL_MAX_STALENESS="6", SPOOL_LAB_MIN_PEERS="2",
           SPOOL_LAB_PEER_TIMEOUT="10800", SPOOL_LAB_FRONTIER_BONUS="0", SPOOL_LAB_NOVAL_R="-0.1", LAB_VALIDATE="on",
           SPOOL_LAB_REWARD_SPLIT="val", SPOOL_LAB_ADV_CENTER="none", SPOOL_LAB_NOVELTY_LAMBDA="0",
           SPOOL_LAB_AUTO_SUBMIT_R_FACTOR="1.0")
if a.config == "accum1":   # as run (scripts/port/run_accum.sh, 2026-12-12)
    env.update(SPOOL_LAB_WINDOW="4", SPOOL_LAB_ALPHA="0")
else:                       # labsel / accum2 settings (scripts/port/run_labsel.sh)
    env.update(SPOOL_LAB_WINDOW="", SPOOL_LAB_ALPHA="0.5", SPOOL_LAB_FRONTIER_REF="topk", SPOOL_LAB_FRONTIER_K="5",
               SPOOL_LAB_NORMALIZE="1", SPOOL_LAB_SELECTOR="1", SPOOL_SEL_WEIGHT="1", SPOOL_SEL_NONOM_A="-0.1")
if a.new:
    env["SPOOL_REWARD_BACKFILL"] = "verifier"
for k in list(os.environ):
    if k.startswith(("SPOOL_", "LAB_")):
        del os.environ[k]
os.environ.update(env)
if a.seg_index:
    shutil.copy(a.seg_index, env["SPOOL_SEG_INDEX"])


# MILES Sample stub (spool_rollout._to_sample imports miles.utils.types.Sample)
class Sample:
    class Status(enum.Enum):
        COMPLETED = "completed"
        TRUNCATED = "truncated"

    def __init__(self, **kw):
        self.__dict__.update(kw)


for name in ("miles", "miles.utils"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["miles.utils.types"] = types.ModuleType("miles.utils.types")
sys.modules["miles.utils.types"].Sample = Sample

sys.path.insert(0, a.repo)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    sr = importlib.import_module("src.trainer.spool_rollout")
wf = None
if a.new and a.datums != "none":
    from src.platoon_spool import workflow as W
    wf = W.SpoolWorkflow(lab=sr.LC, persist=False, datum_form="dict" if a.datums == "dict" else "tinker")


def sha(x) -> str:
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()[:20]


def f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def stale_rows(step: int, consumed: set) -> int:
    """Unconsumed, aligned, short-enough segments of the scanned experiments that staleness drops at this step."""
    n = 0
    for _, (key, meta) in list(sr._SEG_META.items()):
        for sid, ok, n_tok, v_min in (meta or {}).get("segs", []):
            if sid in consumed or not ok or n_tok > 262144 or v_min is None:
                continue
            if step - v_min > 6:
                n += 1
    return n


def check_datum(d: dict, s, adv: float, step: int) -> list[str]:
    """Datum (plain lists) vs MILES Sample: differences, as messages (empty = equal)."""
    err = []
    toks = s.tokens
    p0 = len(toks) - s.response_length
    mask = [0] * p0 + list(s.loss_mask)
    lps = [0.0] * p0 + list(s.rollout_log_probs)
    li = d["loss_fn_inputs"]
    if d["model_input"] != toks[:-1]:
        err.append("model_input")
    if li["target_tokens"] != toks[1:]:
        err.append("target_tokens")
    if li["mask"] != [float(x) for x in mask[1:]]:
        err.append("mask")
    want_lp = [f32(x) for x in lps[1:]] if a.datums == "tinker" else lps[1:]
    if li["logprobs"] != want_lp:
        err.append("logprobs")
    want_adv = [(f32(adv) if a.datums == "tinker" else adv) if m else 0.0 for m in mask[1:]]
    if li["advantages"] != want_adv:
        err.append("advantages")
    if s.reward != adv:
        err.append("reward")
    vs = [v for v in s.metadata["weight_versions"] if v is not None]
    cv = li["checkpoint_version"][0]
    if vs and cv != min(vs) + 1:
        err.append(f"checkpoint_version {cv} vs min version {min(vs)}")
    if vs and (step + 1) - cv > 6:
        err.append("stale datum")
    return err


consumed: set[str] = set()
res = {"repo": a.repo, "new": a.new, "config": a.config, "datums": a.datums, "polls": []}
print(f"repo {a.repo} new={a.new} config {a.config} datums {a.datums}; run {run}; tmp {tmp}", flush=True)
for i, spec in enumerate(a.polls.split(",")):
    if not spec.strip():
        continue
    step_s, iso = spec.split("@")
    step, now = int(step_s), datetime.fromisoformat(iso.strip()).timestamp()
    os.environ["SPOOL_NOW"] = str(now)
    t0 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ready = sr._lab_accum_eligible(consumed, step)
    rec = {"step": step, "now": iso, "n_ready": len(ready),
           "ready": [[sr._ACCUM_SEG_TRIAL.get(s[0]["id"]), s[0]["id"], len(s), sr._seq_len(s), repr(x)] for s, x in ready],
           "stale": stale_rows(step, consumed), "lines": [l for l in buf.getvalue().splitlines() if "accum " in l]}
    batch = sr._select(ready, a.batch, int(a.batch * sr.MAX_FINAL_FRAC))
    if batch is None:
        rec["batch"] = None
    else:
        episode_ids: dict = {}
        samples = [sr._to_sample(seg, r, episode_ids.setdefault(sr._EPISODE_OF.get(seg[0]["id"], seg[0]["id"]),
                                                                len(episode_ids)), j)
                   for j, (seg, r) in enumerate(batch)]
        rec["batch"] = [[sr._ACCUM_SEG_TRIAL.get(seg[0]["id"]), seg[0]["id"], sha(s.tokens), len(s.tokens),
                         sha(s.loss_mask), sum(s.loss_mask), sha([repr(x) for x in s.rollout_log_probs]),
                         s.response_length, repr(s.reward), s.rollout_id, s.status.value]
                        for (seg, _), s in zip(batch, samples)]
        if wf is not None:
            wf.queue.consumed = set(consumed)
            wf.queue.step = None
            wf.publish_model_binding(None, step + 1)
            errs, dig, n_tok = [], [], 0
            with contextlib.redirect_stdout(io.StringIO()):
                claims = [wf.claim_datum() for _ in range(len(batch))]
            for (seg, adv), s, c in zip(batch, samples, claims):
                if c is None or c[0][0]["id"] != seg[0]["id"] or c[1] != adv:
                    errs.append(f"claim {seg[0]['id']}: {None if c is None else (c[0][0]['id'], c[1])} vs {adv}")
                    continue
                d = W.datum_to_dict(c[2]) if a.datums == "tinker" else c[2]
                e = check_datum(d, s, adv, step)
                if a.datums == "tinker":  # the plain-list form is platoon's datum too
                    dd = W.segment_datum_dict(seg, adv, W.segment_version(seg, sr.LAB_CFG, step + 1))
                    li, lj = d["loss_fn_inputs"], dd["loss_fn_inputs"]
                    if d["model_input"] != dd["model_input"] or any(
                            li[k] != ([f32(x) for x in lj[k]] if k in ("logprobs", "advantages") else lj[k])
                            for k in lj):
                        e.append("dict form != platoon datum")
                    if set(li) != set(lj):
                        e.append(f"extra loss_fn_inputs {sorted(set(li) - set(lj))}")
                if e:
                    errs.append(f"{seg[0]['id']}: {e}")
                n_tok += len(d["model_input"])
                li = d["loss_fn_inputs"]
                dig.append([seg[0]["id"], sha(d["model_input"]), sha(li["target_tokens"]), sha(li["mask"]),
                            sha(li["logprobs"]), repr(li["advantages"][li["mask"].index(1.0)] if 1.0 in li["mask"] else 0.0),
                            li["checkpoint_version"][0]])
            rec["datums"] = {"n": len(dig), "tokens": n_tok, "errors": errs[:20], "n_errors": len(errs),
                             "digest": dig, "max_staleness": max(step + 1 - x[6] for x in dig) if dig else None}
        consumed.update(seg[0]["id"] for seg, _ in batch)
        with contextlib.redirect_stdout(io.StringIO()):
            sr.accum_fix_consumed(batch)
    rec["secs"] = round(time.time() - t0, 1)
    res["polls"].append(rec)
    dn = rec.get("datums") or {}
    print(f"poll {i} step {step} now {iso}: {rec['secs']}s ready {len(ready)} stale {rec['stale']} batch "
          f"{'none' if rec['batch'] is None else len(rec['batch'])}"
          + (f" datums {dn.get('n')} ({dn.get('tokens')} tokens) errors {dn.get('n_errors')} max staleness "
             f"{dn.get('max_staleness')}" if dn else ""), flush=True)
res["fixed"] = {k: repr(v[0]) for k, v in sorted(sr._ACCUM_FIXED.items())}
# the old trainer's saturated tasks (seed list + those it found online): ranked against own runs, not the leaderboard
res["saturated"] = dict((getattr(sr, "_OWN", None) or {}).get("saturated", {})) if not a.new else {}
res["consumed"] = sorted(consumed)
json.dump(res, open(a.out, "w"))
print(f"done: {len(res['polls'])} polls, {len(res['fixed'])} frozen advantages, {len(consumed)} consumed; {a.out}",
      flush=True)
