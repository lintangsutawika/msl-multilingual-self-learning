"""LabCredit: the lab_accum credit layer over a rollout run's files (docs/accum/DESIGN.md §3, docs/labsel/DESIGN.md).

Inputs (all written by the rollout side; read only here):
  <spool>/<trial>.jsonl                      the forwarder's calls (segments: spool.py)
  lab_index/<trial>.json                     the experiment's snapshot size t(e)
  trials/<trial>/*/agent/trajectory.json     the experiment's record ("store") and snapshot ("archive")
  trials/<trial>/*/verifier/grade.json       the task verifier's grades and REWARDS per split ("experiments")
  records/<task>/private.json                archived records' test scores and verifier rewards
  selections/<trial>.json                    a selector's candidates and nominee (SPOOL_LAB_SELECTOR=1)
State it keeps (trainer side): the frozen advantages (accum_fixed.json), the spool scan index.

eligible(consumed, step) -> [(segment, advantage)] oldest first: every not-yet-consumed, aligned, short enough and
fresh enough segment of every experiment (and selector) whose advantage is decided. fix(batch) freezes the
advantage of every experiment with a segment in a batch that was trained. No miles / platoon imports: the MILES
adapter (src/trainer/spool_rollout.py) and platoon's SpoolWorkflow (src/platoon_spool/workflow.py) both build on it.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from . import credit as C
from .config import LabConfig
from .rewards import BackfillRewards, VerifierRewards, has_rewards
from .spool import SpoolScan, segments, aligned, seq_len, min_version
from src.rollout.accum_verifier.grade_experiments import to_score

_EXCLUDE_DEFAULT = ("probe-", "test-")


class LabCredit:
    def __init__(self, cfg: LabConfig, log=None, stats: dict | None = None, episode_of: dict | None = None,
                 source: str | None = None):
        self.cfg = cfg
        self.log = log or (lambda msg: print(f"[spool_rollout] {msg}", flush=True))
        self.directions = self._load_directions()
        self.rewards = (BackfillRewards(cfg.tasks_dir, self.directions, cfg.noval_r) if cfg.backfill
                        else VerifierRewards())
        # SPOOL_SOURCE / source: "spool" (the forwarder's spool) or "trials" (the external lab agent's trajectories in
        # the trial dirs, src/lab_credit/trials.py: same facts and segments; records' rewards joined from grade.json)
        self.source = source or cfg.source
        self.seg_cap = cfg.max_tokens if cfg.seg_cap_split else None  # SPOOL_SEG_CAP_SPLIT (spool.segments)
        if self.source == "trials":
            from .trials import TrialScan
            self.scan = TrialScan(cfg.trials_dir, cfg.seg_index, self.seg_ok, log=self.log, cap=self.seg_cap)
        else:
            self.scan = SpoolScan(cfg.spool_dir, cfg.seg_index, self.seg_ok, log=self.log, cap=self.seg_cap)
        # Per-episode stats for the batch metrics (episode = experiment / selector: its first call id), shared with
        # the adapter's own (legacy) modes when it passes its dicts.
        self.stats: dict[str, dict] = {} if stats is None else stats
        self.episode_of: dict[str, str] = {} if episode_of is None else episode_of  # segment first id -> episode
        self.seg_trial: dict[str, str] = {}      # segment first id -> trial
        self.raw: dict[str, dict] = {}            # finished trial -> facts (never change once finished)
        self.inputs: dict[str, dict] = {}         # finished trial -> its unshaped facts (lab, grade, private): PeerSource
        self.sel_raw: dict[str, dict] = {}
        self.logged: dict[str, str] = {}
        self.cases: dict[str, int] = {}
        self.n_auto = 0
        self._infra_logged: set[str] = set()
        self._keys: dict[str, bytes | None] = {}
        try:  # trial -> (advantage, case, peers) once its first segment was trained; persisted across restarts
            self.fixed: dict[str, tuple] = {k: tuple(v) for k, v in json.loads(cfg.fixed_file.read_text()).items()}
        except Exception:
            self.fixed = {}

    # --- run files ---------------------------------------------------------------------------------------------
    def _load_directions(self) -> dict:
        p = self.cfg.directions_file
        return json.load(open(p)) if p and os.path.exists(p) else {}

    def wanted(self, trial: str) -> bool:
        c = self.cfg
        if c.exclude_tasks and trial.split("__")[0] in c.exclude_tasks:
            return False
        if c.include:
            return any(trial.startswith(p) for p in c.include)
        return not trial.startswith(_EXCLUDE_DEFAULT) and trial != "_untagged"

    def competition(self, trial: str) -> str:
        name = trial.split("__")[0]
        for p in self.cfg.include + list(_EXCLUDE_DEFAULT):
            if name.startswith(p):
                name = name[len(p):]
        return name

    def grade(self, trial: str) -> dict | None:
        """The verifier's grade.json, or None until harbor's result.json (written just after it) exists."""
        for g in (self.cfg.trials_dir / trial).glob("*/verifier/grade.json"):
            if not (g.parent.parent / "result.json").exists():
                return None
            try:
                return json.loads(g.read_text())
            except Exception:
                return None  # being written
        return None

    def private(self, comp: str, required: bool = False) -> dict | None:
        """Archived records' test scores and verifier rewards: records/<task>/private.json (the dispatcher's merge), or
        with source "trials" the join record.trial -> that trial's verifier/grade.json (no private.json; §6 of
        docs/agents/EXTERNAL_LAB_AGENT.md). required: None instead of {} when there is none."""
        if self.source == "trials":
            from .trials import private_from_trials
            return private_from_trials(self.cfg.trials_dir, self.cfg.records_dir / comp)
        try:
            return json.loads((self.cfg.records_dir / comp / "private.json").read_text())
        except Exception:
            return None if required else {}

    def infra_failed(self, trial: str) -> bool:
        """The trial's sandbox was lost (src/sandbox/hpc_sandbox_env.py writes infra_failure.json): never trained."""
        d = self.cfg.trials_dir / trial
        if any(d.glob("*/infra_failure.json")) or (d / "infra_failure.json").exists():
            if trial not in self._infra_logged:
                self._infra_logged.add(trial)
                self.log(f"skip {trial}: infrastructure failure (sandbox lost)")
            return True
        return False

    def score_key(self, comp: str) -> bytes | None:
        if comp not in self._keys:
            key = None
            for d in (self.cfg.score_keys_dir, str(self.cfg.tasks_dir)):
                f = Path(d) / comp / "environment" / "score_key" if d else None
                if f and f.is_file():
                    key = f.read_bytes().strip()
                    break
            self._keys[comp] = key
        return self._keys[comp]

    def verify(self, comp: str, line: str | None) -> float | None:
        return C.verify_signed(comp, line, self.score_key(comp))

    def accum_raw(self, comp, traj, grade, private, split=None, validate=None) -> dict:
        return C.accum_raw(comp, traj, grade, private, split or self.cfg.reward_split,
                           self.cfg.validate if validate is None else validate, self.verify, self.rewards)

    # --- segments ----------------------------------------------------------------------------------------------
    def seg_ok(self, row: list, consumed: set[str], step: int) -> bool:
        """The segment filter on a segment's facts: not consumed, aligned, <= SPOOL_MAX_TOKENS, not stale."""
        sid, ok, n_tok, v_min = row
        if sid in consumed or not ok or n_tok > self.cfg.max_tokens:
            return False
        ms = self.cfg.max_staleness
        # min over calls of max(v, CRITIC_ONLY_STEPS) == max(min v, CRITIC_ONLY_STEPS)
        return not (ms is not None and v_min is not None and step - self.cfg.eff_version(v_min) > ms)

    def stale(self, seg: list[dict], step: int) -> bool:
        ms, v = self.cfg.max_staleness, min_version(seg)
        return ms is not None and v is not None and step - self.cfg.eff_version(v) > ms

    # --- experiments -------------------------------------------------------------------------------------------
    def experiments(self) -> list[dict]:
        """Every finished experiment of the run: {trial, task, t, finished, test, r, why, snap_r, ...}. Unfinished
        trials are skipped silently, malformed ones once with a logged reason."""
        out = []
        cfg = self.cfg
        for f in sorted(cfg.index_dir.glob("*.json")):
            trial = f.stem
            if not self.wanted(trial):
                continue
            if trial not in self.raw:
                inp: dict = {}
                got = self.trial_facts(trial, index_file=f, inputs=inp)
                if got is None:
                    continue  # still running
                self.raw[trial] = got
                if inp:
                    self.inputs[trial] = inp
                if "skip" in got:
                    self.log(f"accum {trial}: skipped ({got['skip']})")
                    continue
            if "skip" not in self.raw[trial]:
                out.append(self.raw[trial])
        return out

    def trial_facts(self, trial: str, index_file: Path | None = None, t: int | None = None,
                    inputs: dict | None = None) -> dict | None:
        """One finished experiment's facts (experiments()' rule, uncached): None while it runs (no result.json), else
        {"skip": reason} or the accum_raw facts + {trial, task, t, finished}. t: from index_file (lab_index), else the
        given t, else the root trajectory's extra.lab.t (the external agent, read before the dispatcher's index exists).
        inputs (a dict) receives what the facts were computed from: the lab dict, grade.json and the archive's private
        entries (the experience service stores them; src/experience)."""
        cfg = self.cfg
        # (trials_dir / trial).glob, not trials_dir.glob(f"{trial}/..."): Python's glob matched the literal trial name
        # against every entry of trials_dir (16k in accum1: ~850 s per full pass)
        res = next(iter((cfg.trials_dir / trial).glob("*/result.json")), None)
        if res is None:
            return None
        comp = self.competition(trial)
        reason = None
        if index_file is not None:
            try:
                t = int(json.loads(index_file.read_text())["t"])
            except Exception:
                reason = "unreadable lab_index"
        if reason is None and self.infra_failed(trial):
            reason = "infrastructure failure"
        if reason is None and self.directions.get(comp) is None:
            reason = "no metric direction"
        traj = grade = None
        if reason is None:
            for tf in (cfg.trials_dir / trial).glob("*/agent/trajectory.json"):
                try:
                    traj = json.loads(tf.read_text())
                except Exception:
                    pass
            if isinstance(traj, dict) and "schema_version" in traj:  # the external agent's root ATIF
                traj = (traj.get("extra") or {}).get("lab")
            grade = self.grade(trial)
            if traj is None or grade is None or "experiments" not in grade:
                reason = "no trajectory or no test grades (stopped or crashed)"
            elif not cfg.backfill and not has_rewards(grade):
                reason = ("grade.json has no verifier rewards (old task tree; replays: "
                          "SPOOL_REWARD_BACKFILL=verifier)")
        if reason is None and t is None:
            try:
                t = int(traj["t"])
            except Exception:
                reason = "unreadable lab_index"
        if reason is None:
            private = self.private(comp)
            raw = self.accum_raw(comp, traj, grade, private)
            if raw["missing"]:
                reason = f"missing verifier reward: {raw['missing']}"
            elif inputs is not None:
                ids = {r.get("id") for r in traj.get("archive") or []}
                inputs.update(lab=traj, grade=grade, private={k: v for k, v in (private or {}).items() if k in ids})
        if reason is not None:
            return {"skip": reason, "trial": trial, "task": comp, "finished": res.stat().st_mtime}
        raw.update(trial=trial, task=comp, t=t, finished=res.stat().st_mtime)
        return raw

    def monitor(self, e: dict) -> dict:
        """R(val) and R(test) of an experiment's submitted file (the verifier's rewards), for the overfitting monitor.
        Never shown to agents."""
        out = {}
        for sp in ("val", "test"):
            x = e.get(f"mon_{sp}")
            if x is None and sp == "val" and not self.cfg.validate:
                out[f"r_{sp}"] = None  # no validation score exists (LAB_VALIDATE=off)
            elif x is None or e.get(f"r_{sp}") is None:
                out[f"r_{sp}"] = self.cfg.noval_r
            else:
                out[f"r_{sp}"] = e[f"r_{sp}"]
        out["mon_both"] = e.get("mon_val") is not None and e.get("mon_test") is not None
        return out

    def eligible(self, consumed: set[str], step: int, now: float | None = None) -> list[tuple[list[dict], float]]:
        """Trainable (segment, advantage) pairs, oldest first, for trainer step `step` (= steps trained so far)."""
        cfg = self.cfg
        exps = self.experiments()
        R, FR = {}, {}
        for e in exps:
            r = C.experiment_reward(e, cfg)
            R[e["trial"]] = r
            rf = C.frontier_ref(e["trial"], e["snap_r"], cfg.frontier_ref, cfg.frontier_k)
            FR[e["trial"]] = (rf, C.frontier_term(r, rf, e["test"] is not None, cfg.normalize))
        if now is None:
            now = float(os.environ.get("SPOOL_NOW") or time.time())
        adv = C.accum_advantages(exps, now, R, cfg.window, cfg.min_peers, cfg.peer_timeout, cfg.fallback_n)
        by_trial = {e["trial"]: e for e in exps}
        out: list[tuple[list[dict], float]] = []
        for trial, live in adv.items():
            if trial not in self.fixed:
                a_peer, case0, peers0 = live
                live = (C.combine_advantage(a_peer, FR[trial][1], cfg.alpha, cfg.normalize, cfg.noval_r), case0, peers0)
            a, case, peers = self.fixed.get(trial, live)
            got = self.scan.eligible(trial, consumed, step)
            if got is None:
                continue  # no spool file, no calls, or the forwarder lost calls (capture_gap)
            meta, segs = got
            e = by_trial[trial]
            self.stats[meta["first"]] = {"reward": R[trial], "calls": meta["calls"], "partial": False, "case": case,
                                         "frontier": FR[trial][1], "auto": bool(e.get("auto"))}
            n = 0
            for seg in segs:
                self.episode_of[seg[0]["id"]] = meta["first"]
                self.seg_trial[seg[0]["id"]] = trial
                out.append((seg, a))
                n += 1
            mon = self.monitor(e)
            self.stats[meta["first"]].update(mon)
            if self.logged.get(trial) is None:
                line = self._exp_line(e, R[trial], FR[trial], case, peers, a, n, by_trial, mon)
                self.cases[case] = self.cases.get(case, 0) + 1
                self.n_auto += int(bool(e.get("auto")))
                line += f"  [cases so far: {dict(sorted(self.cases.items()))}; auto-submitted so far: {self.n_auto}]"
                self.logged[trial] = line
                self.log(line)
        if cfg.sel_on:  # labsel: selector episodes, trainable as soon as they finish (docs/labsel/DESIGN.md)
            out += self.selector_eligible(consumed, step)
        out.sort(key=lambda x: x[0][0].get("ts", 0))
        return out

    def _exp_line(self, e, r, fr, case, peers, a, n, by_trial, mon) -> str:
        cfg = self.cfg
        trial = e["trial"]
        line = (f"accum exp {trial} task {e['task']} t={e['t']} R={r:.3f}"
                + (f" auto-submitted(xR {cfg.auto_r_factor:g})" if e.get("auto") else "")
                + (f" ({e['why']})" if e["why"] else f" {e.get('split', 'test')}={e['test']}")
                + f" case={case} peers(t)={sorted(by_trial[p]['t'] for p in peers if p in by_trial)} A={a:+.3f}"
                + (f" frontier[{cfg.frontier_ref}{'' if cfg.frontier_ref == 'best' else cfg.frontier_k}]="
                   + ("none" if fr[0] is None else f"{fr[0]:.3f}") + f" F={fr[1]:.3f} alpha={cfg.alpha}"
                   + (" norm" if cfg.normalize else ""))
                + f" segments={n}")
        f = lambda v: "n/a" if v is None else f"{v:.3f}"
        return line + (f"  monitor: val={e.get('mon_val')} test={e.get('mon_test')} R(val)={f(mon['r_val'])} "
                       f"R(test)={f(mon['r_test'])}")

    # --- selectors ---------------------------------------------------------------------------------------------
    def selector_eligible(self, consumed: set[str], step: int) -> list[tuple[list[dict], float]]:
        """A selector trial nominates one of the top-M submitted experiments of its snapshot; trainable as soon as its
        selection is stored. A_sel = w [R_test(nominee) - R_test(best-val candidate)] (verifier rewards of the
        candidates' records); frozen with the experiments' advantages."""
        cfg = self.cfg
        out: list[tuple[list[dict], float]] = []
        for f in sorted(cfg.sel_dir.glob("*.json")):
            trial = f.stem
            if not self.wanted(trial):
                continue
            if self.selector_facts(trial) is None:
                continue  # being written
            raw = self.sel_raw[trial]
            if "skip" in raw:
                continue
            comp = raw["task"]
            ids = [c["id"] for c in raw["cands"]]
            r_test = {c["id"]: c["r_test"] for c in raw["cands"]}
            r_val = {c["id"]: c["r_val"] for c in raw["cands"]}
            a_live, case = C.sel_advantage(raw["nominee"], ids, r_test, cfg.sel_weight, cfg.sel_nonom)
            a = self.fixed.get(trial, (a_live, case, []))[0]
            nom = raw["nominee"] if raw["nominee"] in ids else None
            gain = (r_test[nom] - r_test[ids[0]]) if nom else None
            calls = self.scan.calls(trial)
            if calls is None:
                continue
            self.stats[calls[0]["id"]] = {"reward": a, "calls": len(calls), "partial": False, "case": f"sel-{case}",
                                          "sel": True, "sel_A": a, "sel_nominated": nom is not None,
                                          "sel_agree": nom is not None and nom == ids[0], "sel_gain": gain}
            n = 0
            for seg in segments(calls, self.seg_cap):
                if seg[0]["id"] in consumed or not aligned(seg) or seq_len(seg) > cfg.max_tokens:
                    continue
                if self.stale(seg, step):
                    continue
                self.episode_of[seg[0]["id"]] = calls[0]["id"]
                self.seg_trial[seg[0]["id"]] = trial
                out.append((seg, a))
                n += 1
            if trial not in self.logged:
                fr = lambda v: "n/a" if v is None else f"{v:.3f}"
                line = (f"accum sel {trial} task {comp} t={raw['t']} candidates: "
                        + "; ".join(f"{c['id']} val={c['val']} R_val={fr(r_val[c['id']])} R_test={fr(r_test[c['id']])}"
                                    for c in raw["cands"])
                        + f" | nominee={raw['nominee']} best-val={ids[0]} case={case} A={a:+.3f} (weight "
                        f"{cfg.sel_weight:g}, no-nomination {cfg.sel_nonom:+g}) segments={n}")
                self.logged[trial] = line
                self.log(line)
        return out

    def selector_facts(self, trial: str, sel: dict | None = None) -> dict | None:
        """A selector trial's facts (cached once decided): {task, t, cands (best validation first, each with its
        record's verifier rewards), nominee, best_val}, or {"skip": reason}. sel: its selection (the Harbor plugin
        passes the trial's own selection.json, before the dispatcher stores it); None: read selections/<trial>.json,
        and None while that file is missing or being written. Shared by selector_eligible, the platoon estimator's
        peer source (src/lab_credit/peers.py) and the experience service's outcomes (src/experience/outcomes.py)."""
        if sel is None:
            if trial in self.sel_raw:
                return self.sel_raw[trial]
            try:
                sel = json.loads((self.cfg.sel_dir / f"{trial}.json").read_text())
            except Exception:
                return None  # being written
        comp, reason = self.competition(trial), None
        if sel.get("skipped"):
            reason = f"skipped by the runner: {sel['skipped']}"
        elif self.directions.get(comp) is None:
            reason = "no metric direction"
        elif self.infra_failed(trial):
            reason = "infrastructure failure"
        elif len(sel.get("candidates") or []) < 2:
            reason = "fewer than 2 candidates"
        private = {}
        if reason is None:
            private = self.private(comp, required=True)
            if private is None:
                reason = "no private.json"
        if reason is None:
            missing = [c["id"] for c in sel["candidates"] if c.get("id") not in private]
            if missing:
                reason = f"candidates without a test grade: {missing}"
        cands = []
        if reason is None:
            for c in sel["candidates"]:
                p = private[c["id"]]
                rw = self.rewards.record(comp, p, val_score=c.get("score"))
                if rw is None:
                    reason = f"candidate {c['id']} has no verifier reward"
                    break
                cands.append({"id": c["id"], "val": to_score(c.get("score")),
                              "test": to_score(p.get("test_score")) if p.get("test_valid") else None,
                              "r_val": rw["val"], "r_test": rw["test"]})
        if reason is not None:
            self.sel_raw[trial] = {"skip": reason}
            self.log(f"accum sel {trial}: skipped ({reason})")
            return self.sel_raw[trial]
        self.sel_raw[trial] = {"task": comp, "t": sel.get("t"), "cands": cands, "nominee": sel.get("nominee"),
                               "best_val": sel.get("best_val")}
        return self.sel_raw[trial]

    # --- after a batch -----------------------------------------------------------------------------------------
    def fix(self, batch) -> None:
        """Freeze the advantage of every experiment that has a segment in this batch (later peers do not change it)."""
        for seg, a in batch:
            trial = self.seg_trial.get(seg[0]["id"])
            if trial and trial not in self.fixed:
                st = self.stats.get(self.episode_of.get(seg[0]["id"], ""), {}) or {}
                self.fixed[trial] = (a, st.get("case", "peers"), [])
        try:
            tmp = self.cfg.fixed_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.fixed))
            os.replace(tmp, self.cfg.fixed_file)
        except OSError as e:
            self.log(f"accum: cannot save {self.cfg.fixed_file}: {e}")

    # --- metrics -----------------------------------------------------------------------------------------------
    def accum_batch_metrics(self, st: list, n: int) -> dict:
        """Overfitting monitor: mean R(val), mean R(test) and the mean val-test R gap over the batch's experiments that
        have both scores (others count with the no-submission value in the means)."""
        both = [x for x in st if x.get("mon_both")]
        mean = lambda k: (lambda v: sum(v) / len(v) if v else 0.0)([x[k] for x in st if x.get(k) is not None])
        return {"batch/accum_fallback_frac": sum(str(x.get("case", "")).startswith("fallback") for x in st) / n,
                "batch/accum_R_val_mean": mean("r_val"),
                "batch/accum_R_test_mean": mean("r_test"),
                "batch/accum_val_test_gap": (sum(x["r_val"] - x["r_test"] for x in both) / len(both)) if both else 0.0,
                "batch/accum_reward_split_val": float(self.cfg.reward_split == "val"),
                "batch/accum_frontier_fire_frac": sum(float((x.get("frontier") or 0) > 0) for x in st) / n,
                "batch/accum_frontier_F_mean": sum((x.get("frontier") or 0) for x in st) / n,
                "batch/accum_alpha": self.cfg.alpha,
                "batch/accum_auto_frac": sum(bool(x.get("auto")) for x in st) / n,
                "batch/accum_normalize": float(self.cfg.normalize)}

    @staticmethod
    def sel_batch_metrics(sel: list) -> dict:
        """Selector episodes in the batch: count, mean A, share agreeing with the best-validation pick and mean
        R_test(nominee) - R_test(best-val) (both over selectors that nominated)."""
        nom = [x for x in sel if x.get("sel_nominated")]
        return {"batch/sel_count": len(sel),
                "batch/sel_A_mean": sum(x["sel_A"] for x in sel) / len(sel) if sel else 0.0,
                "batch/sel_agree_frac": sum(x["sel_agree"] for x in nom) / len(nom) if nom else 0.0,
                "batch/sel_gain_mean": sum(x["sel_gain"] for x in nom) / len(nom) if nom else 0.0,
                "batch/sel_nominated_frac": len(nom) / len(sel) if sel else 0.0}

    def batch_metrics(self, batch) -> dict:
        """Episode-level metrics of a batch: own reward, calls, accum monitor and selector metrics."""
        eps = {self.episode_of.get(seg[0]["id"], seg[0]["id"]) for seg, _ in batch}
        st = [self.stats[e] for e in eps if e in self.stats]
        sel = [x for x in st if x.get("sel")]
        st = [x for x in st if not x.get("sel")]
        n = max(len(st), 1)
        out = {"batch/own_reward": sum(x["reward"] for x in st) / n,
               "batch/episode_calls_mean": sum(x["calls"] for x in st) / n,
               **self.accum_batch_metrics(st, n)}
        if self.cfg.sel_on:
            out.update(self.sel_batch_metrics(sel))
        return out
