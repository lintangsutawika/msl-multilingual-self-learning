"""LabCreditEstimator: MSL's lab credit (lab_accum / labsel) as a platoon 0.6.0 credit estimator (E1,
docs/agents/EXPERIENCE_AND_CREDIT.md §4).

    environments:
      - ...
        credit: lab                                   # or src.lab_credit.estimator:LabCreditEstimator
        credit_options: {alpha: 0.5, frontier_ref: topk, frontier_k: 5, normalize: true, window: 6, ...}

Two kinds of group (docs/agents/EXPERIENCE_AND_CREDIT.md §0, §4.5):
  - an UNGROUPED experience (dispatch.group_size 1, and every selector run): the group is ONE experience
    (CreditGroup.task_id = its experiment / trial id, one member, its segments as rows), credited exactly as before;
  - a TASK GROUP (dispatch.group_size G > 1): the members are episodes of one group (wave n of the task's G slots),
    each member's result carrying its experience id and group id (ExperienceWorkflow.build_result). Each member's
    advantage uses the GROUP baseline (below); the frontier term and the selector rule are unchanged.
Every row's action tokens get its experience's advantage (TrainingSample.set_advantage):

  experiment   A = (1 - alpha) * peer + alpha * F     (credit.combine_advantage; terms normalized with `normalize`)
               peer = R(e) - mean R of its peers (the task's other finished experiments with |t' - t| <= window),
                      credit.peer_term; F = credit.frontier_term over the snapshot's frontier (credit.frontier_ref)
  selector     A = sel_weight * [R_test(nominee) - R_test(best-validation candidate)], or sel_nonom (credit.sel_advantage)
  group member peer = R(e) - mean R over B(e), leave-one-out: B(e) = the group's OTHER finished trainable members as
               of the take (stragglers never) + with lifelong_peers (default on) the task's other finished experiments
               with |t' - t| <= window that are not of this group (today's peers; e never); case "group" /
               "group+lifelong"; with B(e) empty, today's fallback (the task's last fallback_n finished experiments,
               "group-fallback", or 0 "group-fallback-empty")

The math is credit.py's, unchanged, and ALL of it is here: the PeerSource (src/lab_credit/peers.py) serves only facts
(the experiment's and its peers' record dicts, the verifier's grades and rewards, finished times, versions) as of its
clock; R(e) is credit.accum_raw -> credit.experiment_reward over those facts under these options (RewardShaper: the
reward split, validation and copy guard, noval_r, auto-submit factor, frontier bonus), and the frontier comes from the
experiment's own snapshot records (accum_raw's snap_r), exactly as today's engine computes them.

assign NEVER waits. Readiness (the experience service's lab_peers ready policy, today's eligible()) hands a group out
only once it has min_peers peers or peer_timeout has passed since it finished, so assign normally finds the case
decided. If peers are still short (a group handed out early: a ready policy other than lab_peers, a clock skew), the
FALLBACK RULE applies at once: the baseline is the mean R of the task's last fallback_n finished experiments (0 with
none), exactly the timeout rule, under the case "early-fallback" ("early-fallback-empty"), counted in
credit/lab/case/early-*. A group that is not creditable (unknown to the source, not finished, an invalid outcome, a
selector with selector off or without graded candidates) fails alone (NotCreditable, a ScoringFailed: verdict
"failed", credit/failures) and trains nothing, as today's engine never trains it.

Freezing. assign computes A once, as of the source's clock at that moment (the take time), and keeps it pending;
settle(group) files it in the checkpointed state {exp_id: [A, case]}. A group of a frozen (or pending) experience is
never recomputed: a resumed run, or a second group of the same experience, trains with the frozen A. (Today's engine
froze A at the first CLAIM of one of the experiment's segments; here it is fixed when the group is credited.)
"""
from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from . import credit as C
from .config import LabConfig
from .peers import RULE_FIELDS

try:
    from platoon.train.credit.api import CreditEstimatorBase, ScoringFailed
except ImportError:  # the pure parts (options <-> LabConfig) stay importable without platoon
    CreditEstimatorBase, ScoringFailed = object, RuntimeError

NAME = "lab"
FRONTIER_REFS = ("best", "randk", "topk")


@dataclass
class LabCreditOptions:
    """credit_options under `credit: lab`; each advantage setting mirrors its SPOOL_* variable (LabConfig.from_env)."""

    # The PeerSource: a factory `module:function` called as factory(rule: LabConfig, **source_options)
    # (default: the run-files-backed source, src.lab_credit.peers:run_source; its source_options.env names the run).
    source: str = "src.lab_credit.peers:run_source"
    source_options: dict[str, Any] = field(default_factory=dict)
    alpha: float = 0.0                 # SPOOL_LAB_ALPHA
    frontier_ref: str = "best"         # SPOOL_LAB_FRONTIER_REF: best | randk | topk
    frontier_k: int = 5                # SPOOL_LAB_FRONTIER_K
    normalize: bool | None = None      # SPOOL_LAB_NORMALIZE (None: alpha > 0)
    window: int | None = None          # SPOOL_LAB_WINDOW (None: max_staleness, else 4)
    max_staleness: int | None = None   # SPOOL_MAX_STALENESS (only as window's default; staleness is platoon's filter)
    min_peers: int = 2                 # SPOOL_LAB_MIN_PEERS
    peer_timeout: float = 3 * 3600.0   # SPOOL_LAB_PEER_TIMEOUT (s)
    fallback_n: int = 8                # SPOOL_LAB_FALLBACK_N
    reward_split: str = "test"         # SPOOL_LAB_REWARD_SPLIT: test | val
    validate: bool = True              # LAB_VALIDATE (the copy guard: sha or val+test equal; off: sha or test equal)
    noval_r: float = -0.1              # SPOOL_LAB_NOVAL_R
    auto_submit_factor: float = 1.0    # SPOOL_LAB_AUTO_SUBMIT_R_FACTOR
    frontier_bonus: float = 0.0        # SPOOL_LAB_FRONTIER_BONUS
    selector: bool = False             # SPOOL_LAB_SELECTOR
    sel_weight: float = 1.0            # SPOOL_SEL_WEIGHT
    sel_nonom: float = -0.1            # SPOOL_SEL_NONOM_A
    lifelong_peers: bool = True        # task groups: the baseline also averages same-task episodes within +-window
    # Reward shaping inputs (RewardShaper): where the tasks' score keys are (signed validation lines), and, for replays
    # of runs graded before the verifier wrote rewards (SPOOL_REWARD_BACKFILL=verifier), the tasks and directions.
    score_keys_dir: str | None = None  # SCORE_KEYS_DIR
    tasks_dir: str | None = None       # SPOOL_TASKS_DIR
    directions_file: str | None = None  # METRIC_DIRECTIONS
    reward_backfill: bool = False      # SPOOL_REWARD_BACKFILL=verifier
    assign_timeout_s: float | None = 120.0   # platoon's assign_timeout_seconds (the source's reads only; None: none)

    def __post_init__(self) -> None:
        for name in ("alpha", "peer_timeout", "noval_r", "auto_submit_factor", "frontier_bonus", "sel_weight",
                     "sel_nonom"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{name}: a number, got {v!r}")
            setattr(self, name, float(v))
        for name in ("frontier_k", "min_peers", "fallback_n"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{name}: an integer, got {v!r}")
        if self.normalize is None:
            self.normalize = self.alpha > 0
        if self.window is None:
            self.window = self.max_staleness if self.max_staleness is not None else 4
        if self.window < 0:
            raise ValueError(f"window: must be >= 0, got {self.window}")
        if self.min_peers < 0 or self.fallback_n < 0 or self.peer_timeout < 0:
            raise ValueError("min_peers, fallback_n, peer_timeout: must be >= 0")
        if not isinstance(self.source, str) or ":" not in self.source:
            raise ValueError(f"source: a factory as module:function, got {self.source!r}")
        try:
            self.rule().check()
        except ValueError as e:  # LabConfig's messages name the SPOOL_* variable; name the option too
            raise ValueError(f"{_option_of(str(e))}: {e}") from None

    def rule(self, base: LabConfig | None = None) -> LabConfig:
        """These options as a LabConfig (the reward / advantage fields; paths from `base`, default from_env({}))."""
        base = base or LabConfig.from_env({}, check_reward_split=False)
        return replace(base, reward_split=self.reward_split, validate=self.validate, noval_r=self.noval_r,
                       auto_r_factor=self.auto_submit_factor, frontier_bonus=self.frontier_bonus, window=self.window,
                       alpha=self.alpha, frontier_ref=self.frontier_ref, frontier_k=self.frontier_k,
                       normalize=bool(self.normalize), min_peers=self.min_peers, peer_timeout=self.peer_timeout,
                       fallback_n=self.fallback_n, sel_on=self.selector, sel_weight=self.sel_weight,
                       sel_nonom=self.sel_nonom, max_staleness=self.max_staleness)


def _option_of(msg: str) -> str:
    for env, opt in (("SPOOL_LAB_ALPHA", "alpha"), ("SPOOL_LAB_FRONTIER_REF", "frontier_ref"),
                     ("SPOOL_LAB_FRONTIER_K", "frontier_k"), ("SPOOL_LAB_REWARD_SPLIT", "reward_split")):
        if msg.startswith(env):
            return opt
    return "options"


def options_from_labconfig(cfg: LabConfig, **over) -> LabCreditOptions:
    """The options equal to a LabConfig's advantage settings (today's SPOOL_* environment, LabConfig.from_env)."""
    kw = dict(alpha=cfg.alpha, frontier_ref=cfg.frontier_ref, frontier_k=cfg.frontier_k, normalize=cfg.normalize,
              window=cfg.window, max_staleness=cfg.max_staleness, min_peers=cfg.min_peers,
              peer_timeout=cfg.peer_timeout, fallback_n=cfg.fallback_n, reward_split=cfg.reward_split,
              validate=cfg.validate, noval_r=cfg.noval_r, auto_submit_factor=cfg.auto_r_factor,
              frontier_bonus=cfg.frontier_bonus, selector=cfg.sel_on, sel_weight=cfg.sel_weight,
              sel_nonom=cfg.sel_nonom, score_keys_dir=cfg.score_keys_dir, tasks_dir=str(cfg.tasks_dir),
              directions_file=cfg.directions_file, reward_backfill=bool(cfg.backfill))
    kw.update(over)
    return LabCreditOptions(**kw)


def options_from_env(env, **over) -> LabCreditOptions:
    """credit_options from today's SPOOL_* / LAB_* environment (a launcher's way to keep one source of settings)."""
    return options_from_labconfig(LabConfig.from_env(dict(env)), **over)


def _config_value(config: Any, *path: str) -> Any:
    for p in path:
        config = config.get(p) if isinstance(config, dict) else getattr(config, p, None)
        if config is None:
            return None
    return config


def check_options(options: LabCreditOptions, ctx: Any) -> None:
    """Load-time check (beside the options' own): the source factory imports; one experience per group
    (group_size 1, where the config says); window's default from max_staleness agrees with train.max_staleness."""
    from platoon.registry import import_from_string

    try:
        import_from_string(options.source)
    except Exception as exc:
        raise ValueError(f"source: {options.source} does not import ({type(exc).__name__}: {exc})") from exc
    config = getattr(ctx, "config", None)
    gs = _config_value(config, "train", "workflow_config", "group_size")
    for env in _config_value(config, "environments") or ():
        if getattr(env, "label", None) == getattr(ctx, "entry", None):
            gs = _config_value(env, "workflow_config", "group_size") or gs
    if gs is not None and int(gs) != 1:
        raise ValueError(f"group_size {gs}: platoon's workflow_config.group_size stays 1 on the experience path (one "
                         "draw claims an experience or a whole task group, whose members the service "
                         "gives; dispatch.group_size sets G)")
    ms = _config_value(config, "train", "max_staleness")
    if options.max_staleness is not None and ms is not None and int(ms) != options.max_staleness:
        raise ValueError(f"max_staleness {options.max_staleness} differs from train.max_staleness {ms}")


class RewardShaper:
    """R(e) and the frontier from an experiment's unshaped facts under the estimator's rule: today's credit.accum_raw
    (split, validation signature, copy guard, snapshot rewards) -> credit.experiment_reward (noval_r, auto-submit
    factor, frontier bonus). Score keys: <score_keys_dir or tasks_dir>/<task>/environment/score_key."""

    def __init__(self, rule: LabConfig, score_keys_dir: str | None = None, tasks_dir: str | None = None,
                 directions_file: str | None = None, backfill: bool = False):
        from .rewards import BackfillRewards, VerifierRewards

        self.rule, self.dirs = rule, [d for d in (score_keys_dir, tasks_dir) if d]
        directions = json.loads(Path(directions_file).read_text()) if directions_file and Path(directions_file).exists() else {}
        self.rewards = (BackfillRewards(Path(tasks_dir), directions, rule.noval_r) if backfill and tasks_dir
                        else VerifierRewards())
        self._keys: dict[str, bytes | None] = {}

    def key(self, task: str) -> bytes | None:
        if task not in self._keys:
            key = None
            for d in self.dirs:
                f = Path(d) / task / "environment" / "score_key"
                if f.is_file():
                    key = f.read_bytes().strip()
                    break
            self._keys[task] = key
        return self._keys[task]

    def raw(self, task: str, facts: dict) -> dict | None:
        """accum_raw of the facts (None: no facts, or a reward the verifier did not write: not creditable / no peer)."""
        if not facts or "lab" not in facts or "grade" not in facts:
            return None
        r = C.accum_raw(task, facts["lab"], facts["grade"], facts.get("private") or {}, self.rule.reward_split,
                        self.rule.validate, lambda comp, line: C.verify_signed(comp, line, self.key(comp)),
                        self.rewards)
        return None if r["missing"] else r

    def reward(self, raw: dict) -> float:
        return C.experiment_reward(raw, self.rule)


class NotCreditable(ScoringFailed):
    """A group the lab credit cannot credit (the module docstring): it fails alone and trains nothing."""


class LabCreditEstimator(CreditEstimatorBase):
    """The lab credit (the module docstring)."""

    needs_agents = False
    options_schema = LabCreditOptions
    options: LabCreditOptions
    check = staticmethod(check_options)

    def __init__(self, setup: Any, options: LabCreditOptions | None = None, source: Any = None) -> None:
        super().__init__(setup, options if options is not None else LabCreditOptions())
        o = self.options
        self.assign_timeout_seconds = o.assign_timeout_s
        if source is None:
            from platoon.registry import import_from_string

            source = import_from_string(o.source)(o.rule(), **dict(o.source_options))
        self.source = source
        self.shaper = RewardShaper(o.rule(), o.score_keys_dir, o.tasks_dir, o.directions_file, o.reward_backfill)
        self._raw: dict[str, dict | None] = {}            # exp -> accum_raw (facts never change once finished)
        self._frozen: dict[str, tuple[float, str]] = {}    # checkpointed: settled groups' experiences
        self._pending: dict[str, tuple[float, str]] = {}   # credited, not yet settled
        self._lock = threading.Lock()                      # the source's reads run in a worker thread, one at a time

    # --- the math ------------------------------------------------------------------------------------------------
    def advantage(self, exp_id: str) -> tuple[float, str, dict]:
        """(A, case, audit) of an experience as of the source's clock. NotCreditable when it cannot be credited."""
        o, src = self.options, self.source
        f = src.experiment(exp_id)
        if f is None:
            raise NotCreditable(f"{exp_id}: unknown to the peer source (not finished, excluded or unindexed)")
        if f.get("status") != "scored":
            raise NotCreditable(f"{exp_id}: outcome {f.get('status')} ({f.get('reason') or 'no reason'})")
        if f.get("kind") == "selector":
            if not o.selector:
                raise NotCreditable(f"{exp_id}: a selector trial, and selector is off")
            sel = src.selection(exp_id)
            if sel is None:
                raise NotCreditable(f"{exp_id}: selection not creditable")
            a, case = C.sel_advantage(sel["nominee"], sel["candidates"], sel["r_test"], o.sel_weight, o.sel_nonom)
            return a, f"sel-{case}", {"task": sel["task"], "t": sel["t"], "nominee": sel["nominee"],
                                     "candidates": sel["candidates"]}
        now = src.now()
        task, t, w = f["task"], f["t"], o.window
        raw_e = self._shaped(exp_id, task, f.get("facts"))
        if raw_e is None:
            raise NotCreditable(f"{exp_id}: no facts, or the verifier wrote no reward on the {o.reward_split} split")
        R_e = self.shaper.reward(raw_e)
        e = {"trial": exp_id, "t": t, "finished": f["finished"]}

        def term(peers, force):
            R, done = {exp_id: R_e}, []
            for p in peers:  # experiment-id order (the source's): the baseline's float sum is today's
                if p.status != "scored":
                    continue
                raw_p = self._shaped(p.exp_id, task, p.facts)
                if raw_p is None:
                    continue
                R[p.exp_id] = self.shaper.reward(raw_p)
                done.append({"trial": p.exp_id, "t": p.version, "finished": p.finished})
            return C.peer_term(e, done, now, R, w, o.min_peers, o.peer_timeout, o.fallback_n, force=force)

        got = term(src.peers(task, (t - w, t + w), exp_id), False)
        if got is None or got[1] != "peers":          # short of peers: the fallback over all finished (never waits)
            got = term(src.peers(task, None, exp_id), True)
        a_peer, case, peers = got
        rf = C.frontier_ref(exp_id, raw_e["snap_r"], o.frontier_ref, o.frontier_k)   # its own snapshot's records
        F = C.frontier_term(R_e, rf, raw_e["test"] is not None, bool(o.normalize))
        a = C.combine_advantage(a_peer, F, o.alpha, bool(o.normalize), o.noval_r)
        return a, case, {"task": task, "t": t, "R": R_e, "peers": peers, "frontier": rf, "F": F,
                         "now": now, "auto": bool(raw_e.get("auto"))}

    def group_advantage(self, exp_id: str, grp: str) -> tuple[float, str, dict]:
        """(A, case, audit) of a task group's member as of the source's clock: the group baseline (module docstring).
        A selector member keeps its own rule."""
        o, src = self.options, self.source
        f = src.experiment(exp_id)
        if f is None:
            raise NotCreditable(f"{exp_id}: unknown to the peer source (not finished, excluded or unindexed)")
        if f.get("status") != "scored":
            raise NotCreditable(f"{exp_id}: outcome {f.get('status')} ({f.get('reason') or 'no reason'})")
        if f.get("kind") == "selector":
            a, case, audit = self.advantage(exp_id)
            return a, case, {**audit, "group": grp}
        group = src.group(grp) if callable(getattr(src, "group", None)) else None
        if group is None:
            raise NotCreditable(f"{exp_id}: group {grp} unknown to the peer source")
        now = src.now()
        task, t, w = f["task"], f["t"], o.window
        raw_e = self._shaped(exp_id, task, f.get("facts"))
        if raw_e is None:
            raise NotCreditable(f"{exp_id}: no facts, or the verifier wrote no reward on the {o.reward_split} split")
        R_e = self.shaper.reward(raw_e)
        R = {exp_id: R_e}
        mine, place = set(), {}   # leave-one-out: the other members only
        for m in group.get("members") or []:
            place[m["exp"]] = (m.get("wave"), m.get("slot"))
            if m["exp"] == exp_id or (m.get("kind") or "experiment") != "experiment" or m.get("status") != "scored" \
                    or m.get("state") in ("straggler", "cancelled", "skipped") or m.get("finished_at") is None \
                    or m["finished_at"] > now:
                continue
            fm = src.experiment(m["exp"])
            if fm is None or fm.get("status") != "scored":
                continue
            raw = self._shaped(m["exp"], task, fm.get("facts"))
            if raw is None:
                continue
            R[m["exp"]] = self.shaper.reward(raw)
            mine.add(m["exp"])
        members = sorted(mine)   # the group's other finished members (e itself left out)
        group_ids = {m["exp"] for m in group.get("members") or []}
        life = []
        if o.lifelong_peers:
            for p in src.peers(task, (t - w, t + w), exp_id):   # experiment-id order
                if p.exp_id in group_ids or p.status != "scored":
                    continue
                raw = self._shaped(p.exp_id, task, p.facts)
                if raw is None:
                    continue
                R[p.exp_id] = self.shaper.reward(raw)
                life.append(p.exp_id)
        base = members + life
        case = "group+lifelong" if life else "group"
        if not base:   # no other member finished and no lifelong peer: today's fallback (the task's last fallback_n)
            last = sorted((p for p in src.peers(task, None, exp_id) if p.status == "scored"),
                          key=lambda p: p.finished)
            for p in last:
                raw = self._shaped(p.exp_id, task, p.facts)
                if raw is not None:
                    R[p.exp_id] = self.shaper.reward(raw)
            base = [p.exp_id for p in last if p.exp_id in R][-o.fallback_n:] if o.fallback_n else []
            case = "group-fallback" if base else "group-fallback-empty"
        baseline = sum(R[x] for x in base) / len(base) if base else 0.0
        a_peer = R_e - baseline
        rf = C.frontier_ref(exp_id, raw_e["snap_r"], o.frontier_ref, o.frontier_k)
        F = C.frontier_term(R_e, rf, raw_e["test"] is not None, bool(o.normalize))
        a = C.combine_advantage(a_peer, F, o.alpha, bool(o.normalize), o.noval_r)
        wave, slot = place.get(exp_id, (None, None))
        return a, case, {"task": task, "t": t, "R": R_e, "group": grp, "wave": wave, "slot": slot,
                         "group_members": members, "lifelong": life, "peers": base, "baseline": baseline,
                         "group_mean": sum(R[x] for x in members) / len(members) if members else None, "frontier": rf, "F": F, "now": now,
                         "auto": bool(raw_e.get("auto"))}

    def _shaped(self, exp_id: str, task: str, facts: dict | None) -> dict | None:
        if exp_id not in self._raw:
            self._raw[exp_id] = self.shaper.raw(task, facts or {})
        return self._raw[exp_id]

    def _credit(self, exp_id: str, grp: str | None = None) -> tuple[float, str, dict]:
        with self._lock:
            held = self._frozen.get(exp_id) or self._pending.get(exp_id)
            if held is not None:
                return held[0], held[1], {"reused": True}
            a, case, audit = self.advantage(exp_id) if grp is None else self.group_advantage(exp_id, grp)
            self._pending[exp_id] = (a, case)
            log = getattr(self.source, "credit_log", None)
            if callable(log):
                log({"exp_id": exp_id, "A": a, "case": case, **audit})
            return a, case, audit

    # --- platoon's estimator API ---------------------------------------------------------------------------------
    async def assign(self, group) -> None:
        grp = next((g for g in (_member_group(m) for m in group.members) if g), None)
        if grp is not None:
            await self._assign_group(group, grp)
            return
        exp_id = group.task_id
        a, case, audit = await asyncio.to_thread(self._credit, exp_id)
        for sample in group.samples():
            sample.set_advantage(a)
        stats = {"credit/lab/A": a, f"credit/lab/case/{case}": 1.0, "credit/lab/rows": float(len(group.samples())),
                 "credit/lab/reused": float(bool(audit.get("reused")))}
        if "R" in audit:
            stats.update({"credit/lab/R": audit["R"], "credit/lab/F": audit["F"],
                          "credit/lab/peers": float(len(audit["peers"]))})
        group.stats.scalar(**stats)

    async def _assign_group(self, group, grp: str) -> None:
        """A task group: each member credited against the group baseline (all members, then the rows)."""
        exps = [_member_exp(m, group.task_id) for m in group.members]
        got = await asyncio.to_thread(lambda: [self._credit(x, grp) for x in exps])
        for member, (a, _case, _audit) in zip(group.members, got):
            for sample in member.samples:
                sample.set_advantage(a)
        for member, (a, case, audit) in zip(group.members, got):
            stats = {"credit/lab/A": a, f"credit/lab/case/{case}": 1.0, "credit/lab/rows": float(len(member.samples)),
                     "credit/lab/reused": float(bool(audit.get("reused")))}
            if "R" in audit:
                stats.update({"credit/lab/R": audit["R"], "credit/lab/F": audit["F"],
                              "credit/lab/peers": float(len(audit["peers"]))})
            if "group_members" in audit:
                stats.update({"credit/lab/group/baseline_members": float(len(audit["group_members"])),
                              "credit/lab/group/lifelong_peers": float(len(audit["lifelong"])),
                              "credit/lab/group/baseline": audit["baseline"]})
            group.stats.scalar(**stats)
        group.stats.scalar(**{"credit/lab/group/members": float(len(exps))})

    def settle(self, group) -> None:
        for exp in _group_exps(group):
            held = self._pending.pop(exp, None)
            if held is not None:
                self._frozen.setdefault(exp, held)

    def state(self) -> dict:
        return {"frozen": {k: [a, case] for k, (a, case) in self._frozen.items()}}

    def load_state(self, state: dict) -> None:
        self._frozen = {k: (float(v[0]), str(v[1])) for k, v in (state or {}).get("frozen", {}).items()}
        self._pending = {}


def _member_exp(member, default: str) -> str:
    """A member's experience id (ExperienceWorkflow stamps it on the converted result); default: the group's id."""
    return getattr(getattr(member, "result", None), "experience_id", None) or default


def _member_group(member) -> str | None:
    return getattr(getattr(member, "result", None), "experience_group", None)


def _group_exps(group) -> list[str]:
    members = list(getattr(group, "members", None) or [])
    if members and any(_member_group(m) for m in members):
        return [_member_exp(m, group.task_id) for m in members]
    return [group.task_id]


def _register() -> None:
    try:
        from platoon.registry import get_registry
        from platoon.train.credit.registry import REGISTRY_KIND, credit_estimator
    except ImportError:
        return
    if NAME not in get_registry(REGISTRY_KIND).names():
        credit_estimator(NAME)(LabCreditEstimator)


_register()
