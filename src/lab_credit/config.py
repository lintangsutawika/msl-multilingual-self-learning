"""The credit layer's settings, from the trainer's SPOOL_* environment (the names and defaults of
src/trainer/spool_rollout.py, docs/accum/DESIGN.md, docs/labsel/DESIGN.md)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _opt_int(v) -> int | None:
    return None if v in (None, "") else int(v)


@dataclass
class LabConfig:
    spool_dir: Path
    state_file: Path                 # the trainer's consumed segment ids (trainer_consumed.json)
    trials_dir: Path
    records_dir: Path
    index_dir: Path
    sel_dir: Path
    tasks_dir: Path                  # task trees: leaderboards (backfill only) and score keys
    score_keys_dir: str | None
    directions_file: str | None      # METRIC_DIRECTIONS: tasks not listed are skipped
    fixed_file: Path                 # accum_fixed.json: frozen advantages
    seg_index: Path | None           # incremental spool scan index (None: memory only)
    include: list[str] = field(default_factory=list)
    exclude_tasks: set[str] = field(default_factory=set)
    max_tokens: int = 262144
    max_staleness: int | None = None
    critic_only_steps: int = 0
    version_shift: int = 0           # SPOOL_VERSION_SHIFT: recorded engine label + shift = steps trained (miles-tinker: -1)
    reward_split: str = "test"       # which split's verifier reward an experiment earns: test | val
    validate: bool = True            # LAB_VALIDATE: records carry signed validation scores
    noval_r: float = -0.1            # no submission, unverified record, invalid file, copy
    auto_r_factor: float = 1.0
    frontier_bonus: float = 0.0
    window: int = 4
    alpha: float = 0.0
    frontier_ref: str = "best"
    frontier_k: int = 5
    normalize: bool = False
    min_peers: int = 2
    peer_timeout: float = 3 * 3600.0
    fallback_n: int = 8
    sel_on: bool = False
    sel_weight: float = 1.0
    sel_nonom: float = -0.1
    seg_cap_split: bool = False      # SPOOL_SEG_CAP_SPLIT=1: cut segments at SPOOL_MAX_TOKENS (spool.segments; TITO)
    source: str = "spool"            # SPOOL_SOURCE: spool (the forwarder's) | trials (external agent's trajectories)
    backfill: bool = False           # SPOOL_REWARD_BACKFILL=verifier: replays of runs graded before the verifier wrote
                                     # rewards (fills them in with the verifier's own function from the raw scores)

    @classmethod
    def from_env(cls, env=None, repo: Path | None = None, check_reward_split: bool = True) -> "LabConfig":
        env = os.environ if env is None else env
        repo = repo or Path(__file__).resolve().parents[2]
        spool = Path(env.get("SPOOL_DIR", str(repo / "runs" / "rollout" / "spool")))
        state = Path(env.get("SPOOL_STATE", str(spool.parent / "trainer_consumed.json")))
        max_st = _opt_int(env.get("SPOOL_MAX_STALENESS"))
        alpha = float(env.get("SPOOL_LAB_ALPHA", "0") or 0)
        seg_index = env.get("SPOOL_SEG_INDEX", str(state.parent / "accum_seg_index.jsonl"))
        c = cls(
            spool_dir=spool, state_file=state,
            trials_dir=Path(env.get("SPOOL_TRIALS_DIR", str(spool.parent / "trials"))),
            records_dir=Path(env.get("SPOOL_RECORDS_DIR", str(spool.parent / "records"))),
            index_dir=Path(env.get("SPOOL_LAB_INDEX_DIR", str(spool.parent / "lab_index"))),
            sel_dir=Path(env.get("SPOOL_SEL_DIR", str(spool.parent / "selections"))),
            tasks_dir=Path(env.get("SPOOL_TASKS_DIR", str(repo / "harbor_tasks" / "mlebench-low"))),
            score_keys_dir=env.get("SCORE_KEYS_DIR") or None,
            directions_file=env.get("METRIC_DIRECTIONS") or None,
            fixed_file=Path(env.get("SPOOL_LAB_FIXED", str(state.parent / "accum_fixed.json"))),
            seg_index=None if seg_index.strip().lower() in ("off", "0", "") else Path(seg_index),
            include=[p for p in env.get("SPOOL_INCLUDE", "").split(",") if p],
            exclude_tasks={x for x in env.get("SPOOL_EXCLUDE_TASKS", "").split(",") if x},
            max_tokens=int(env.get("SPOOL_MAX_TOKENS", "262144")),
            max_staleness=max_st,
            critic_only_steps=int(env.get("SPOOL_CRITIC_ONLY_STEPS") or 0),
            version_shift=int(env.get("SPOOL_VERSION_SHIFT") or 0),
            reward_split=env.get("SPOOL_LAB_REWARD_SPLIT", "test"),
            validate=env.get("LAB_VALIDATE", "on") != "off",
            noval_r=float(env.get("SPOOL_LAB_NOVAL_R", "-0.1")),
            auto_r_factor=float(env.get("SPOOL_LAB_AUTO_SUBMIT_R_FACTOR", "1.0")),
            frontier_bonus=float(env.get("SPOOL_LAB_FRONTIER_BONUS", "0") or 0),
            # default: +-SPOOL_MAX_STALENESS records
            window=int(env.get("SPOOL_LAB_WINDOW") or (max_st if max_st is not None else 4)),
            alpha=alpha,
            frontier_ref=env.get("SPOOL_LAB_FRONTIER_REF", "best"),
            frontier_k=int(env.get("SPOOL_LAB_FRONTIER_K", "5")),
            normalize=env.get("SPOOL_LAB_NORMALIZE", "1" if alpha > 0 else "0") not in ("0", "", "false"),
            min_peers=int(env.get("SPOOL_LAB_MIN_PEERS", "2")),
            peer_timeout=float(env.get("SPOOL_LAB_PEER_TIMEOUT", str(3 * 3600))),
            fallback_n=int(env.get("SPOOL_LAB_FALLBACK_N", "8")),
            sel_on=env.get("SPOOL_LAB_SELECTOR", "0") == "1",
            sel_weight=float(env.get("SPOOL_SEL_WEIGHT") or 1.0),
            sel_nonom=float(env.get("SPOOL_SEL_NONOM_A") or -0.1),
            backfill=env.get("SPOOL_REWARD_BACKFILL", "") == "verifier",
            source=env.get("SPOOL_SOURCE", "spool") or "spool",
            seg_cap_split=env.get("SPOOL_SEG_CAP_SPLIT", "0") == "1",
        )
        c.check(check_reward_split)
        return c

    def check(self, reward_split: bool = True) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"SPOOL_LAB_ALPHA={self.alpha}: must be in [0, 1]")
        if self.frontier_ref not in ("best", "randk", "topk"):
            raise ValueError(f"SPOOL_LAB_FRONTIER_REF={self.frontier_ref!r}: use best, randk or topk")
        if self.frontier_k < 1:
            raise ValueError(f"SPOOL_LAB_FRONTIER_K={self.frontier_k}: must be >= 1")
        if reward_split and self.reward_split not in ("test", "val"):
            raise ValueError(f"SPOOL_LAB_REWARD_SPLIT={self.reward_split!r}: use test or val")
        if reward_split and self.reward_split == "val" and not self.validate:
            raise ValueError("SPOOL_LAB_REWARD_SPLIT=val needs validation scores, but LAB_VALIDATE=off records none: "
                             "use SPOOL_LAB_REWARD_SPLIT=test")

    def eff_version(self, v: int) -> int:
        """A recorded weight_version as MSL's "steps trained" (base 0). SPOOL_VERSION_SHIFT maps the engines' labels:
        0 for MSL's own pool (the weight watcher loads LATEST v = steps trained), -1 under the miles-tinker backend
        (its disk-delta labels the launch push 1 and the weights after k steps k + 1; the base engines' "0" and the
        launch push are the same weights, both 0 here). Critic warm-up: any version below SPOOL_CRITIC_ONLY_STEPS is the
        base policy as of that step."""
        return max(v + self.version_shift, self.critic_only_steps, 0)
