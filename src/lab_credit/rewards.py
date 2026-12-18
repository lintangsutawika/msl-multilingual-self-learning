"""Rewards come from the task's verifier (Harbor design; src/rollout/accum_verifier/grade_experiments.py): each
experiment's grade.json entry carries "reward": {"val": R, "test": R}, and the run's record keeps it per record
(records/<task>/private.json "reward", src/rollout/lab_record.py). The credit layer only reads them.

VerifierRewards reads them and returns None where a grade was written before the verifier wrote rewards.
BackfillRewards (SPOOL_REWARD_BACKFILL=verifier) is for REPLAYS of such runs only (e.g. accum1): it fills a missing
reward in with the verifier's own function from the stored raw score, the task's leaderboard and its metric
direction -- exactly what the verifier would have written."""
from __future__ import annotations

from pathlib import Path

from src.rollout.accum_verifier import grade_experiments as V

SPLITS = ("val", "test")


def has_rewards(grade: dict) -> bool:
    """The grade was written by a verifier that writes rewards."""
    return isinstance(grade.get("reward_spec"), dict)


def _written(d: dict) -> dict | None:
    """The {val, test} rewards a grade.json entry or private.json entry carries, or None."""
    r = d.get("reward")
    return {sp: float(r[sp]) for sp in SPLITS} if isinstance(r, dict) and all(sp in r for sp in SPLITS) else None


class VerifierRewards:
    def experiment(self, comp: str, entry: dict) -> dict | None:
        """{val, test} rewards of one experiment's grade.json entry, or None if it has none."""
        return _written(entry)

    def record(self, comp: str, private: dict, val_score=None) -> dict | None:
        """{val, test} rewards of an archived record (its private.json entry), or None if it has none."""
        return _written(private or {})


class BackfillRewards(VerifierRewards):
    """VerifierRewards, plus the verifier's mapping for grades written before it wrote rewards (replays only)."""

    def __init__(self, tasks_dir: Path, directions: dict, noval: float = V.NOVAL_REWARD):
        self.tasks_dir, self.directions, self.noval = Path(tasks_dir), directions, noval
        self._boards: dict[str, list | None] = {}

    def board(self, comp: str):
        if comp not in self._boards:
            b = None
            for f in (self.tasks_dir / comp / "tests" / "leaderboard.csv",
                      self.tasks_dir / comp / "environment" / "leaderboard.csv"):
                if f.is_file():
                    b = V.read_leaderboard(f)
                    break
            self._boards[comp] = b
        return self._boards[comp]

    def _map(self, comp: str, scores: dict) -> dict | None:
        d = self.directions.get(comp)
        if d is None:
            return None
        return {sp: V.split_reward(scores[sp][0], scores[sp][1], self.board(comp), d == "lower", self.noval)
                for sp in SPLITS}

    def experiment(self, comp: str, entry: dict) -> dict | None:
        got = _written(entry)
        if got is not None:
            return got
        # the old verifier graded the test split only; the validation score is the record's signed one, passed in
        # entry["_val"] by the caller (the score validate printed for the submitted file)
        val = entry.get("_val")
        return self._map(comp, {"test": (entry.get("score"), bool(entry.get("valid"))),
                                "val": (val, val is not None)})

    def record(self, comp: str, private: dict, val_score=None) -> dict | None:
        got = _written(private or {})
        if got is not None:
            return got
        p = private or {}
        return self._map(comp, {"test": (p.get("test_score"), bool(p.get("test_valid"))),
                                "val": (val_score, V.to_score(val_score) is not None)})
