"""``credit: opcd``: on-policy context distillation (OPCD) as a platoon credit estimator, ``ContextDistill``.

The design (docs/agents/EXPERIENCE_AND_CREDIT.md section 5): the lab explores and its experience is distilled into
lessons ``c`` (hypotheses, what worked and what failed, per task or per domain, versioned by id).  A single-agent
**student** runs the task WITHOUT ``c``.  The **teacher** is the same model frozen at base weights, given ``c``: it
scores the student's exact tokens ``[c; x; y]`` (prefill only).  Each action token's advantage is

    A_t = -kl_coef * (log p_student(y_t) - log p_teacher(y_t | c, x, y_<t)) [+ reward_coef * (r - baseline)]

which is platoon's built-in ``reverse_kl`` (``platoon.train.credit.reverse_kl``) with the teacher's prompt spliced.  We
reuse its pieces (alignment check, tokenizer check, the workflow's group baselines) and add:

Splicing.  ``c``'s tokens go at the insert point of each row's prompt: ``system_end`` (default; right before the first
``<|im_end|>``, i.e. at the end of the system message, which the OpenHands harness always sends first) or
``user_start`` (right after the first ``<|im_start|>user\\n``, before the task text).  The teacher sequence is the
spliced prompt plus the row's last target token, as ``PolicyView.score`` builds it.  A score at position j is the
logprob of token j+1, so the teacher's scores map back onto the row's targets by dropping the |c| scores that predict
c's own tokens (:func:`unsplice`).  Targets before the insert point are system-prompt tokens (mask 0, never trained).
A row whose prompt does not open with the expected message is never spliced: its advantages are zeroed and counted
(``credit/opcd/unspliceable_rows``).

Lessons.  A ``lessons_dir`` laid out by ``scripts/opcd/build_lessons.py`` (``tasks/<task>.json``,
``domains/<domain>.json``, ``shared.json``, ``manifest.json``; each JSON ``{"id", "scope", "text", ...}``, the id a
content hash of the text), or ``lessons_url`` (the experience service, ``GET /v1/lessons?task=&scope=``).  The scope
(``task``, ``domain``, ``task_or_domain``, ``shared``) picks which.  With a manifest, a lesson whose id differs from
the manifest's is refused (the file changed under the run).  A task without lessons trains nothing: its rows are
zeroed and counted (``credit/opcd/no_context``).  Every row records its lessons id: on the ``TrainingSample``
(``opcd_lessons_id``), in the group's stats, and, with ``credit_log``, in one JSON line per row written at ``settle``
(the datum itself is not stamped by default: whatever key ``loss_fn_inputs`` holds is sent to the Trainer, which
accepts only the keys our loss patch knows; ``stamp_datum`` opts in).

Teachers.  ``teacher: sglang`` POSTs ``teacher_url``/generate ``{input_ids, max_new_tokens 0, return_logprob,
logprob_start_len 0[, top_logprobs_num]}`` to frozen base engines.  ``teacher: policy:<id>`` scores through platoon's
``PolicyView.score`` (a ``policies:`` entry with ``trainable: false``).  Both read token ids, so both score the exact
tokens; they differ in numerics and context (module notes at :data:`TEACHER_NOTES`).  Any failure, timeout, or
misaligned response is ``ScoringFailed``: the group fails alone and trains nothing.

Guards (Inkling's lessons, /Users/lintang/Downloads/inkling-context-distillation.md).  The collapse there came from a
**top-k** reverse-KL loss; the sampled-token advantage here is an unbiased estimate of the full-vocabulary reverse KL,
so that loophole does not apply, but its variance does, and a guard must watch a quantity that is **not** trained:
  - per group (no state): ``max_fwd_kl`` on the sampled forward-KL estimate ``E_s[r log r]``, r = p_T/p_s;
    ``min_student_logprob`` on the mean sampled-token logprob; ``min_topk_cover``, the share of action tokens that
    are in the teacher's top-``teacher_topk`` (SGLang only); ``min_action_tokens`` (a group with fewer trains
    nothing: too little signal);
  - trailing (state, changed in ``settle`` only): ``fwd_kl_factor`` x the trailing mean of the last ``guard_window``
    settled groups, and ``student_logprob_drop`` below their trailing mean;
  - load time (``check``): ``min_batch_groups`` <= ``train.batch_size``, and a set ``train.optimizer.grad_clip_norm``
    when ``require_grad_clip``.
  A trip does what ``guard_action`` says: ``stop`` (raise: the run stops before training the group; the Trainer's
  last checkpoint is the rollback), ``fail_group`` (``ScoringFailed``: the group alone trains nothing), or ``log``.

Imports neither torch nor tinker at module level; platoon's pieces are used when importable, else stand-ins (tests).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Sequence

logger = logging.getLogger(__name__)

try:  # inside platoon: its error types and helpers, so a scoring failure fails the group alone
    from platoon.train.credit.api import CreditEstimatorBase, ScoringFailed
    from platoon.train.credit.group import group_baselines
    from platoon.train.credit.reverse_kl import ReverseKL, same_tokenizer, tokenizer_problem

    HAVE_PLATOON = True
except Exception:  # noqa: BLE001 - outside platoon (tests on a bare python)
    HAVE_PLATOON = False

    class ScoringFailed(RuntimeError):  # type: ignore[no-redef]
        """Stand-in for platoon's ScoringFailed."""

    class CreditEstimatorBase:  # type: ignore[no-redef]
        needs_agents: ClassVar[bool] = False
        reads_spans: ClassVar[bool] = False
        options_schema: ClassVar[Any] = None
        assign_timeout_seconds: float | None = 600.0

        def __init__(self, setup: Any, options: Any = None) -> None:
            self.setup, self.options = setup, options

    ReverseKL = CreditEstimatorBase  # type: ignore[misc,assignment]

    def group_baselines(rewards, valid, leave_one_out=False):  # type: ignore[no-redef]
        """platoon's rule: the mean of the valid members' rewards (leave-one-out: of the others)."""
        good = [r for r, v in zip(rewards, valid) if v]
        out = []
        for r, v in zip(rewards, valid):
            if leave_one_out and v:
                others = len(good) - 1
                out.append((sum(good) - r) / others if others else 0.0)
            else:
                out.append(sum(good) / len(good) if good else 0.0)
        return out

    def same_tokenizer(a, b):  # type: ignore[no-redef]
        return a is b or sorted(a.get_vocab().items()) == sorted(b.get_vocab().items())

    def tokenizer_problem(student_model, teacher_model):  # type: ignore[no-redef]
        return None


IM_START, IM_END = "<|im_start|>", "<|im_end|>"
INSERTS = ("system_end", "user_start")
SCOPES = ("task", "domain", "task_or_domain", "shared")
GUARD_ACTIONS = ("stop", "fail_group", "log")
LOGR_CLIP = 20.0  # |log p_T - log p_s| cap inside the forward-KL estimate (exp overflow; a guard, not a loss)

TEACHER_NOTES = """\
policy:<id> (PolicyView.score): exact ids in, one logprob per target; numerics are whatever serves the frozen policy's
  compute_logprobs.  Our Trainer (miles-tinker) serves the latest weights only and computes logprobs with the training
  backend, so (a) it cannot be the frozen teacher, and (b) at c = {} its logprobs would differ from the sampler's by the
  train/inference mismatch, a bias in every advantage.  Usable only with a second, frozen Tinker-compatible service.
sglang (direct): exact ids in; the same engine kind and kernels as the student's sampler, so at c = {} on base weights
  the teacher reproduces the sampler's logprobs up to prefill-vs-decode numerics: a built-in zero test (zero_test).
  The engine must run the sampler's temperature-1 logprobs (same --enable-deterministic-inference / dtype / TP as the
  sampler for the tightest zero test) and context_length >= longest student call + |c|.  RadixCache shares [sys; c]
  across a task's rows.  Recommended."""


# ------------------------------------------------------------------------------------------------------- options

@dataclass(frozen=True)
class ContextDistillOptions:
    """``credit_options`` under ``credit: opcd``."""

    # teacher: "sglang" (teacher_url) or "policy:<id>" (a frozen policies: entry)
    teacher: str = "sglang"
    teacher_url: str | None = None
    kl_coef: float = 1.0
    reward_coef: float = 0.0
    adv_clip: float | None = None            # clamp each token's advantage to +-adv_clip
    # lessons
    lessons_dir: str | None = None           # build_lessons.py layout
    lessons_url: str | None = None           # experience service base url (GET /v1/lessons?task=&scope=)
    lessons_scope: str = "task"              # task | domain | task_or_domain | shared
    lessons_id: str | None = None            # pin: refuse any lessons whose id is not this one (shared scope) ...
    domain_index: str | None = None          # jsonl with task_id/domain (task -> domain), for domain scopes
    insert: str = "system_end"               # system_end | user_start
    separator: str = "\n\n"                  # text between the prompt and c (system_end) or c and the task (user_start)
    # transport
    concurrency: int = 16                    # teacher calls in flight (per estimator)
    timeout_s: float = 600.0                 # per sglang call
    teacher_context_len: int | None = None   # refuse (fail the group) rows whose spliced length exceeds it
    teacher_topk: int = 0                    # sglang top_logprobs_num (0: off); feeds min_topk_cover
    # guards
    guard_action: str = "stop"
    max_fwd_kl: float | None = None
    min_student_logprob: float | None = None
    min_topk_cover: float | None = None
    min_action_tokens: int = 0
    fwd_kl_factor: float | None = 2.0
    student_logprob_drop: float | None = 0.3
    guard_window: int = 20
    min_batch_groups: int = 0
    require_grad_clip: bool = True
    # records
    credit_log: str | None = None            # JSONL, one line per credited row, written at settle
    stamp_datum: bool = False                # also put the lessons id's int hash in loss_fn_inputs["opcd_lessons"]

    def __post_init__(self) -> None:
        t = self.teacher
        if t != "sglang" and not (isinstance(t, str) and t.startswith("policy:") and len(t) > 7):
            raise ValueError(f"opcd: teacher is 'sglang' or 'policy:<id>', got {t!r}")
        if t == "sglang" and not self.teacher_url:
            raise ValueError("opcd: teacher sglang needs teacher_url")
        if bool(self.lessons_dir) == bool(self.lessons_url):
            raise ValueError("opcd: set exactly one of lessons_dir or lessons_url")
        if self.lessons_scope not in SCOPES:
            raise ValueError(f"opcd: lessons_scope is one of {SCOPES}, got {self.lessons_scope!r}")
        if self.lessons_scope in ("domain", "task_or_domain") and not self.domain_index and not self.lessons_url:
            raise ValueError("opcd: a domain scope over lessons_dir needs domain_index (task -> domain)")
        if self.insert not in INSERTS:
            raise ValueError(f"opcd: insert is one of {INSERTS}, got {self.insert!r}")
        if self.guard_action not in GUARD_ACTIONS:
            raise ValueError(f"opcd: guard_action is one of {GUARD_ACTIONS}, got {self.guard_action!r}")
        for name in ("kl_coef", "reward_coef"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"opcd: {name} is a number, got {v!r}")
        for name in ("adv_clip", "max_fwd_kl", "fwd_kl_factor", "student_logprob_drop", "timeout_s"):
            v = getattr(self, name)
            if v is not None and float(v) <= 0:
                raise ValueError(f"opcd: {name} must be > 0 (or null), got {v!r}")
        if self.min_topk_cover is not None and not 0 < float(self.min_topk_cover) <= 1:
            raise ValueError("opcd: min_topk_cover is in (0, 1]")
        if self.min_topk_cover is not None and (self.teacher != "sglang" or self.teacher_topk < 1):
            raise ValueError("opcd: min_topk_cover needs teacher sglang with teacher_topk >= 1")
        if int(self.concurrency) < 1 or int(self.guard_window) < 1:
            raise ValueError("opcd: concurrency and guard_window must be >= 1")

    @property
    def teacher_policy(self) -> str | None:
        return self.teacher[len("policy:"):] if self.teacher.startswith("policy:") else None


def check_options(options: ContextDistillOptions, ctx: Any) -> None:
    """Load-time check: a policy teacher is a declared frozen policy of the student's tokenizer (reverse_kl's rule);
    the minimum batch and grad clipping guards hold in the train config; lessons_dir exists."""
    cfg = getattr(ctx, "config", None)
    pol = options.teacher_policy
    if pol is not None:
        declared = getattr(cfg, "policies", None) or {}
        if pol == "main":
            raise ValueError("opcd: teacher policy:main is the student; name a frozen policy")
        if pol not in declared:
            raise ValueError(f"opcd: teacher policy {pol!r} is not in policies: ({', '.join(sorted(declared)) or 'none'})")
        if getattr(declared[pol], "trainable", True):
            raise ValueError(f"opcd: policies.{pol} trains; a teacher is frozen (trainable: false)")
        train = getattr(cfg, "train", None)
        if train is not None and (problem := tokenizer_problem(train.model_name, declared[pol].model_name)):
            raise ValueError(f"opcd: policies.{pol}'s {problem}")
    train = getattr(cfg, "train", None)
    if options.min_batch_groups and train is not None:
        bs = int(getattr(train, "batch_size", 0) or 0)
        if bs < options.min_batch_groups:
            raise ValueError(f"opcd: train.batch_size {bs} < min_batch_groups {options.min_batch_groups} (Inkling: "
                             "too little data per step reached the collapse sooner)")
    if options.require_grad_clip and train is not None:
        clip = getattr(getattr(train, "optimizer", None), "grad_clip_norm", None)
        if not clip or float(clip) <= 0:
            raise ValueError("opcd: set train.optimizer.grad_clip_norm (e.g. 1.0), or require_grad_clip: false")
    if options.lessons_dir and not Path(options.lessons_dir).expanduser().is_dir():
        raise ValueError(f"opcd: lessons_dir {options.lessons_dir} is not a directory")


# ------------------------------------------------------------------------------------------------- pure helpers

def find_first(seq: Sequence[int], pattern: Sequence[int], start: int = 0) -> int:
    """Index of the first occurrence of ``pattern`` in ``seq`` at or after ``start``; -1 when absent."""
    n = len(pattern)
    for i in range(start, len(seq) - n + 1):
        if list(seq[i:i + n]) == list(pattern):
            return i
    return -1


def insert_point(prompt: Sequence[int], im_end_id: int, *, insert: str = "system_end",
                 system_head: Sequence[int] = (), user_head: Sequence[int] = ()) -> int:
    """Where ``c`` goes in ``prompt``.  ``system_end``: before the first ``<|im_end|>``, and the prompt must open with
    ``system_head`` (``<|im_start|>system``) when given.  ``user_start``: after the first ``user_head``
    (``<|im_start|>user\\n``).  A ``ValueError`` when the prompt has no such place (never spliced)."""
    if insert == "system_end":
        if system_head and list(prompt[:len(system_head)]) != list(system_head):
            raise ValueError("opcd: the row's prompt does not open with a system message")
        for i, t in enumerate(prompt):
            if t == im_end_id:
                if i < 1:
                    break
                return i
        raise ValueError("opcd: the row's prompt has no <|im_end|> after its first token")
    if insert == "user_start":
        if not user_head:
            raise ValueError("opcd: user_start needs the user head's tokens")
        i = find_first(prompt, user_head)
        if i < 0:
            raise ValueError("opcd: the row's prompt has no user message")
        return i + len(user_head)
    raise ValueError(f"opcd: unknown insert {insert!r}")


def splice(prompt: Sequence[int], at: int, ctx: Sequence[int]) -> list[int]:
    """``prompt[:at] + ctx + prompt[at:]``."""
    return [*prompt[:at], *ctx, *prompt[at:]]


def unsplice(teacher_scores: Sequence[Any], at: int, n_ctx: int, n_targets: int) -> list[Any]:
    """The teacher's per-position values of the spliced sequence (one per position after the first: about token
    j+1) mapped back onto the row's targets.  Target k is token k+1 of the unspliced sequence: tokens before ``at``
    keep their index, later ones move right by n_ctx, so the n_ctx values at positions at-1 .. at+n_ctx-2 (those
    predicting c's own tokens) are dropped.  Works for scores and for top-k lists alike."""
    if len(teacher_scores) != n_targets + n_ctx:
        raise ScoringFailed(f"opcd: teacher gave {len(teacher_scores)} scores for {n_targets} targets + {n_ctx} context")
    if at < 1:
        raise ValueError("opcd: the insertion point must follow at least one token")
    return [*teacher_scores[:at - 1], *teacher_scores[at - 1 + n_ctx:]]


def unsplice_ids(spliced: Sequence[int], at: int, n_ctx: int) -> list[int]:
    """The inverse of :func:`splice` on ids (tests: byte-exactness)."""
    return [*spliced[:at], *spliced[at + n_ctx:]]


def floats(x: Any) -> list[float]:
    if hasattr(x, "to_torch"):
        x = x.to_torch()
    if hasattr(x, "tolist"):
        x = x.tolist()
    if hasattr(x, "data") and not isinstance(x, (list, tuple)):
        x = x.data
    return [float(v) for v in x]


def distill_advantages(student: Sequence[float], teacher: Sequence[float], reward_terms: Sequence[float] | float,
                       kl_coef: float, adv_clip: float | None) -> list[float]:
    """``-kl_coef (s - t) + reward_term`` per token, clamped to ``+-adv_clip``."""
    if isinstance(reward_terms, (int, float)):
        reward_terms = [float(reward_terms)] * len(student)
    out = []
    for s, t, r in zip(student, teacher, reward_terms, strict=True):
        a = -kl_coef * (s - t) + r
        if adv_clip is not None:
            a = max(-adv_clip, min(adv_clip, a))
        out.append(a)
    return out


def kl_stats(student: Sequence[float], teacher: Sequence[float], mask: Sequence[float]) -> dict[str, float]:
    """Sums over action tokens: reverse KL (sampled), its k3 form, the forward KL estimate E_s[r log r], the student's
    and the teacher's sampled-token logprob, and the count."""
    n = rev = k3 = fwd = slp = tlp = higher = 0.0
    for s, t, m in zip(student, teacher, mask, strict=True):
        if m <= 0:
            continue
        lr = max(-LOGR_CLIP, min(LOGR_CLIP, t - s))  # log r, r = p_T / p_s
        r = math.exp(lr)
        n += 1
        rev += s - t
        k3 += (r - 1.0) - lr
        fwd += r * lr
        slp += s
        tlp += t
        higher += t > s
    return {"n": n, "rev": rev, "k3": k3, "fwd": fwd, "slp": slp, "tlp": tlp, "higher": higher}


def lessons_hash(text: str) -> str:
    return "L" + hashlib.sha256(text.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------------------------------- lessons

@dataclass(frozen=True)
class Lessons:
    id: str
    scope: str
    text: str


class LessonStore:
    """Reads lessons once per (task, scope) and keeps them for the run (immutable per run)."""

    def __init__(self, o: ContextDistillOptions) -> None:
        self.o = o
        self.dir = Path(o.lessons_dir).expanduser() if o.lessons_dir else None
        self.manifest: dict[str, str] = {}
        if self.dir is not None and (self.dir / "manifest.json").is_file():
            self.manifest = json.loads((self.dir / "manifest.json").read_text()).get("ids", {})
        self.domains: dict[str, str] = {}
        if o.domain_index:
            for line in Path(o.domain_index).expanduser().read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    tid = r.get("task_id") or r.get("task") or r.get("name")
                    if tid and r.get("domain"):
                        self.domains[str(tid)] = str(r["domain"])
        self._cache: dict[str, Lessons | None] = {}

    def _file(self, rel: str) -> Lessons | None:
        f = self.dir / rel
        if not f.is_file():
            return None
        d = json.loads(f.read_text())
        text = str(d.get("text", "")).strip()
        if not text:
            return None
        lid = str(d.get("id") or lessons_hash(text))
        if lid != lessons_hash(text):
            raise ValueError(f"opcd: {f}: id {lid} is not the hash of its text ({lessons_hash(text)}): edited by hand?")
        want = self.manifest.get(rel)
        if self.manifest and want != lid:
            raise ValueError(f"opcd: {f}: id {lid}, manifest says {want}: lessons changed under the run")
        return Lessons(lid, str(d.get("scope", rel.split("/")[0])), text)

    def _url(self, task: str, scope: str) -> Lessons | None:
        q = urllib.parse.urlencode({"task": task, "scope": scope})
        with urllib.request.urlopen(f"{self.o.lessons_url.rstrip('/')}/v1/lessons?{q}", timeout=60) as r:
            d = json.loads(r.read())
        if not d or not str(d.get("text", "")).strip():
            return None
        text = str(d["text"]).strip()
        return Lessons(str(d.get("id") or lessons_hash(text)), scope, text)

    def get(self, task: str) -> Lessons | None:
        if task in self._cache:
            return self._cache[task]
        scope = self.o.lessons_scope
        found: Lessons | None = None
        if self.o.lessons_url:
            found = self._url(task, scope)
        else:
            dom = self.domains.get(task)
            if scope in ("task", "task_or_domain"):
                found = self._file(f"tasks/{task}.json")
            if found is None and scope in ("domain", "task_or_domain") and dom:
                found = self._file(f"domains/{dom}.json")
            if found is None and scope == "shared":
                found = self._file("shared.json")
        if found is not None and self.o.lessons_id and found.id != self.o.lessons_id:
            raise ValueError(f"opcd: task {task}: lessons {found.id}, pinned lessons_id {self.o.lessons_id}")
        self._cache[task] = found
        return found


# --------------------------------------------------------------------------------------------------- teachers

def sglang_score(url: str, ids: list[int], timeout: float, topk: int = 0) -> tuple[list[float], list[set[int]] | None]:
    """Prompt logprobs of ``ids`` from SGLang /generate (prefill only), one per position after the first, and with
    ``topk`` the teacher's top-k token ids at those positions."""
    body: dict[str, Any] = {"input_ids": ids, "sampling_params": {"max_new_tokens": 0, "temperature": 1.0},
                            "return_logprob": True, "logprob_start_len": 0}
    if topk:
        body["top_logprobs_num"] = int(topk)
    req = urllib.request.Request(url.rstrip("/") + "/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    if isinstance(out, list):
        out = out[0]
    meta = out["meta_info"]
    lps = meta["input_token_logprobs"]  # [[logprob|None, token_id, text?], ...]
    if len(lps) != len(ids):
        raise ScoringFailed(f"opcd: sglang gave {len(lps)} input logprobs for {len(ids)} tokens")
    for k, (e, tid) in enumerate(zip(lps, ids)):
        if isinstance(e, (list, tuple)) and len(e) > 1 and e[1] is not None and int(e[1]) != int(tid):
            raise ScoringFailed(f"opcd: sglang scored token {e[1]} at position {k}, sent {tid}")
    vals = [e[0] if isinstance(e, (list, tuple)) else e for e in lps[1:]]
    if any(v is None for v in vals):
        raise ScoringFailed("opcd: sglang gave no logprob for a scored position")
    tops = None
    if topk:
        raw = meta.get("input_top_logprobs") or []
        if len(raw) != len(ids):
            raise ScoringFailed(f"opcd: sglang gave {len(raw)} top-k lists for {len(ids)} tokens")
        tops = [{int(e[1]) for e in (pos or [])} for pos in raw[1:]]
    return [float(v) for v in vals], tops


class GuardTripped(RuntimeError):
    """A guard tripped under guard_action: stop (the run stops before training the group)."""


# -------------------------------------------------------------------------------------------------- estimator

class ContextDistill(ReverseKL):  # type: ignore[misc,valid-type]
    """``credit: opcd`` (or ``src.lab_credit.opcd:ContextDistill``); the module's docstring."""

    needs_agents: ClassVar[bool] = False
    options_schema: ClassVar[Any] = ContextDistillOptions
    assign_timeout_seconds = None  # each teacher call is bounded instead (timeout_s / the policy's own)
    check = staticmethod(check_options)

    def __init__(self, setup: Any, options: ContextDistillOptions | dict | None = None, *,
                 tokenizer: Any = None, scorer: Any = None) -> None:
        if options is None:
            raise ValueError("opcd: credit_options are required (lessons_dir or lessons_url, teacher)")
        options = ContextDistillOptions(**options) if isinstance(options, dict) else options
        CreditEstimatorBase.__init__(self, setup, options)  # not ReverseKL's: our teacher may be no policy
        o: ContextDistillOptions = self.options
        views = getattr(setup, "policy_views", None) or {}
        if tokenizer is None:
            tokenizer = getattr(views.get("main"), "tokenizer", None)
        if tokenizer is None:
            raise ValueError("opcd: no student tokenizer (setup.policy_views['main'].tokenizer)")
        if o.teacher_policy is not None:
            tv = views.get(o.teacher_policy)
            tt = getattr(tv, "tokenizer", None)
            if tt is not None and not same_tokenizer(tokenizer, tt):
                raise ValueError(f"opcd: policies.{o.teacher_policy}'s tokenizer differs from the student's")
        self.tokenizer = tokenizer
        self._scorer = scorer  # tests: async (seqs) -> [(scores, tops|None)]
        ids = lambda t: list(tokenizer.encode(t, add_special_tokens=False))  # noqa: E731
        im_end = tokenizer.convert_tokens_to_ids(IM_END)
        im_start = tokenizer.convert_tokens_to_ids(IM_START)
        if not isinstance(im_end, int) or im_end < 0 or not isinstance(im_start, int) or im_start < 0:
            raise ValueError("opcd: the tokenizer has no <|im_start|>/<|im_end|> tokens (a ChatML model is assumed)")
        self.im_end_id = int(im_end)
        self.system_head = [int(im_start), *ids("system")]
        self.user_head = [int(im_start), *ids("user\n")]
        self.store = LessonStore(o)
        self._ctx_ids: dict[str, list[int]] = {}
        self._slots: asyncio.Semaphore | None = None
        self._hist: deque[tuple[float, float]] = deque(maxlen=o.guard_window)  # settled groups: (fwd_kl, student_lp)
        self.trips: list[str] = []

    # -- lessons
    def context_ids(self, lessons: Lessons) -> list[int]:
        """``c``'s tokens as spliced: separator + text at system_end, text + separator at user_start."""
        if lessons.id not in self._ctx_ids:
            o = self.options
            s = o.separator + lessons.text if o.insert == "system_end" else lessons.text + o.separator
            self._ctx_ids[lessons.id] = list(self.tokenizer.encode(s, add_special_tokens=False))
        return self._ctx_ids[lessons.id]

    # -- scoring
    async def _score(self, seqs: list[list[int]], datums: list[Any]) -> list[tuple[list[float], list[set[int]] | None]]:
        o = self.options
        if self._scorer is not None:
            try:
                return list(await self._scorer(seqs))
            except ScoringFailed:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ScoringFailed(f"opcd: teacher failed: {type(exc).__name__}: {exc}") from exc
        if o.teacher == "sglang":
            if self._slots is None:
                self._slots = asyncio.Semaphore(o.concurrency)

            async def one(ids: list[int]):
                async with self._slots:
                    try:
                        return await asyncio.to_thread(sglang_score, o.teacher_url, ids, o.timeout_s, o.teacher_topk)
                    except ScoringFailed:
                        raise
                    except Exception as exc:  # noqa: BLE001 - HTTP errors, timeouts, bad JSON
                        raise ScoringFailed(f"opcd: sglang teacher failed: {type(exc).__name__}: {exc}") from exc

            return list(await asyncio.gather(*(one(s) for s in seqs)))
        view = self.setup.policy_views[o.teacher_policy]
        import tinker  # in platoon's process only

        spliced = [tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]), loss_fn_inputs=dict(d.loss_fn_inputs))
                   for ids, d in zip(seqs, datums, strict=True)]
        # PolicyView.score appends the datum's last target itself and checks one score per target: the spliced
        # prompt has n_ctx more positions than the datum's targets, so it returns n_targets + n_ctx scores, which
        # its own length check (sequence length) accepts.
        scores = await view.score(spliced)
        return [(floats(s), None) for s in scores]

    # -- guards
    def _trip(self, why: str, group: Any) -> None:
        msg = f"opcd guard on task {getattr(group, 'task_id', '?')}: {why}"
        self.trips.append(msg)
        group.stats.scalar(**{"credit/opcd/guard_trips": 1.0})
        logger.error(msg)
        if self.options.guard_action == "stop":
            raise GuardTripped(msg)
        if self.options.guard_action == "fail_group":
            raise ScoringFailed(msg)

    def _guards(self, group: Any, fwd: float, slp: float, cover: float | None) -> None:
        o = self.options
        if o.max_fwd_kl is not None and fwd > o.max_fwd_kl:
            self._trip(f"forward KL estimate {fwd:.4f} > max_fwd_kl {o.max_fwd_kl}", group)
        if o.min_student_logprob is not None and slp < o.min_student_logprob:
            self._trip(f"student mean sampled logprob {slp:.4f} < {o.min_student_logprob}", group)
        if o.min_topk_cover is not None and cover is not None and cover < o.min_topk_cover:
            self._trip(f"teacher top-{o.teacher_topk} cover {cover:.4f} < {o.min_topk_cover}", group)
        if len(self._hist) >= o.guard_window:  # trailing: read the settled history, never change it here
            mf = sum(h[0] for h in self._hist) / len(self._hist)
            ms = sum(h[1] for h in self._hist) / len(self._hist)
            if o.fwd_kl_factor is not None and mf > 0 and fwd > o.fwd_kl_factor * mf:
                self._trip(f"forward KL estimate {fwd:.4f} > {o.fwd_kl_factor} x trailing {mf:.4f}", group)
            if o.student_logprob_drop is not None and slp < ms - o.student_logprob_drop:
                self._trip(f"student mean logprob {slp:.4f} < trailing {ms:.4f} - {o.student_logprob_drop}", group)

    @staticmethod
    def _zero(samples: Sequence[Any]) -> None:
        for s in samples:
            s.set_advantages([0.0] * len(floats(s.mask)))

    # -- credit
    async def assign(self, group: Any) -> None:
        samples = group.samples()
        if not samples:
            return
        o: ContextDistillOptions = self.options
        task = str(getattr(group, "task_id", ""))
        lessons = self.store.get(task)
        group._opcd = None  # what settle reads (stays None for a group that trained nothing)
        if lessons is None:
            self._zero(samples)
            group.stats.scalar(**{"credit/opcd/no_context": 1.0})
            return
        ctx = self.context_ids(lessons)
        n_ctx = len(ctx)
        seqs, ats, sampled, masks, keep = [], [], [], [], []
        unspliceable = []
        for sample in samples:
            d = sample.datum
            prompt = [int(t) for t in d.model_input.to_ints()]
            try:
                at = insert_point(prompt, self.im_end_id, insert=o.insert, system_head=self.system_head,
                                  user_head=self.user_head)
            except ValueError:
                unspliceable.append(sample)
                continue
            last = int(floats(d.loss_fn_inputs["target_tokens"])[-1])
            seq = splice(prompt, at, ctx) + [last]
            if o.teacher_context_len and len(seq) > o.teacher_context_len:
                raise ScoringFailed(f"opcd: a spliced row of {len(seq)} tokens exceeds teacher_context_len "
                                    f"{o.teacher_context_len} (|c| = {n_ctx})")
            keep.append(sample)
            seqs.append(seq)
            ats.append(at)
            sampled.append(floats(d.loss_fn_inputs["logprobs"]))
            masks.append(floats(sample.mask))
        if unspliceable:
            self._zero(unspliceable)
            group.stats.scalar(**{"credit/opcd/unspliceable_rows": float(len(unspliceable))})
        if not keep:
            return
        total_actions = sum(sum(1 for m in mk if m > 0) for mk in masks)
        if total_actions < o.min_action_tokens:
            self._zero(keep)
            group.stats.scalar(**{"credit/opcd/below_min_tokens": 1.0})
            return
        t0 = time.monotonic()
        raw = await self._score(seqs, [s.datum for s in keep])
        latency = time.monotonic() - t0
        if len(raw) != len(keep):
            raise ScoringFailed(f"opcd: teacher gave scores of {len(raw)} rows for {len(keep)}")
        teacher, tops = [], []
        for (scores, top), at, st in zip(raw, ats, sampled, strict=True):
            teacher.append(unsplice(scores, at, n_ctx, len(st)))
            tops.append(unsplice(top, at, n_ctx, len(st)) if top is not None else None)
        baselines = self._baselines(group) if o.reward_coef else {}
        agg = {"n": 0.0, "rev": 0.0, "k3": 0.0, "fwd": 0.0, "slp": 0.0, "tlp": 0.0, "higher": 0.0}
        cover_hit = cover_n = 0
        rows = []
        advs_all = []
        for i, (sample, t, s, mk) in enumerate(zip(keep, teacher, sampled, masks, strict=True)):
            if o.reward_coef:
                base = baselines[sample.member]
                rterm = [o.reward_coef * (r - base) for r in floats(sample.advantages)]
            else:
                rterm = 0.0
            advs_all.append(distill_advantages(s, t, rterm, o.kl_coef, o.adv_clip))
            st = kl_stats(s, t, mk)
            for k in agg:
                agg[k] += st[k]
            if tops[i] is not None:
                tgt = floats(sample.datum.loss_fn_inputs["target_tokens"])
                for m, tok, top in zip(mk, tgt, tops[i], strict=True):
                    if m > 0:
                        cover_n += 1
                        cover_hit += int(tok) in top
            rows.append({"member": sample.member, "row": i, "action_tokens": int(st["n"]),
                         "rev_kl": st["rev"] / st["n"] if st["n"] else None,
                         "fwd_kl": st["fwd"] / st["n"] if st["n"] else None, "insert_at": ats[i]})
        n = agg["n"]
        fwd = agg["fwd"] / n if n else 0.0
        slp = agg["slp"] / n if n else 0.0
        cover = cover_hit / cover_n if cover_n else None
        self._guards(group, fwd, slp, cover)  # may raise before any advantage is set
        for sample, a in zip(keep, advs_all, strict=True):
            sample.set_advantages(a)
            sample.opcd_lessons_id = lessons.id
            if o.stamp_datum:
                self._stamp(sample, lessons.id)
        stats = {"credit/opcd/no_context": 0.0, "credit/opcd/context_tokens": float(n_ctx),
                 "credit/opcd/action_tokens": n, "credit/opcd/teacher_latency_s": latency}
        if n:
            stats.update({"credit/opcd/reverse_kl_avg": agg["rev"] / n, "credit/opcd/reverse_kl_k3_avg": agg["k3"] / n,
                          "credit/opcd/forward_kl_est": fwd, "credit/opcd/student_logprob": slp,
                          "credit/opcd/teacher_logprob": agg["tlp"] / n,
                          "credit/opcd/teacher_higher_frac": agg["higher"] / n})
        if cover is not None:
            stats["credit/opcd/teacher_topk_cover"] = cover
        group.stats.scalar(**stats)
        group._opcd = {"task": task, "lessons_id": lessons.id, "scope": lessons.scope, "n_ctx": n_ctx,
                       "fwd_kl": fwd, "student_lp": slp, "action_tokens": n, "topk_cover": cover, "rows": rows}

    @staticmethod
    def _stamp(sample: Any, lid: str) -> None:
        import tinker
        import torch

        h = int(lid[1:9], 16)  # 32 bits of the content hash
        sample.datum.loss_fn_inputs["opcd_lessons"] = tinker.TensorData.from_torch(torch.tensor([h], dtype=torch.int64))

    def _baselines(self, group: Any) -> dict[int, float]:
        members = group.members
        settings = getattr(group, "settings", None)
        b = group_baselines([m.task_reward for m in members], [m.task_reward_valid for m in members],
                            leave_one_out=bool(getattr(settings, "leave_one_out_baseline", False)))
        return {m.index: x for m, x in zip(members, b, strict=True)}

    # -- state (platoon: changed only in settle)
    def settle(self, group: Any) -> None:
        rec = getattr(group, "_opcd", None)
        if not rec:
            return
        if rec["action_tokens"]:
            self._hist.append((float(rec["fwd_kl"]), float(rec["student_lp"])))
        if self.options.credit_log:
            p = Path(self.options.credit_log).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            head = {k: rec[k] for k in ("task", "lessons_id", "scope", "n_ctx")}
            with p.open("a") as f:
                for r in rec["rows"]:
                    f.write(json.dumps({**head, **r, "t": time.time()}) + "\n")

    def state(self) -> dict[str, Any]:
        return {"hist": [list(h) for h in self._hist]}

    def load_state(self, state: dict[str, Any]) -> None:
        self._hist.clear()
        for h in (state or {}).get("hist", []):
            self._hist.append((float(h[0]), float(h[1])))


if HAVE_PLATOON:  # credit: opcd, for an entry whose package imports this module
    try:
        from platoon.train.credit.registry import credit_estimator

        credit_estimator("opcd")(ContextDistill)
    except Exception as exc:  # noqa: BLE001 - registered already (re-import), or an older platoon
        logger.debug("opcd: not registered by name (%s); use src.lab_credit.opcd:ContextDistill", exc)
