#!/usr/bin/env python3
"""OPCD lesson builder (prototype): finished lab-v2 records -> lessons text ``c`` per task and per domain, in the layout
``src/lab_credit/opcd.py`` (``ContextDistill``, ``lessons_dir``) reads:

    <out>/tasks/<task>.json      {"id", "scope": "task", "task", "text", "sources": [record ids], "n_records", ...}
    <out>/domains/<domain>.json  {"id", "scope": "domain", "domain", "text", "tasks": [...], ...}
    <out>/manifest.json          {"ids": {"tasks/<task>.json": id, ...}, "built_from": {...}}
    <out>/stats.json             token lengths (with --tokenizer) and counts

The id is a content hash of the text (``opcd.lessons_hash``), so a lesson is versioned by what it says.

Sources: the records each finished trial synced back (``<run>/trials/<trial>/*/agent/records/<id>/record.json``),
which hold only what the agent itself wrote or saw: its hypothesis, summary, details, conclusion, tags, its own
validation score and status.  Never read: grade.json scores, private.json, the task's tests or answers (test scores
stay out of every lessons text).  The one fact taken from outside a record is the metric's direction
(``is_lower_better`` from the trial's grade.json, that key only; ``--lower-better`` overrides), to rank records.

Held-out: ``--holdout-runs r2`` leaves out every trial of those run indices (trial names end in ``r<k>``), so the
O1 gate evaluates on runs whose experience is not in ``c``.

Extractive on purpose (no LLM): the best submitted records by validation score (what worked), the worst and the
no-submission ones (what failed), and the open "next steps" the agent wrote.  A production builder would distill with
an LLM under the same source restrictions; this prototype fixes the format, the provenance and the token budget.

    python scripts/opcd/build_lessons.py --runs RUN_DIR [RUN_DIR ...] --out DIR [--holdout-runs r2]
        [--domain-map tasks.jsonl] [--tokenizer PATH] [--max-tokens 1200] [--top 4] [--bottom 3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ("hypothesis", "summary", "conclusion")
# never let these into a lesson, whatever the agent wrote (defence in depth; the sources hold no test data)
BANNED = re.compile(r"(test[_ -]?score|private\.json|grade\.json|score_key|answers?\.(csv|json)|ground[ _-]?truth|"
                    r"/var/lib/msl-lab|signed=|sig=)", re.I)
# lab mechanics the single-agent student never sees (forks, auto-submit, record ids): dropped sentence by sentence
LAB_JARGON = re.compile(r"(auto-submitted|experiments (submit|fork)|\bfork(ed)?\b|\be[0-9a-f]{10}\b|from (the )?prior "
                        r"experiment|no write-up by the experiment|its last notes)", re.I)
# MLE-bench lite tasks have no domain field: a coarse modality from the records' tags (tbs tasks: --domain-map)
MODALITY = [("vision", {"cnn", "resnet", "efficientnet", "timm", "image", "vit", "convnext", "torchvision", "tta"}),
            ("text", {"tfidf", "bert", "roberta", "deberta", "nlp", "transformer", "text", "char-ngram", "tokenizer",
                      "seq2seq"}),
            ("audio", {"audio", "spectrogram", "mfcc", "librosa"}),
            ("tabular", {"lightgbm", "xgboost", "catboost", "gbdt", "tabular", "feature-engineering", "ridge",
                         "randomforest"})]


def lessons_hash(text: str) -> str:  # = src.lab_credit.opcd.lessons_hash
    return "L" + hashlib.sha256(text.encode()).hexdigest()[:12]


def clip(s: str | None, n: int) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 1].rsplit(" ", 1)[0] + "…"


def clean(s: str) -> str:
    return " ".join(x for x in re.split(r"(?<=[.!?])\s+", s) if not BANNED.search(x) and not LAB_JARGON.search(x))


def task_of(trial: str) -> str:
    return trial.split("__")[0]


def run_of(trial: str) -> str:
    m = re.search(r"(r\d+)$", trial)
    return m.group(1) if m else ""


def load(runs: list[Path], holdout: set[str]) -> tuple[dict[str, list[dict]], dict[str, bool], dict]:
    """task -> records (finished trials only, holdout runs left out); task -> lower is better; provenance."""
    recs: dict[str, dict[str, dict]] = defaultdict(dict)
    lower: dict[str, bool] = {}
    prov = {"runs": [str(r) for r in runs], "trials": [], "skipped_unfinished": [], "holdout": []}
    for run in runs:
        for tdir in sorted((run / "trials").glob("*/")):
            trial = tdir.name
            try:
                res = json.loads((tdir / "result.json").read_text())
            except Exception:
                prov["skipped_unfinished"].append(trial)
                continue
            if not res.get("finished_at"):
                prov["skipped_unfinished"].append(trial)
                continue
            if run_of(trial) in holdout:
                prov["holdout"].append(trial)
                continue
            prov["trials"].append(trial)
            task = task_of(trial)
            for g in tdir.glob("*/verifier/grade.json"):
                try:
                    v = json.loads(g.read_text()).get("is_lower_better")  # that key only
                    if isinstance(v, bool):
                        lower[task] = v
                except Exception:
                    pass
            for f in tdir.glob("*/agent/records/*/record.json"):
                try:
                    d = json.loads(f.read_text())
                except Exception:
                    continue
                keep = {k: d.get(k) for k in ("id", "status", "score", "validated", "tags", "hypothesis", "summary",
                                              "details", "conclusion", "submitted_at", "sha256")}
                keep["trial"] = trial
                recs[task][str(d.get("id"))] = keep
    return {t: list(v.values()) for t, v in recs.items()}, lower, prov


def ok(r: dict) -> bool:
    return r.get("status") == "submitted" and r.get("validated") and isinstance(r.get("score"), (int, float))


def fmt_score(x: float) -> str:
    return f"{x:.5g}"


def next_steps(conclusion: str) -> str | None:
    m = re.search(r"(for future work|next steps?|future work|could try|should try|try next)[:,]?\s*(.*)", conclusion, re.I)
    return clip(m.group(2), 220) if m and m.group(2) else None


def dedupe(good: list[dict]) -> list[dict]:
    """One record per submission (sha256) and per (score, tags): forks that resubmit the best file say nothing new."""
    seen, out = set(), []
    for r in good:
        keys = {("sha", r.get("sha256")) if r.get("sha256") else None, ("st", r["score"], tuple(r.get("tags") or []))}
        keys.discard(None)
        if keys & seen:
            continue
        seen |= keys
        out.append(r)
    return out


def has_text(r: dict) -> bool:
    if str(r.get("summary") or "").startswith("Auto-submitted by the lab"):
        return False
    return bool(clean(clip(r.get("summary") or r.get("hypothesis"), 260)).strip())


def task_text(task: str, rs: list[dict], lower: bool, top: int, bottom: int, budget_chars: int) -> tuple[str, list[str]]:
    good = sorted([r for r in rs if ok(r)], key=lambda r: r["score"], reverse=not lower)
    n_scored = len(good)
    good = dedupe([r for r in good if has_text(r)])
    fails = [r for r in rs if r.get("status") != "submitted"]
    n_val = n_scored
    used: list[str] = []
    out = [f"# Lessons from earlier experiments on this task ({task})",
           f"{len(rs)} earlier experiments: {n_val} submitted with a validation score, {len(fails)} stopped before "
           f"submitting. Scores are on the experiments' own validation split ({'lower' if lower else 'higher'} is "
           "better). They are notes, not instructions: check them against the data."]
    if good:
        out.append("\n## What worked best")
        for r in good[:top]:
            used.append(r["id"])
            tags = ", ".join((r.get("tags") or [])[:6])
            line = f"- val {fmt_score(r['score'])} [{tags}]: {clean(clip(r.get('summary') or r.get('hypothesis'), 260))}"
            concl = clean(clip(r.get("conclusion"), 300))
            out.append(line + (f" Conclusion: {concl}" if concl else ""))
    worst = good[top:][-bottom:] if len(good) > top else []
    if worst or fails:
        out.append("\n## What did not work")
        for r in reversed(worst):
            used.append(r["id"])
            out.append(f"- val {fmt_score(r['score'])}: {clean(clip(r.get('hypothesis') or r.get('summary'), 200))} "
                       f"Conclusion: {clean(clip(r.get('conclusion'), 220))}")
        if fails:
            out.append(f"- {len(fails)} experiments ended without a submission (stopped by the time or step limit "
                       "before writing predictions): write a valid submission early, then improve it.")
    # approach statistics: which tags show up in the top quarter vs the bottom quarter
    if len(good) >= 8:
        q = max(2, len(good) // 4)
        hi = Counter(t for r in good[:q] for t in set(r.get("tags") or []))
        lo = Counter(t for r in good[-q:] for t in set(r.get("tags") or []))
        lead = [t for t, c in hi.most_common(12) if c >= 2 and c > lo.get(t, 0)][:6]
        lag = [t for t, c in lo.most_common(12) if c >= 2 and c > hi.get(t, 0)][:6]
        if lead or lag:
            out.append("\n## Approach statistics")
            if lead:
                out.append(f"- more common in the top quarter of {len(good)} scored experiments: {', '.join(lead)}")
            if lag:
                out.append(f"- more common in the bottom quarter: {', '.join(lag)}")
    ideas = []
    for r in good[:top * 2]:
        s = next_steps(r.get("conclusion") or "")
        if s and s not in ideas:
            ideas.append(clean(s))
    if ideas:
        out.append("\n## Untested ideas the experiments proposed")
        out += [f"- {s}" for s in ideas[:3]]
    text = "\n".join(out)
    while len(text) > budget_chars and len(out) > 3:  # drop from the end until the budget holds
        out.pop()
        text = "\n".join(out)
    return text, used


def modality(rs: list[dict]) -> str:
    c = Counter()
    for r in rs:
        tags = set(r.get("tags") or [])
        for name, keys in MODALITY:
            c[name] += len(tags & keys)
    return c.most_common(1)[0][0] if c and c.most_common(1)[0][1] else "other"


def domain_text(domain: str, tasks: dict[str, list[dict]], lower: dict[str, bool], budget_chars: int) -> str:
    """Domain playbook: for each task the approach that topped it, the tags that lead across the domain's tasks, and
    the failure rate.  Nothing task-specific beyond names and tags."""
    lead, n_tasks, n_rec, n_fail = Counter(), 0, 0, 0
    bests = []
    for task, rs in sorted(tasks.items()):
        good = sorted([r for r in rs if ok(r) and has_text(r)], key=lambda r: r["score"],
                      reverse=not lower.get(task, False))
        n_tasks += 1
        n_rec += len(rs)
        n_fail += sum(1 for r in rs if r.get("status") != "submitted")
        if not good:
            continue
        q = max(1, len(good) // 4)
        for r in good[:q]:
            lead.update(set(r.get("tags") or []))
        b = good[0]
        bests.append(f"- {task}: {clean(clip(b.get('summary') or b.get('hypothesis'), 200))}")
    out = [f"# Lessons from earlier experiments on {domain} tasks",
           f"{n_rec} experiments on {n_tasks} tasks; {n_fail} ({100 * n_fail / max(n_rec, 1):.0f}%) ended without a "
           "submission. They are notes, not instructions.",
           "\n## Approaches most common among each task's top quarter",
           "- " + ", ".join(f"{t} ({c})" for t, c in lead.most_common(12)),
           "\n## General",
           "- Write a valid submission early and keep improving it; experiments that ran out of time lost everything.",
           "- Validate on a held-out split of the training data before submitting; prefer the best validated model.",
           "\n## What topped each task"] + bests
    text = "\n".join(out)
    while len(text) > budget_chars and len(out) > 6:
        out.pop()
        text = "\n".join(out)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout-runs", nargs="*", default=[])
    ap.add_argument("--domain-map", type=Path, help="jsonl with task_id/domain (else a modality from the tags)")
    ap.add_argument("--tokenizer", help="HF tokenizer path for token lengths (and the budget)")
    ap.add_argument("--max-tokens", type=int, default=1200, help="per task lessons (chars ~ 3.5 x tokens)")
    ap.add_argument("--domain-max-tokens", type=int, default=1500)
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--bottom", type=int, default=3)
    ap.add_argument("--lower-better", choices=["auto", "yes", "no"], default="auto")
    a = ap.parse_args(argv)

    recs, lower, prov = load(a.runs, set(a.holdout_runs))
    if a.lower_better != "auto":
        lower = {t: a.lower_better == "yes" for t in recs}
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ntok = (lambda s: len(tok.encode("\n\n" + s, add_special_tokens=False))) if tok else (lambda s: round(len(s) / 3.5))

    def fit(make, max_tokens):  # shrink the char budget until the token budget holds
        chars = int(max_tokens * 4)
        while True:
            res = make(chars)
            text = res[0] if isinstance(res, tuple) else res
            if ntok(text) <= max_tokens or chars < 400:
                return res
            chars = int(chars * 0.9)

    out = a.out
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    (out / "domains").mkdir(parents=True, exist_ok=True)
    ids, stats = {}, {"tasks": {}, "domains": {}}
    domains: dict[str, dict[str, list[dict]]] = defaultdict(dict)
    dmap = {}
    if a.domain_map:
        for line in a.domain_map.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                dmap[str(r.get("task_id") or r.get("task") or r.get("name"))] = str(r.get("domain"))
    for task, rs in sorted(recs.items()):
        lb = lower.get(task, False)
        text, used = fit(lambda ch: task_text(task, rs, lb, a.top, a.bottom, ch), a.max_tokens)
        lid = lessons_hash(text.strip())
        dom = dmap.get(task) or modality(rs)
        domains[dom][task] = rs
        (out / "tasks" / f"{task}.json").write_text(json.dumps(
            {"id": lid, "scope": "task", "task": task, "domain": dom, "text": text, "sources": used,
             "n_records": len(rs), "lower_is_better": lb, "builder": "extractive-v0"}, indent=1))
        ids[f"tasks/{task}.json"] = lid
        stats["tasks"][task] = {"id": lid, "records": len(rs), "tokens": ntok(text), "chars": len(text), "domain": dom}
    for dom, tasks in sorted(domains.items()):
        text = fit(lambda ch: domain_text(dom, tasks, lower, ch), a.domain_max_tokens)
        lid = lessons_hash(text.strip())
        (out / "domains" / f"{dom}.json").write_text(json.dumps(
            {"id": lid, "scope": "domain", "domain": dom, "text": text, "tasks": sorted(tasks),
             "builder": "extractive-v0"}, indent=1))
        ids[f"domains/{dom}.json"] = lid
        stats["domains"][dom] = {"id": lid, "tasks": len(tasks), "tokens": ntok(text), "chars": len(text)}
    (out / "manifest.json").write_text(json.dumps({"ids": ids, "built_from": prov, "tokenizer": a.tokenizer}, indent=1))
    tl = sorted(v["tokens"] for v in stats["tasks"].values())
    stats["summary"] = {"tasks": len(tl), "task_tokens_min": tl[0] if tl else 0, "task_tokens_median": tl[len(tl) // 2]
                        if tl else 0, "task_tokens_max": tl[-1] if tl else 0, "trials": len(prov["trials"]),
                        "holdout_trials": len(prov["holdout"]), "unfinished": len(prov["skipped_unfinished"]),
                        "counted_with": "tokenizer" if tok else "chars/3.5"}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats["summary"]))
    print(json.dumps(stats["domains"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
