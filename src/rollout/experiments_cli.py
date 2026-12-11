#!/usr/bin/env python3
"""`experiments`: the lab's record of experiments (MSL accumulating lab, docs/accum/DESIGN.md).

  experiments submit FILE --entry PATH --hypothesis TEXT --summary TEXT --details TEXT --conclusion TEXT
                     [--tags a,b,c] [--keep PATH ...]
        submit FILE (your experiment's predictions) ONCE: validates it, records your experiment in the lab record
        (with your code, the entry point that produced FILE and any --keep files) and ENDS your experiment.
  experiments validate FILE              the same as `validate FILE`: a validation score, nothing is recorded
  experiments list [--sort score|recent] [--limit N] [--tag T ...]   one line per recorded experiment
  experiments show ID                    one experiment in full, with the paths of its code and kept files
  experiments best                       the best recorded experiment (validation score of its submission)
  experiments tags                       every tag with its number of experiments and their best score
"""
import argparse, ast, hashlib, json, os, re, secrets, shutil, subprocess, sys, time
from pathlib import Path

LAB = Path(os.environ.get("LAB_DIR") or "/var/lib/msl-lab")
STORE = LAB / "store"      # this round's finished experiments (published by the runner)
ARCHIVE = LAB / "archive"  # earlier rounds' records of this task (read-only snapshot of runs/<run>/records/<task>)
# While an experiment runs, its record goes to its own hidden folder (LAB_STAGE, set in its terminal by the runner:
# /workspace/<its folder>/.records). The runner publishes it into STORE when the experiment finishes, so parallel
# siblings never see each other's work in progress.
STAGE = Path(os.environ["LAB_STAGE"]) if os.environ.get("LAB_STAGE") else None
SCORE = re.compile(r"score=([-+0-9.eE]+|nan|inf)\b")
# The grader signs its score line (`score=<s> sig=<hmac16>`); the record keeps that line verbatim as "signed", which
# the trainer verifies with the task's score key. Records without it never count.
SIGNED = re.compile(r"score=(\S+)\s+sig=([0-9a-f]{16})")

DEFAULTS = {"min_field_chars": 20, "validate_cap": 0, "code_file_max_mb": 2.0, "code_max_mb": 10.0,
            "keep_max_mb": 200.0, "submission_max_mb": 500.0, "lower_is_better": False, "list_limit": 20}
CODE_EXT = {".py", ".sh", ".ipynb", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".r"}
# Order in which code is kept when the per-record cap is reached: programs first, then notes, then configs/outputs.
EXT_RANK = {".py": 0, ".ipynb": 0, ".sh": 0, ".r": 0, ".md": 1, ".txt": 2, ".cfg": 2, ".toml": 2, ".yaml": 2,
            ".yml": 2, ".json": 3}
SKIP_DIRS = {"__pycache__", "node_modules", "catboost_info", "lightning_logs", "wandb", "mlruns", "site-packages"}
# Libraries recognised as system tags (import name -> tag).
LIB_TAGS = {"lightgbm": "lightgbm", "xgboost": "xgboost", "catboost": "catboost", "sklearn": "sklearn",
            "torch": "torch", "torchvision": "torchvision", "tensorflow": "tensorflow", "keras": "keras",
            "transformers": "transformers", "timm": "timm", "optuna": "optuna", "statsmodels": "statsmodels",
            "prophet": "prophet", "sentence_transformers": "sentence-transformers", "cv2": "opencv",
            "jax": "jax", "fastai": "fastai", "polars": "polars", "scipy": "scipy", "tabpfn": "tabpfn",
            "autogluon": "autogluon", "pytorch_lightning": "lightning", "lightning": "lightning",
            "nltk": "nltk", "spacy": "spacy", "gensim": "gensim", "albumentations": "albumentations",
            "librosa": "librosa", "networkx": "networkx", "skimage": "scikit-image", "implicit": "implicit"}
GPU_HINT = re.compile(r"\bcuda\b|\.to\(['\"]cuda|gpu_hist|task_type\s*=\s*['\"]GPU|device\s*=\s*['\"](gpu|cuda)", re.I)
PUBLIC = ("id", "seq", "status", "score", "tags", "system_tags", "hypothesis", "summary", "details", "conclusion",
          "entry", "code", "code_truncated", "kept", "submission")


def cfg() -> dict:
    try:
        return {**DEFAULTS, **json.loads((LAB / "config.json").read_text())}
    except Exception:
        return dict(DEFAULTS)


def lower_is_better() -> bool:
    return bool(cfg().get("lower_is_better"))


def records() -> list[dict]:
    """Every recorded experiment: the archive (earlier rounds) and this round's store; each with "_dir"."""
    out, seen = [], set()
    for root in (STORE, ARCHIVE):
        for f in sorted(root.glob("*/record.json")):
            try:
                r = json.loads(f.read_text())
            except Exception:
                continue
            if r.get("id") in seen:
                continue
            seen.add(r.get("id"))
            r["_dir"] = str(f.parent)
            out.append(r)
    return out


def ranked(rs):
    scored = [r for r in rs if r.get("score") is not None]
    rest = sorted((r for r in rs if r.get("score") is None), key=lambda r: -(r.get("seq") or 0))
    return sorted(scored, key=lambda r: r["score"], reverse=not lower_is_better()) + rest


def norm_tags(raw) -> list[str]:
    out = []
    for t in (raw or "").split(","):
        t = re.sub(r"[^a-z0-9]+", "-", t.strip().lower()).strip("-")[:40]
        if t and t not in out:
            out.append(t)
    return out[:12]


def exp_dir() -> Path | None:
    return STAGE.parent if STAGE else None


def _grader() -> str:
    return "/usr/local/bin/validate.orig" if Path("/usr/local/bin/validate.orig").exists() else "validate"


def grade(f: Path) -> tuple[str, str, int, float | None, str | None]:
    r = subprocess.run([_grader(), str(f)], capture_output=True, text=True)
    m = SCORE.findall(r.stdout)
    sm = SIGNED.findall(r.stdout)
    score = float(m[-1]) if m else None
    if score is not None and score != score:
        score = None
    return r.stdout, r.stderr, r.returncode, score, (f"score={sm[-1][0]} sig={sm[-1][1]}" if sm else None)


# --- code capture --------------------------------------------------------------------------------------------------
def capture_code(src: Path, dest: Path, file_max_mb: float, total_max_mb: float, entry: str | None = None,
                 exclude: set | None = None) -> tuple[list[str], list[str]]:
    """Copy the source files of an experiment folder (recursively) into dest, keeping relative paths.
    Kept: CODE_EXT files up to file_max_mb each, in order entry point, programs, notes, configs, smallest first,
    until total_max_mb. Skipped: hidden files/dirs (.tmp, .cache, .records, ...), __pycache__ & co, data files.
    Returns (kept relative paths, skipped relative paths with the reason)."""
    cands, skipped = [], []
    exclude = exclude or set()
    for root, dirs, files in os.walk(src):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
        for name in files:
            p = Path(root) / name
            rel = str(p.relative_to(src))
            if name.startswith(".") or p.suffix.lower() not in CODE_EXT or rel in exclude or p.is_symlink():
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            if size > file_max_mb * 1e6:
                skipped.append(f"{rel} (over {file_max_mb:g} MB)")
                continue
            cands.append((0 if rel == entry else 1, EXT_RANK.get(p.suffix.lower(), 3), size, rel, p))
    kept, total = [], 0
    for _, _, size, rel, p in sorted(cands):
        if total + size > total_max_mb * 1e6:
            skipped.append(f"{rel} (record code cap {total_max_mb:g} MB)")
            continue
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(p, dest / rel)
        except OSError:
            continue
        kept.append(rel)
        total += size
    return sorted(kept), skipped


def _code_sources(paths: list[Path]) -> list[str]:
    out = []
    for p in paths:
        try:
            if p.suffix.lower() == ".ipynb":
                nb = json.loads(p.read_text(errors="replace"))
                out.append("\n".join("".join(c.get("source", "")) for c in nb.get("cells", [])
                                     if c.get("cell_type") == "code"))
            elif p.suffix.lower() == ".py":
                out.append(p.read_text(errors="replace"))
        except Exception:
            pass
    return out


def system_tags(code_dir: Path) -> list[str]:
    """Libraries the experiment's code imports (among LIB_TAGS) and gpu / cpu: "gpu" if the sandbox has a GPU and
    the code asks for one (cuda, gpu_hist, task_type='GPU', ...)."""
    files = [p for p in code_dir.rglob("*") if p.suffix.lower() in (".py", ".ipynb")]
    mods, gpu = set(), False
    for text in _code_sources(files):
        try:
            tree = ast.parse("\n".join(l for l in text.splitlines() if not l.lstrip().startswith(("!", "%"))))
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    mods.update(a.name.split(".")[0] for a in n.names)
                elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                    mods.add(n.module.split(".")[0])
        except SyntaxError:
            mods.update(re.findall(r"^\s*(?:import|from)\s+([A-Za-z_]\w*)", text, re.M))
        gpu = gpu or bool(GPU_HINT.search(text))
    has_gpu = shutil.which("nvidia-smi") is not None or Path("/dev/nvidia0").exists()
    return sorted({LIB_TAGS[m] for m in mods if m in LIB_TAGS}) + ["gpu" if (gpu and has_gpu) else "cpu"]


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(q.stat().st_size for q in p.rglob("*") if q.is_file() and not q.is_symlink())


def _inside(p: Path, d: Path) -> bool:
    try:
        p.resolve().relative_to(d.resolve())
        return True
    except ValueError:
        return False


def new_id() -> str:
    return "e" + secrets.token_hex(5)


def sha256(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def validations(d: Path) -> list[dict]:
    out = []
    try:
        for line in (d / ".validations.jsonl").read_text().splitlines():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    except OSError:
        pass
    return out


# --- commands ------------------------------------------------------------------------------------------------------
def cmd_validate(a):
    """Plain validate (also `validate FILE` through the wrapper): feedback only, nothing is recorded."""
    d, c = exp_dir(), cfg()
    cap = int(c.get("validate_cap") or 0)
    if d is not None and cap > 0 and len(validations(d)) >= cap:
        print(f"validate: this experiment has used its {cap} validations. Submit your best file with "
              "`experiments submit` (see `experiments --help`).", file=sys.stderr)
        return 2
    f = Path(a.submission)
    if not f.is_file():
        print(f"validate: no such file: {a.submission}", file=sys.stderr)
        return 2
    out, err, rc, score, _ = grade(f.resolve())
    sys.stdout.write(out); sys.stderr.write(err)
    if d is not None:
        try:
            with open(d / ".validations.jsonl", "a") as fh:
                fh.write(json.dumps({"t": round(time.time(), 1), "file": str(f.resolve()), "score": score}) + "\n")
        except OSError:
            pass
    if cap > 0 and d is not None:
        print(f"(validations used: {len(validations(d))} of {cap})")
    return rc


def cmd_submit(a):
    d, c = exp_dir(), cfg()
    if d is None or not os.environ.get("LAB_EXP"):
        print("experiments submit: only inside a lab experiment", file=sys.stderr); return 2
    if (d / ".submitted").exists():
        print("experiments submit: this experiment has already submitted; it is finished. Stop now.", file=sys.stderr)
        return 2
    errs = []
    mn = int(c["min_field_chars"])
    for k in ("hypothesis", "summary", "details", "conclusion"):
        if len((getattr(a, k) or "").strip()) < mn:
            errs.append(f"--{k} must be at least {mn} characters")
    sub = Path(a.submission)
    sub = (sub if sub.is_absolute() else Path.cwd() / sub)
    if not sub.is_file():
        errs.append(f"no such file: {a.submission}")
    elif not _inside(sub, d):
        errs.append(f"submit a file from your own folder {d} (copy it there first)")
    entry = Path(a.entry)
    entry_abs = entry if entry.is_absolute() else d / entry
    if not entry_abs.is_file() or not _inside(entry_abs, d):
        errs.append(f"--entry {a.entry}: no such file in your folder {d} (give the script that produced the file, "
                    "relative to your folder)")
    keeps = []
    for k in a.keep or []:
        kp = Path(k)
        kp = kp if kp.is_absolute() else d / kp
        if not kp.exists() or not _inside(kp, d):
            errs.append(f"--keep {k}: no such file or folder in your folder {d}")
        else:
            keeps.append(kp)
    if keeps:
        tot = sum(_size(k) for k in keeps)
        if tot > float(c["keep_max_mb"]) * 1e6:
            errs.append(f"--keep: {tot / 1e6:.0f} MB in total, over the {float(c['keep_max_mb']):g} MB a record may "
                        "keep; keep fewer or smaller files")
    if sub.is_file() and sub.stat().st_size > float(c["submission_max_mb"]) * 1e6:
        errs.append(f"{a.submission} is over {float(c['submission_max_mb']):g} MB")
    if errs:
        print("experiments submit: not submitted:\n  " + "\n  ".join(errs), file=sys.stderr)
        return 2
    out, err, rc, score, signed = grade(sub.resolve())
    sys.stdout.write(out); sys.stderr.write(err)
    if score is None or signed is None:
        print("experiments submit: the file did not validate (see above), so nothing was submitted. Fix it and "
              "submit again.", file=sys.stderr)
        return 1
    rid = new_id()
    rd = STAGE / rid
    rd.mkdir(parents=True, exist_ok=True)
    entry_rel = str(entry_abs.resolve().relative_to(d.resolve()))
    keep_rel = {str(k.resolve().relative_to(d.resolve())) for k in keeps}
    code, skipped = capture_code(d, rd / "code", float(c["code_file_max_mb"]), float(c["code_max_mb"]),
                                 entry=entry_rel, exclude=keep_rel)
    kept = []
    for k in keeps:
        rel = str(k.resolve().relative_to(d.resolve()))
        dst = rd / "keep" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if k.is_dir() else shutil.copy2)(k, dst)
        kept.append(rel)
    shutil.copy2(sub, rd / sub.name)
    rec = {"id": rid, "status": "submitted", "experiment": os.environ.get("LAB_EXP"), "score": score,
           "signed": signed, "submission": sub.name, "sha256": sha256(sub),
           "submission_path": str(sub.resolve().relative_to(d.resolve())),
           "tags": norm_tags(a.tags), "system_tags": system_tags(rd / "code"),
           "hypothesis": a.hypothesis.strip(), "summary": a.summary.strip(), "details": a.details.strip(),
           "conclusion": a.conclusion.strip(), "entry": entry_rel, "code": code,
           "code_truncated": skipped, "kept": sorted(kept), "validations": len(validations(d)),
           "submitted_at": round(time.time(), 1)}
    (rd / "record.json").write_text(json.dumps(rec, indent=1))
    (d / ".submitted").write_text(rid + "\n")
    print(f"Submitted: your experiment is recorded as {rid} (validation score {score}). Your experiment is now "
          "finished: stop here and do not run further commands.")
    return 0


def nosub_record(d: Path, stage: Path, calls: int, seconds: float) -> dict:
    """The runner's record for an experiment that ended without a submit (status no-submission)."""
    c = cfg()
    rid = new_id()
    rd = stage / rid
    rd.mkdir(parents=True, exist_ok=True)
    code, skipped = capture_code(d, rd / "code", float(c["code_file_max_mb"]), float(c["code_max_mb"]))
    vals = [v for v in validations(d) if v.get("score") is not None]
    last = vals[-1]["score"] if vals else None
    rec = {"id": rid, "status": "no-submission", "experiment": d.name, "score": None, "signed": None,
           "tags": [], "system_tags": system_tags(rd / "code"), "hypothesis": "", "details": "", "conclusion": "",
           "summary": (f"No submission: the experiment ended after {calls} model calls and {seconds / 60:.0f} minutes "
                       f"without `experiments submit`; {len(validations(d))} validations"
                       + (f", last validation score {last}." if last is not None else ".")),
           "entry": None, "code": code, "code_truncated": skipped, "kept": [], "validations": len(validations(d))}
    (rd / "record.json").write_text(json.dumps(rec, indent=1))
    return rec


def public(r: dict) -> dict:
    """What an experiment sees of a record: never phase, session tag, round, times, signature or test score."""
    return {k: r[k] for k in PUBLIC if k in r}


def _line(r: dict) -> str:
    seq = f"#{r['seq']}" if r.get("seq") else "#?"
    tags = ", ".join((r.get("tags") or []) + (r.get("system_tags") or []))
    st = "" if r.get("status") == "submitted" else f" [{r.get('status')}]"
    text = (f"hypothesis: {str(r.get('hypothesis') or '')[:140]} | conclusion: {str(r.get('conclusion') or '')[:140]}"
            if r.get("status") == "submitted" else str(r.get("summary") or "")[:200])
    return f"{seq:>5}  {r['id']}  score={r.get('score')}{st}  tags: {tags or '-'}  | {text}"


def cmd_list(a):
    rs = records()
    want = norm_tags(",".join(a.tag or []))
    if want:
        rs = [r for r in rs if set(want) <= set((r.get("tags") or []) + (r.get("system_tags") or []))]
    if not rs:
        print("No recorded experiments" + (f" with tag(s) {', '.join(want)}" if want else " yet") + "."); return 0
    if a.sort == "recent":
        rs = sorted(rs, key=lambda r: r.get("seq") or 0, reverse=True)
        head = "most recent first"
    else:
        rs = ranked(rs)
        head = f"best validation score first ({'lower' if lower_is_better() else 'higher'} is better)"
    n = len(rs)
    lim = n if a.limit == 0 else (a.limit if a.limit is not None else int(cfg()["list_limit"]))
    print(f"{n} recorded experiment(s){' with tag(s) ' + ', '.join(want) if want else ''}, {head}"
          + (f"; showing {min(lim, n)} (--limit N for more, 0 = all)" if lim < n else ""))
    for r in rs[:lim]:
        print(_line(r))
    return 0


def _show(r: dict):
    print(json.dumps(public(r), indent=1))
    d = Path(r["_dir"])
    print(f"record folder: {d}")
    if r.get("entry"):
        print(f"entry point:   {d / 'code' / r['entry']}")
    if r.get("code"):
        print(f"code:          {d / 'code'}/ ({len(r['code'])} files)")
    if r.get("kept"):
        print(f"kept files:    " + ", ".join(str(d / 'keep' / k) for k in r["kept"]))
    if r.get("submission") and (d / r["submission"]).exists():
        print(f"submission:    {d / r['submission']}")


def cmd_show(a):
    for r in records():
        if r.get("id") == a.id:
            _show(r); return 0
    print(f"experiments: no experiment {a.id}"); return 1


def cmd_best(a):
    rs = [r for r in ranked(records()) if r.get("score") is not None]
    if not rs:
        print("No scored experiments recorded yet."); return 0
    _show(rs[0]); return 0


def cmd_tags(a):
    by: dict[str, list] = {}
    for r in records():
        for t in (r.get("tags") or []) + (r.get("system_tags") or []):
            by.setdefault(t, []).append(r.get("score"))
    if not by:
        print("No tags recorded yet."); return 0
    low = lower_is_better()
    print(f"{len(by)} tag(s): experiments, best validation score ({'lower' if low else 'higher'} is better)")
    for t, sc in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        s = [x for x in sc if x is not None]
        best = (min(s) if low else max(s)) if s else None
        print(f"  {t:<28} {len(sc):>4}  best={best}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="experiments", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("submit", help="submit your experiment's predictions once; ends the experiment")
    p.add_argument("submission")
    p.add_argument("--entry", required=True, help="the script that produced the file, relative to your folder")
    for k in ("hypothesis", "summary", "details", "conclusion"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--tags", default="", help="comma-separated, e.g. lightgbm,target-encoding,feature-selection")
    p.add_argument("--keep", action="append", help="a file or folder (e.g. cached features) to keep with the record")
    p.set_defaults(f=cmd_submit)
    p = sp.add_parser("validate", help="the same as `validate FILE`: a validation score; records nothing")
    p.add_argument("submission")
    p.add_argument("--hypothesis", help=argparse.SUPPRESS); p.add_argument("--conclusion", help=argparse.SUPPRESS)
    p.set_defaults(f=cmd_validate)
    p = sp.add_parser("list", help="recorded experiments: --sort score (best first, default) or --sort recent")
    # Lenient spellings (smoke 2026-12-12: an agent ran `--sort best`, got a usage error and concluded the record was
    # empty): best/top/scores -> score, new/newest/latest/time -> recent.
    p.add_argument("--sort", type=lambda v: {"best": "score", "top": "score", "scores": "score", "new": "recent",
                                             "newest": "recent", "latest": "recent", "time": "recent"}.get(v.lower(), v.lower()),
                   choices=("score", "recent"), default="score")
    p.add_argument("--limit", type=int, default=None, help="how many to show (default 20, 0 = all)")
    p.add_argument("--tag", action="append", help="only experiments with this tag (repeatable)")
    p.set_defaults(f=cmd_list)
    p = sp.add_parser("show"); p.add_argument("id"); p.set_defaults(f=cmd_show)
    sp.add_parser("best").set_defaults(f=cmd_best)
    sp.add_parser("tags").set_defaults(f=cmd_tags)
    a = ap.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
