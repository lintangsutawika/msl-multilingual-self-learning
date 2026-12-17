#!/usr/bin/env python3
"""`experiments`: the lab's record of experiments (MSL accumulating lab, docs/accum/DESIGN.md).

  experiments submit FILE --entry PATH --hypothesis TEXT --summary TEXT --details TEXT --conclusion TEXT
                     [--tags a,b,c] [--keep PATH ...]
        submit FILE (your experiment's predictions) ONCE: validates it, records your experiment in the lab record
        (with your code, the entry point that produced FILE and any --keep files) and ENDS your experiment.
  experiments validate FILE              the same as `validate FILE`: a validation score, nothing is recorded
  experiments list [--sort score|recent] [--limit N] [--tag T ...]   one line per finished experiment
  experiments show ID                    one experiment in full, with the paths of its code and kept files
  experiments best                       the best finished experiment (validation score of its submission)
  experiments tags                       every tag with its number of experiments and their best score
  experiments fork ID                    copy a finished experiment's code and kept files into your folder (fork_ID/)
  experiments candidates                 (selector) the top submitted experiments by validation score, in full
  experiments nominate ID --reason TEXT  (selector) nominate one candidate as the lab's final answer; ends the selection
"""
from __future__ import annotations
import argparse, ast, hashlib, json, os, re, secrets, shutil, subprocess, sys, time
from pathlib import Path

LAB = Path(os.environ.get("LAB_DIR") or "/var/lib/msl-lab")
STORE = LAB / "store"      # this experiment's own record once finished (published by the runner)
ARCHIVE = LAB / "archive"  # the task's finished experiments (root-owned copy of a snapshot of runs/<run>/records/<task>)
# While an experiment runs, its record goes to its own hidden folder (LAB_STAGE, set in its terminal by the runner:
# /workspace/<its folder>/.records). The runner publishes it into STORE when the experiment finishes, so parallel
# siblings never see each other's work in progress.
STAGE = Path(os.environ["LAB_STAGE"]) if os.environ.get("LAB_STAGE") else None
SCORE = re.compile(r"score=([-+0-9.eE]+|nan|inf)\b")
# The grader signs its score line (`score=<s> sig=<hmac16>`); the record keeps that line verbatim as "signed", which
# the trainer verifies with the task's score key. Records without it never count.
SIGNED = re.compile(r"score=(\S+)\s+sig=([0-9a-f]{16})")

DEFAULTS = {"validate": True, "min_field_chars": 20, "validate_cap": 0, "code_file_max_mb": 2.0, "code_max_mb": 10.0,
            "keep_max_mb": 200.0, "submission_max_mb": 500.0, "lower_is_better": False, "list_limit": 20,
            "sel_top_m": 8, "continuous": False, "auto_submit": True, "sel_tagsets": False, "sel_field_chars": 400}
# The selector (docs/labsel/DESIGN.md): a short separate episode that reads the record and nominates ONE of the top
# submitted experiments (by validation score) as the lab's final answer. Its terminal has LAB_SEL_DIR (its own folder,
# where `experiments nominate` writes the .nominated marker the runner watches) and no LAB_EXP / LAB_STAGE.
SEL_DIR = Path(os.environ["LAB_SEL_DIR"]) if os.environ.get("LAB_SEL_DIR") else None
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
PUBLIC = ("id", "seq", "status", "auto_submitted", "score", "self_score", "tags", "system_tags", "hypothesis", "summary", "details", "conclusion",
          "entry", "code", "code_truncated", "kept", "submission")


def cfg() -> dict:
    try:
        return {**DEFAULTS, **json.loads((LAB / "config.json").read_text())}
    except Exception:
        return dict(DEFAULTS)


def lower_is_better() -> bool:
    return bool(cfg().get("lower_is_better"))


def records() -> list[dict]:
    """Every finished experiment: the archive and the store; each with "_dir"."""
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


def validate_on() -> bool:
    return bool(cfg().get("validate", True))


def shown(r: dict):
    """The score a record shows: its signed validation score, or (LAB_VALIDATE=off) the self-reported one. Never a
    test-split score (those stay host-side)."""
    return r.get("score") if r.get("score") is not None else r.get("self_score")


def score_label() -> str:
    return "validation score" if validate_on() else "self-reported validation score (unverified)"


def ranked(rs):
    scored = [r for r in rs if shown(r) is not None]
    rest = sorted((r for r in rs if shown(r) is None), key=lambda r: -(r.get("seq") or 0))
    return sorted(scored, key=shown, reverse=not lower_is_better()) + rest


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


def _size(p: Path, skip: set | None = None) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(q.stat().st_size for q in p.rglob("*")
               if q.is_file() and not q.is_symlink() and not (skip and q.resolve() in skip))


def redundant_keeps(keeps: list[Path], sub: Path | None, code_file_max_mb: float) -> tuple[set, list[str]]:
    """Files given to --keep that the record holds anyway: code (captured automatically: CODE_EXT files up to the
    per-file code cap) and the submitted file (or a byte-identical copy of it). Returns (their resolved paths, one note
    per skipped top-level entry or folder)."""
    sub_r = sub.resolve() if sub is not None else None
    sub_size = sub_r.stat().st_size if sub_r is not None else None
    sub_sha = []

    def why(f: Path) -> str | None:
        r = f.resolve()
        if sub_r is not None and (r == sub_r or (r.stat().st_size == sub_size
                                                   and (sub_sha or sub_sha.append(sha256(sub_r)) or sub_sha)[0] == sha256(r))):
            return "the submitted file (stored with the record already)"
        if f.suffix.lower() in CODE_EXT and f.stat().st_size <= code_file_max_mb * 1e6:
            return "code (all code in your folder is captured automatically)"
        return None
    skip, notes = set(), []
    for k in keeps:
        if k.is_file():
            w = why(k)
            if w:
                skip.add(k.resolve())
                notes.append(f"skipped {k.name}: {w}")
        else:
            n = 0
            for f in k.rglob("*"):
                if f.is_file() and not f.is_symlink() and why(f):
                    skip.add(f.resolve()); n += 1
            if n:
                notes.append(f"skipped {n} file(s) in {k.name}/: code or the submitted file, which the record holds anyway")
    return skip, notes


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


def _copy(src: Path, dst: Path):
    """Copy a file or folder cheaply: a reflink (copy-on-write clone) where the filesystem supports it, else a plain
    copy. Never a hard link: a kept checkpoint that the experiment (or a fork) later rewrites in place would change the
    record's copy too."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["cp", "-R", "--reflink=auto", "--preserve=mode,timestamps", "--", str(src), str(dst)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


FIELD_HINT = {"hypothesis": "the idea you tested and why you expected it to work",
              "summary": "what you did, in a few sentences",
              "details": "model, features, validation scheme, key settings and scores of variants",
              "conclusion": "what you learned and what to try next or avoid"}
PUBLIC_DIR = Path(os.environ.get("LAB_PUBLIC") or "/workspace/public")


def _rows(f: Path) -> int | None:
    """Data rows of a CSV (header excluded); quoted newlines handled for files up to 200 MB."""
    import csv
    try:
        if f.stat().st_size <= 200e6:
            with open(f, newline="", errors="replace") as fh:
                return max(0, sum(1 for _ in csv.reader(fh)) - 1)
        with open(f, "rb") as fh:
            return max(0, sum(b.count(b"\n") for b in iter(lambda: fh.read(1 << 22), b"")) - 1)
    except Exception:
        return None


def check_rows(f: Path) -> list[str]:
    """A submission with fewer rows than sample_submission.csv cannot cover every test row."""
    ref = PUBLIC_DIR / "sample_submission.csv"
    if not ref.is_file():
        return []
    n, m = _rows(f), _rows(ref)
    if n is not None and m is not None and n < m:
        return [f"{f.name} has {n} rows, sample_submission.csv has {m} (one per test row): predict every row of "
                "test.csv, in the format of sample_submission.csv"]
    return []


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
    if SEL_DIR is not None:
        print("validate: not available to the selector: you choose among finished experiments, whose validation scores "
              "are already shown by `experiments candidates`. Nominate one with: experiments nominate ID --reason \"...\"",
              file=sys.stderr)
        return 2
    if not c.get("validate", True):
        print("validate: not available in this lab. Hold out part of the training data (or cross-validate) and score "
              "your predictions with the task's metric yourself; report it with `experiments submit ... --self-score`.",
              file=sys.stderr)
        return 2
    cap = int(c.get("validate_cap") or 0)
    if d is not None and cap > 0 and len(validations(d)) >= cap:
        print(f"validate: refused: this lab allows at most {cap} validations per experiment and you have used all "
              f"{cap}. `experiments submit` is still available (it scores and records the file you submit): "
              "experiments submit FILE --entry SCRIPT --hypothesis ... --summary ... --details ... --conclusion ...",
              file=sys.stderr)
        return 2
    f = Path(a.submission)
    if not f.is_file():
        print(f"validate: no such file: {a.submission}", file=sys.stderr)
        return 2
    out, err, rc, score, signed = grade(f.resolve())
    sys.stdout.write(out); sys.stderr.write(err)
    if d is not None:
        entry = {"t": round(time.time(), 1), "file": str(f.resolve()), "score": score}
        if score is not None and signed is not None and c.get("auto_submit", True):
            # v2 auto-submit: keep the exact bytes that got this signed score (the agent may overwrite the file later)
            try:
                snap = d / ".validated" / f"v{len(validations(d)) + 1}_{f.name}"
                snap.parent.mkdir(parents=True, exist_ok=True)
                _copy(f.resolve(), snap)
                entry.update(signed=signed, sha256=sha256(snap), snap=str(snap))
            except OSError:
                pass
        try:
            with open(d / ".validations.jsonl", "a") as fh:
                fh.write(json.dumps(entry) + "\n")
        except OSError:
            pass
    if cap > 0 and d is not None:
        print(f"(validations used: {len(validations(d))} of {cap})")
    print("(feedback only — nothing recorded; submit once with: experiments submit FILE --entry SCRIPT --hypothesis ... "
          "--summary ... --details ... --conclusion ... --tags a,b; see experiments submit --help)")
    return rc


def cmd_submit(a):
    d, c = exp_dir(), cfg()
    if SEL_DIR is not None:
        print("experiments submit: not available to the selector: you do not run an experiment, you choose one. "
              "List the choices with `experiments candidates` and nominate one with: "
              "experiments nominate ID --reason \"...\"", file=sys.stderr)
        return 2
    if d is None or not os.environ.get("LAB_EXP"):
        print("experiments submit: not inside a lab experiment (no LAB_EXP/LAB_STAGE); only an experiment's own "
              "terminal can submit", file=sys.stderr); return 2
    if (d / ".submitted").exists():
        rid = (d / ".submitted").read_text().strip()
        print(f"experiments submit: already submitted (record ID {rid}); an experiment submits once. Your experiment "
              "is finished: stop here.", file=sys.stderr)
        return 2
    errs = []
    mn = int(c["min_field_chars"])
    if not c.get("validate", True):
        try:
            a.self_score = float(a.self_score)
            if a.self_score != a.self_score or a.self_score in (float("inf"), float("-inf")):
                raise ValueError
        except (TypeError, ValueError):
            errs.append("--self-score is required here (this lab has no validation service): give your own validation result for "
                        "this file as a number on the task's metric, e.g. --self-score 0.8712")
    for k in ("hypothesis", "summary", "details", "conclusion"):
        n = len((getattr(a, k) or "").strip())
        if n < mn:
            errs.append(f"--{k} is {n} chars; write at least {mn}: {FIELD_HINT[k]}")
    sub = Path(a.submission)
    sub = (sub if sub.is_absolute() else Path.cwd() / sub)
    if not sub.is_file():
        errs.append(f"{a.submission}: no such file; give the path of your predictions CSV (relative to the current "
                    f"directory or absolute), e.g. {d}/predictions.csv")
    elif not _inside(sub, d):
        other = next((q for q in [sub.resolve().parent, *sub.resolve().parents] if q.name.startswith("exp_")), None)
        errs.append((f"{a.submission} is in another experiment's folder ({other.name}); " if other else
                     f"{a.submission} is outside your folder; ") + f"submit a file from {d} (write or copy it there)")
    else:
        errs += check_rows(sub)
    entry = Path(a.entry)
    entry_abs = entry if entry.is_absolute() else d / entry
    if not entry_abs.is_file():
        errs.append(f"--entry {a.entry}: no such file in {d}; give the script that produced the file, relative to "
                    "your folder, e.g. --entry train.py")
    elif not _inside(entry_abs, d):
        errs.append(f"--entry {a.entry} is outside your folder; give a script in {d}, relative to it, e.g. --entry train.py")
    keeps, keep_notes, keep_skip = [], [], set()
    for k in a.keep or []:
        kp = Path(k)
        kp = kp if kp.is_absolute() else d / kp
        if not kp.exists():
            errs.append(f"--keep {k}: no such file or folder in {d} (paths are relative to your folder)")
        elif not _inside(kp, d):
            errs.append(f"--keep {k} is outside your folder; keep only files in {d}")
        else:
            keeps.append(kp)
    if keeps:
        # v2: --keep is for checkpoints, cached features/embeddings, out-of-fold predictions. Code is captured anyway
        # and the submitted file is stored already: such files are skipped (and do not count toward the cap).
        keep_skip, keep_notes = redundant_keeps(keeps, sub if sub.is_file() else None, float(c["code_file_max_mb"]))
        keeps = [k for k in keeps if k.resolve() not in keep_skip]
        tot = sum(_size(k, keep_skip) for k in keeps)
        if tot > float(c["keep_max_mb"]) * 1e6:
            errs.append(f"--keep: {tot / 1e6:.0f} MB in total; a record keeps at most {float(c['keep_max_mb']):g} MB: "
                        "keep fewer or smaller files")
    if sub.is_file() and sub.stat().st_size > float(c["submission_max_mb"]) * 1e6:
        errs.append(f"{a.submission} is {sub.stat().st_size / 1e6:.0f} MB; a submission may be at most "
                    f"{float(c['submission_max_mb']):g} MB")
    if errs:
        print("experiments submit: NOT submitted (nothing recorded; fix and run it again):\n  - " + "\n  - ".join(errs),
              file=sys.stderr)
        return 2
    if c.get("validate", True):
        out, err, rc, score, signed = grade(sub.resolve())
        sys.stdout.write(out); sys.stderr.write(err)
    else:  # no validation oracle: the record carries the agent's own (unverified) validation result
        score, signed = None, None
    if c.get("validate", True) and (score is None or signed is None):
        print(f"experiments submit: NOT submitted: {a.submission} did not validate (see the message above); fix the "
              "file (every row of test.csv, in the format of sample_submission.csv) and submit again.", file=sys.stderr)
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
        if k.is_dir() and keep_skip:
            shutil.copytree(k, dst, ignore=lambda src, names: [n for n in names if (Path(src) / n).resolve() in keep_skip], dirs_exist_ok=True)
        else:
            _copy(k, dst)
        kept.append(rel)
    for note in keep_notes:
        print(f"--keep: {note}")
    shutil.copy2(sub, rd / sub.name)
    rec = {"id": rid, "status": "submitted", "experiment": os.environ.get("LAB_EXP"), "score": score,
           "signed": signed, "validated": bool(c.get("validate", True)),
           **({"self_score": a.self_score} if not c.get("validate", True) else {}), "submission": sub.name, "sha256": sha256(sub),
           "submission_path": str(sub.resolve().relative_to(d.resolve())),
           "tags": norm_tags(a.tags), "system_tags": system_tags(rd / "code"),
           "hypothesis": a.hypothesis.strip(), "summary": a.summary.strip(), "details": a.details.strip(),
           "conclusion": a.conclusion.strip(), "entry": entry_rel, "code": code,
           "code_truncated": skipped, "kept": sorted(kept), "validations": len(validations(d)),
           "submitted_at": round(time.time(), 1)}
    (rd / "record.json").write_text(json.dumps(rec, indent=1))
    (d / ".submitted").write_text(rid + "\n")
    print(f"Submitted: your experiment is recorded as {rid} ("
          + (f"validation score {score}" if score is not None else f"self-reported validation score {rec.get('self_score')}")
          + "). Your experiment is now "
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


SCRIPT_EXT = {".py", ".ipynb", ".sh", ".r"}


def best_validated(d: Path, lower: bool | None = None) -> dict | None:
    """The experiment's best validated file (`.validations.jsonl`, metric direction from the lab config): an entry
    with a signed score whose exact bytes are still available (the snapshot taken at validation, or the file itself if
    unchanged). Ties: the latest."""
    lower = lower_is_better() if lower is None else lower
    best = None
    for v in validations(d):
        if v.get("score") is None or not v.get("signed"):
            continue
        src = None
        for cand in (v.get("snap"), v.get("file")):
            if cand and Path(cand).is_file():
                try:
                    if v.get("sha256") is None or sha256(Path(cand)) == v["sha256"]:
                        src = Path(cand)
                        break
                except OSError:
                    pass
        if src is None:
            continue
        if best is None or (v["score"] <= best["score"] if lower else v["score"] >= best["score"]):
            best = {**v, "src": str(src)}
    return best


def latest_script(d: Path) -> str | None:
    """The most recently modified script in the experiment folder (not hidden), relative to it."""
    best = None
    for root, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if not x.startswith(".") and x not in SKIP_DIRS]
        for name in files:
            p = Path(root) / name
            if name.startswith(".") or p.suffix.lower() not in SCRIPT_EXT or p.is_symlink():
                continue
            try:
                m = p.stat().st_mtime
            except OSError:
                continue
            if best is None or m > best[0]:
                best = (m, str(p.relative_to(d)))
    return best[1] if best else None


def auto_submit_record(d: Path, stage: Path, calls: int, seconds: float, reason: str = "time cap",
                       notes: str = "") -> dict | None:
    """LAB_AUTO_SUBMIT (v2): the runner's record for an experiment that ended without `experiments submit` but
    validated at least one file: its best validated file is submitted for it (status submitted, auto_submitted true,
    the signed validation score of exactly those bytes). None if nothing usable was validated (the runner then writes
    the no-submission record)."""
    c = cfg()
    if not c.get("validate", True):
        return None
    v = best_validated(d)
    if v is None:
        return None
    src = Path(v["src"])
    name = Path(v.get("file") or src.name).name
    rid = new_id()
    rd = stage / rid
    rd.mkdir(parents=True, exist_ok=True)
    entry = latest_script(d)
    code, skipped = capture_code(d, rd / "code", float(c["code_file_max_mb"]), float(c["code_max_mb"]), entry=entry)
    _copy(src, rd / name)
    vals = [x for x in validations(d) if x.get("score") is not None]
    hist = ", ".join(f"{Path(x.get('file') or '?').name}={x['score']}" for x in vals)[:600]
    try:
        sub_rel = str(Path(v["file"]).resolve().relative_to(d.resolve()))
    except (KeyError, ValueError, OSError):
        sub_rel = None
    rec = {"id": rid, "status": "submitted", "auto_submitted": True, "auto_reason": reason, "experiment": d.name,
           "score": v["score"], "signed": v["signed"], "validated": True, "submission": name,
           "sha256": sha256(rd / name), "submission_path": sub_rel, "tags": [], "system_tags": system_tags(rd / "code"),
           "hypothesis": "",
           "summary": (f"Auto-submitted by the lab at the {reason}: the experiment did not run `experiments submit`, so "
                       f"its best validated file ({name}, validation score {v['score']}) was submitted for it. No "
                       "write-up by the experiment." + (f" Its last notes: {notes}" if notes else "")),
           "details": f"{len(vals)} validation(s), in order: {hist}; {calls} model calls, {seconds / 60:.0f} minutes.",
           "conclusion": "", "entry": entry, "code": code, "code_truncated": skipped, "kept": [],
           "validations": len(validations(d)), "submitted_at": round(time.time(), 1)}
    (rd / "record.json").write_text(json.dumps(rec, indent=1))
    return rec


def public(r: dict) -> dict:
    """What an experiment sees of a record: never its trial, index t, times, signature or test score."""
    return {k: r[k] for k in PUBLIC if k in r}


def _line(r: dict) -> str:
    seq = f"#{r['seq']}" if r.get("seq") else "#?"
    tags = ", ".join((r.get("tags") or []) + (r.get("system_tags") or []))
    st = "" if r.get("status") == "submitted" else f" [{r.get('status')}]"
    if r.get("auto_submitted"):
        st = " [auto-submitted]"
    text = (f"hypothesis: {str(r.get('hypothesis') or '')[:140]} | conclusion: {str(r.get('conclusion') or '')[:140]}"
            if r.get("status") == "submitted" and not r.get("auto_submitted") else str(r.get("summary") or "")[:200])
    lab = "score" if r.get("score") is not None or r.get("self_score") is None else "self-score"
    return f"{seq:>5}  {r['id']}  {lab}={shown(r)}{st}  tags: {tags or '-'}  | {text}"


def cmd_list(a):
    rs = records()
    want = norm_tags(",".join(a.tag or []))
    if want:
        rs = [r for r in rs if set(want) <= set((r.get("tags") or []) + (r.get("system_tags") or []))]
    if not rs:
        print("No finished experiments" + (f" with tag(s) {', '.join(want)}" if want else " yet") + "."); return 0
    if a.sort == "recent":
        rs = sorted(rs, key=lambda r: r.get("seq") or 0, reverse=True)
        head = "most recent first"
    else:
        rs = ranked(rs)
        head = f"best {score_label()} first ({'lower' if lower_is_better() else 'higher'} is better)"
    n = len(rs)
    lim = n if a.limit == 0 else (a.limit if a.limit is not None else int(cfg()["list_limit"]))
    print(f"{n} finished experiment(s){' with tag(s) ' + ', '.join(want) if want else ''}, {head}"
          + (f"; showing {min(lim, n)} (--limit N for more, 0 = all)" if lim < n else ""))
    for r in rs[:lim]:
        print(_line(r))
    return 0


def _show(r: dict):
    p = public(r)
    if "self_score" in p:
        p["self_score"] = f"{p['self_score']} (self-reported, unverified)"
    print(json.dumps(p, indent=1))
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
    print(f"experiments show: no experiment {a.id}; ids are listed by `experiments list` (e.g. experiments show "
          f"{next((r['id'] for r in records()), 'e3fa9c01d2')})"); return 1


def cmd_best(a):
    rs = [r for r in ranked(records()) if shown(r) is not None]
    if not rs:
        print("No finished experiment with a score yet."); return 0
    _show(rs[0]); return 0


def cmd_tags(a):
    by: dict[str, list] = {}
    for r in records():
        for t in (r.get("tags") or []) + (r.get("system_tags") or []):
            by.setdefault(t, []).append(shown(r))
    if not by:
        print("No tags recorded yet."); return 0
    low = lower_is_better()
    print(f"{len(by)} tag(s): experiments, best {score_label()} ({'lower' if low else 'higher'} is better)")
    for t, sc in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        s = [x for x in sc if x is not None]
        best = (min(s) if low else max(s)) if s else None
        print(f"  {t:<28} {len(sc):>4}  best={best}")
    return 0


def top_m() -> int:
    return max(1, int(cfg().get("sel_top_m") or 8))


def candidates(rs: list[dict] | None = None, m: int | None = None) -> list[dict]:
    """The selector's choices: the top m (LAB_SEL_TOP_M, default 5) SUBMITTED experiments by validation score (the
    self-reported score when LAB_VALIDATE=off), best first; ties broken by seq. Records carry no test score."""
    rs = records() if rs is None else rs
    sub = [r for r in rs if r.get("status") == "submitted" and shown(r) is not None]
    sub = sorted(sub, key=lambda r: r.get("seq") or 0)  # stable tie-break: earlier record first
    rk = ranked(sub)
    m = m or top_m()
    top = rk[:m]
    if cfg().get("sel_tagsets"):  # LAB_SEL_TAGSETS=1: also the best of every other approach (distinct tag set), <= m more
        seen = {tag_key(r) for r in top}
        for r in rk[m:]:
            if len(top) >= 2 * m:
                break
            if tag_key(r) not in seen:
                seen.add(tag_key(r))
                top.append({**r, "_tagset_best": True})
    return top


def tag_key(r: dict) -> tuple:
    """An experiment's approach for LAB_SEL_TAGSETS: its own tags, else its system tags (libraries, cpu/gpu)."""
    return tuple(sorted(r.get("tags") or [])) or ("sys",) + tuple(sorted(r.get("system_tags") or []))


def _cand_block(k: int, r: dict) -> str:
    p = public(r)
    d = Path(r["_dir"])
    lab = "validation score" if r.get("score") is not None else "self-reported validation score (unverified)"
    flags = (" [auto-submitted: no write-up]" if r.get("auto_submitted") else "") + (
        " [best of its tag set]" if r.get("_tagset_best") else "")
    out = [f"[{k}] {r['id']}  {lab}: {shown(r)}  (#{r.get('seq') or '?'}){flags}",
           f"    tags:       {', '.join((p.get('tags') or []) + (p.get('system_tags') or [])) or '-'}"]
    n = int(cfg().get("sel_field_chars") or 400)  # concise: `experiments show ID` prints a record in full
    for f in ("hypothesis", "summary", "details", "conclusion"):
        v = re.sub(r"\s+", " ", str(p.get(f) or "")).strip()
        if v:
            out.append(f"    {f + ':':<11} {v if len(v) <= n else v[:n] + ' …'}")
    if r.get("entry"):
        out.append(f"    entry:      {d / 'code' / r['entry']}")
    if r.get("code"):
        out.append(f"    code:       {d / 'code'}/ ({len(r['code'])} files)")
    if r.get("kept"):
        out.append(f"    kept:       " + ", ".join(str(d / 'keep' / x) for x in r["kept"]))
    if r.get("submission") and (d / r["submission"]).exists():
        out.append(f"    submission: {d / r['submission']}")
    return "\n".join(out)


def cmd_candidates(a):
    cs = candidates()
    n_sub = sum(1 for r in records() if r.get("status") == "submitted")
    if not cs:
        print("No submitted experiment with a score yet: there is nothing to nominate."); return 0
    low = lower_is_better()
    print(f"{len(cs)} candidate(s): the top {top_m()} of {n_sub} submitted experiment(s) by {score_label()} "
          f"({'lower' if low else 'higher'} is better), best first"
          + (", then the best experiment of each other tag set" if cfg().get("sel_tagsets") else "")
          + ". Long fields are shortened (…): `experiments show ID` prints one in full. Nominate one with "
          "`experiments nominate ID --reason \"...\"`.\n")
    print("\n\n".join(_cand_block(k, r) for k, r in enumerate(cs, 1)))
    return 0


def cmd_fork(a):
    """v2: copy a finished experiment's captured code and kept files (e.g. checkpoints) into fork_<ID>/ of the current
    experiment's folder, keeping their relative paths, so this experiment can resume or extend it."""
    d = exp_dir()
    if SEL_DIR is not None or d is None or not os.environ.get("LAB_EXP"):
        print("experiments fork: only an experiment can fork (it copies files into your experiment folder)", file=sys.stderr)
        return 2
    r = next((x for x in records() if x.get("id") == a.id), None)
    if r is None:
        print(f"experiments fork: no experiment {a.id}; ids are listed by `experiments list`", file=sys.stderr)
        return 1
    src = Path(r["_dir"])
    dest = d / f"fork_{a.id}"
    if dest.exists():
        print(f"experiments fork: {dest} exists already (forked before); use it, or remove it to fork again", file=sys.stderr)
        return 2
    dest.mkdir(parents=True)
    n_code = n_keep = 0
    if (src / "code").is_dir():
        _copy_contents(src / "code", dest)
        n_code = len(r.get("code") or [])
    if (src / "keep").is_dir():
        _copy_contents(src / "keep", dest)
        n_keep = len(r.get("kept") or [])
    mb = _size(dest) / 1e6
    print(f"Forked {a.id} into {dest}/ ({n_code} code file(s), {n_keep} kept file(s)/folder(s), {mb:.1f} MB), with "
          f"the paths they had in {a.id}'s folder." + (f" Its entry point: {dest / r['entry']}." if r.get("entry") else "")
          + f" Its {score_label()}: {shown(r)}. Scripts may refer to that experiment's own folder "
          f"(/workspace/{r.get('experiment') or 'exp_...'}): point them at {dest} (or your folder) before running. "
          "Your own experiment continues as usual: validate, then submit a file from your folder.")
    return 0


def _copy_contents(src: Path, dest: Path):
    for x in sorted(src.iterdir()):
        _copy(x, dest / x.name)


def nominated() -> dict | None:
    """The selector's nomination ({"id", "reason", "t"}) or None."""
    try:
        return json.loads((SEL_DIR / ".nominated").read_text()) if SEL_DIR is not None else None
    except Exception:
        return None


def cmd_nominate(a):
    c = cfg()
    if SEL_DIR is None:
        print("experiments nominate: only the selector can nominate (this terminal runs an experiment: finish it with "
              "`experiments submit`, see experiments submit --help)", file=sys.stderr)
        return 2
    prev = nominated()
    if prev is not None:
        print(f"experiments nominate: already nominated {prev.get('id')}; a selector nominates once. The selection is "
              "finished: stop here.", file=sys.stderr)
        return 2
    cs = candidates()
    ids = [r["id"] for r in cs]
    errs = []
    if not cs:
        errs.append("there are no candidates (no submitted experiment with a score): nothing can be nominated")
    elif a.id not in ids:
        known = {r.get("id"): r for r in records()}
        why = ("it is not a submitted experiment" if a.id in known and known[a.id].get("status") != "submitted" else
               f"it is not among the top {top_m()} by {score_label()}" if a.id in known else "no experiment has this id")
        errs.append(f"{a.id} is not a candidate ({why}); nominate one of: {', '.join(ids)} "
                    "(see `experiments candidates`)")
    mn = int(c["min_field_chars"])
    n = len((a.reason or "").strip())
    if n < mn:
        errs.append(f"--reason is {n} chars; write at least {mn}: why this experiment should generalize best to the "
                    "held-out test rows (validation scheme, overfitting signs, agreement with other results)")
    if errs:
        print("experiments nominate: NOT nominated (fix and run it again):\n  - " + "\n  - ".join(errs), file=sys.stderr)
        return 2
    r = next(r for r in cs if r["id"] == a.id)
    (SEL_DIR / ".nominated").write_text(json.dumps({"id": a.id, "reason": a.reason.strip(), "t": round(time.time(), 1)}))
    print(f"Nominated {a.id} (validation score {shown(r)}, rank {ids.index(a.id) + 1} of {len(ids)} candidates). The "
          "selection is now finished: stop here and do not run further commands.")
    return 0


def _hidden(sp):
    """LAB_VALIDATE=off: `experiments validate` still parses (and says it is unavailable) but is not listed."""
    def add(name, **kw):
        kw.pop("help", None)
        p = sp.add_parser(name, **kw)
        sp._choices_actions = [a for a in sp._choices_actions if a.dest != name]
        return p
    return add


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}\n(see `{self.prog} --help` for every option with an example)", file=sys.stderr)
        sys.exit(2)


SUBMIT_HELP = """Submit your experiment ONCE: validates FILE, records your experiment in the lab record (with your code, the
entry point and any --keep files) and ENDS your experiment. A second submit is refused.

FILE must predict every row of /workspace/public/test.csv, in the format of sample_submission.csv, and be in your
own experiment folder. {judged} Every text field needs at least {mn}
characters. A file that does not validate, or any other error, is reported and nothing is recorded: fix it and
submit again.

example:
  experiments submit preds.csv --entry train.py \\
    --hypothesis "LightGBM on target-encoded categoricals beats the one-hot baseline" \\
    --summary "5-fold LightGBM with target encoding of the 6 categoricals; averaged fold models" \\
    --details "lr 0.03, 2000 rounds, early stopping 100, num_leaves 63; CV 0.871, validate 0.868" \\
    --conclusion "Target encoding +0.01 over one-hot; deeper trees overfit. Next: add count features" \\
    --tags gbdt,lightgbm,target-encoding,cv5 --keep features.parquet

--keep is for what later experiments can reuse: model checkpoints, cached features/embeddings, out-of-fold
predictions (they get them with `experiments fork ID`). Not scripts (all code in your folder is captured automatically)
or the submitted file (stored already): those are skipped."""


JUDGED = {False: "Your experiment is judged on the validation score of this file (the score `validate` reports).",
          True: "The lab's final answer is chosen from the submitted experiments and graded on held-out test rows no\n"
                "one sees: submit the version you expect to generalize best."}


SUBMIT_HELP_NOVAL = """Submit your experiment ONCE: records your experiment in the lab record (with your code, the entry point,
any --keep files and your own validation result) and ENDS your experiment. A second submit is refused.

There is no validation service in this lab: hold out part of the training data (or cross-validate), score FILE's
model with the task's metric yourself and report it with --self-score (shown to later experiments as
"self-reported, unverified"). FILE must predict every row of /workspace/public/test.csv, in the format of
sample_submission.csv, and be in your own experiment folder. Your experiment is judged only on this file, graded on
test rows you never see. Every text field needs at least {mn} characters. Any error is reported and nothing is
recorded: fix it and submit again.

example:
  experiments submit preds.csv --entry train.py --self-score 0.868 \\
    --hypothesis "LightGBM on target-encoded categoricals beats the one-hot baseline" \\
    --summary "5-fold LightGBM with target encoding of the 6 categoricals; averaged fold models" \\
    --details "20% stratified holdout + 5-fold CV on the rest; lr 0.03, 2000 rounds, num_leaves 63; CV 0.871" \\
    --conclusion "Target encoding +0.01 over one-hot; deeper trees overfit. Next: add count features" \\
    --tags gbdt,lightgbm,target-encoding,cv5 --keep features.parquet"""


def build_parser():
    c = cfg()
    mn, keep, val = int(c["min_field_chars"]), float(c["keep_max_mb"]), bool(c.get("validate", True))
    lines = """commands (run `experiments COMMAND --help` for details):
  list      one line per finished experiment          e.g. experiments list --sort recent --limit 30 --tag gbdt
  show      one experiment in full + paths of its code e.g. experiments show e3fa9c01d2
  best      the experiment with the best validation score   e.g. experiments best
  tags      every tag: how many experiments, best score       e.g. experiments tags
  fork      copy an experiment's code + kept files (checkpoints) into your folder, to resume or extend it
            e.g. experiments fork e3fa9c01d2   (-> fork_e3fa9c01d2/)
  validate  a validation score for a file; records nothing    e.g. experiments validate preds.csv  (= validate preds.csv)
  submit    record your experiment ONCE; ends it              e.g. experiments submit preds.csv --entry train.py ..."""
    if SEL_DIR is not None:  # the selector: candidates / nominate instead of validate / submit
        lines = "\n".join(l for l in lines.splitlines() if not l.lstrip().startswith(("validate", "submit", "fork", "e.g. experiments fork"))) + """
  candidates  the top submitted experiments, in full          e.g. experiments candidates
  nominate    nominate ONE candidate as the final answer; ends the selection
              e.g. experiments nominate e3fa9c01d2 --reason \"5-fold CV agrees with validate; ...\""""
    if not val:
        lines = "\n".join(l for l in lines.splitlines() if not l.lstrip().startswith("validate")).replace(
            "the best validation score", "the best self-reported score")
    ap = _Parser(prog="experiments", formatter_class=argparse.RawDescriptionHelpFormatter,
                 description="The lab record of this task: every finished experiment on it with its idea, write-up, "
                             + ("validation score" if val else "self-reported validation score (unverified)")
                             + ", code and kept files.", epilog=lines)
    sp = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND", parser_class=_Parser)
    p = sp.add_parser("submit", help="record your experiment once (ends it)", formatter_class=argparse.RawDescriptionHelpFormatter,
                      description=(SUBMIT_HELP if val else SUBMIT_HELP_NOVAL).replace("{mn}", str(mn))
                      .replace("{judged}", JUDGED[bool(c.get("continuous"))]))
    p.add_argument("submission", metavar="FILE", help="your predictions CSV in your own folder, e.g. preds.csv")
    p.add_argument("--entry", required=True, metavar="SCRIPT",
                   help="the script that produced FILE, relative to your experiment folder, e.g. --entry train.py")
    for k, ex in (("hypothesis", "LightGBM on target-encoded categoricals beats one-hot"),
                  ("summary", "5-fold LightGBM with target encoding; averaged fold models"),
                  ("details", "lr 0.03, 2000 rounds, num_leaves 63; CV 0.871, validate 0.868"),
                  ("conclusion", "Target encoding +0.01; deeper trees overfit; next: count features")):
        p.add_argument(f"--{k}", required=True, metavar="TEXT",
                       help=f"{FIELD_HINT[k]} (at least {mn} chars), e.g. --{k} \"{ex}\"")
    p.add_argument("--self-score", dest="self_score", metavar="X", required=not val,
                   help=("your own validation result for FILE on the task's metric (required: this lab has no validation service); "
                         "shown as self-reported, unverified, e.g. --self-score 0.8712") if not val else argparse.SUPPRESS)
    p.add_argument("--tags", default="", metavar="A,B",
                   help="comma-separated tags for the approach (lowercased, spaces -> hyphens), e.g. --tags gbdt,nn,pretrained,feature-eng,cv5")
    p.add_argument("--keep", action="append", metavar="PATH",
                   help=f"a file or folder in your experiment folder to keep with the record for later experiments: "
                        f"model checkpoints, cached features/embeddings, out-of-fold predictions (later experiments "
                        f"get them with `experiments fork ID`). NOT scripts (all your code is captured automatically) "
                        f"or the submitted file (stored already): those are skipped. Repeatable; at most {keep:g} MB "
                        f"in total, e.g. --keep model.pt --keep feats.parquet")
    p.set_defaults(f=cmd_submit)
    p = (sp.add_parser if val else _hidden(sp))("validate", help="a validation score for FILE; records nothing (same as `validate FILE`)",
                      description="Score FILE on the validation set (hidden rows of the test set) and print score=...; "
                                  "feedback only, nothing is recorded.\n\nexample:\n  experiments validate preds.csv",
                      formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("submission", metavar="FILE", help="a predictions CSV (every row of test.csv, sample_submission.csv format)")
    p.add_argument("--hypothesis", help=argparse.SUPPRESS); p.add_argument("--conclusion", help=argparse.SUPPRESS)
    p.set_defaults(f=cmd_validate)
    p = sp.add_parser("list", help="one line per finished experiment", formatter_class=argparse.RawDescriptionHelpFormatter,
                      description="One line per finished experiment: #seq, id, validation score, status, tags, "
                                  "hypothesis and conclusion.\n\nexamples:\n  experiments list\n"
                                  "  experiments list --sort recent --limit 50\n  experiments list --tag gbdt --tag cv5")
    # Lenient spellings (smoke 2026-12-12: an agent ran `--sort best`, got a usage error and concluded the record was
    # empty): best/top/scores -> score, new/newest/latest/time -> recent.
    p.add_argument("--sort", type=lambda v: {"best": "score", "top": "score", "scores": "score", "new": "recent",
                                             "newest": "recent", "latest": "recent", "time": "recent"}.get(v.lower(), v.lower()),
                   choices=("score", "recent"), default="score",
                   help="score = best validation score first (default); recent = newest first, e.g. --sort recent")
    p.add_argument("--limit", type=int, default=None, metavar="N",
                   help=f"how many lines (default {int(c['list_limit'])}, 0 = all), e.g. --limit 50")
    p.add_argument("--tag", action="append", metavar="T", help="only experiments with this tag; repeat to require several, e.g. --tag gbdt")
    p.set_defaults(f=cmd_list)
    p = sp.add_parser("show", help="one experiment in full, with the paths of its code and kept files",
                      description="One experiment in full: hypothesis, summary, details, conclusion, score, tags, and "
                                  "the paths of its entry point, code, kept files and submission (read and reuse them)."
                                  "\n\nexample:\n  experiments show e3fa9c01d2", formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("id", metavar="ID", help="an experiment id from `experiments list`, e.g. e3fa9c01d2")
    p.set_defaults(f=cmd_show)
    sp.add_parser("best", help="the experiment with the best score",
                  description="The finished experiment with the best validation score, in full (like show).\n\n"
                              "example:\n  experiments best", formatter_class=argparse.RawDescriptionHelpFormatter).set_defaults(f=cmd_best)
    sp.add_parser("tags", help="every tag with its number of experiments and best score",
                  description="Every tag (yours and the system's: libraries used, cpu/gpu) with how many experiments "
                              "carry it and their best validation score.\n\nexample:\n  experiments tags",
                  formatter_class=argparse.RawDescriptionHelpFormatter).set_defaults(f=cmd_tags)
    p = (sp.add_parser if SEL_DIR is None else _hidden(sp))(
        "fork", help="copy an experiment's code and kept files into your folder (fork_ID/), to resume or extend it",
        description="Copy a finished experiment's captured code and kept files (e.g. model checkpoints, cached "
                    "features) into a new subfolder fork_ID/ of your experiment folder, with the paths they had, so you "
                    "can resume or extend that experiment (e.g. continue training from its checkpoint). Its scripts may "
                    "refer to its own folder: adjust paths. Your experiment continues as usual.\n\nexample:\n"
                    "  experiments fork e3fa9c01d2", formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("id", metavar="ID", help="an experiment id from `experiments list`, e.g. e3fa9c01d2")
    p.set_defaults(f=cmd_fork)
    m = top_m()
    add = sp.add_parser if SEL_DIR is not None else _hidden(sp)
    add("candidates", help=f"the top {m} submitted experiments by validation score, in full",
        description=f"The selector's choices: the top {m} submitted experiments by {'validation score' if val else 'self-reported validation score'}, best "
                    "first, each with its id, score, tags, hypothesis, summary, details, conclusion and the paths of its "
                    "entry point, code, kept files and submission (read them; `experiments show ID` prints one record "
                    "in full).\n\nexample:\n  experiments candidates",
        formatter_class=argparse.RawDescriptionHelpFormatter).set_defaults(f=cmd_candidates)
    p = add("nominate", help="nominate one candidate as the lab's final answer (ends the selection)",
            description="Nominate ONE candidate (an id from `experiments candidates`) as the experiment whose submitted "
                        "file the lab gives as its final answer, graded on held-out test rows no one sees. Nominating "
                        f"ends the selection; a second nomination is refused. --reason needs at least {mn} characters: "
                        "why this one should generalize best (validation scheme: CV or a single split; overfitting "
                        "signs; agreement with the other experiments' conclusions).\n\nexample:\n"
                        "  experiments nominate e3fa9c01d2 --reason \"5-fold CV 0.871 agrees with validate 0.868; the "
                        "top-scoring e7 used one split and tuned on it\"", formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("id", metavar="ID", help="a candidate id from `experiments candidates`, e.g. e3fa9c01d2")
    p.add_argument("--reason", required=True, metavar="TEXT",
                   help=f"why this candidate should generalize best (at least {mn} chars), e.g. --reason \"CV agrees with validate\"")
    p.set_defaults(f=cmd_nominate)
    if SEL_DIR is not None:  # the selector's --help lists only what it can use (submit/validate still parse, and refuse)
        sp._choices_actions = [x for x in sp._choices_actions if x.dest not in ("submit", "validate")]
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
