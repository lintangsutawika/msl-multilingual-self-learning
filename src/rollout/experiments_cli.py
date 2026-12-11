#!/usr/bin/env python3
"""`experiments`: the lab's shared experiment store (MSL lab runner).

  experiments validate FILE --hypothesis TEXT --conclusion TEXT   validate FILE and record this experiment
  experiments list [--sort score|recent] [--limit N]   finished experiments, best first or newest first
  experiments show ID                    one experiment: hypothesis, conclusion, score, code location
  experiments best                       the best experiment so far
"""
import secrets, argparse, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

LAB = Path("/var/lib/msl-lab")
STORE = LAB / "store"
# While an experiment runs, its records go to its own hidden folder (LAB_STAGE, set in its terminal by the runner:
# /workspace/<its folder>/.records). The runner moves them into STORE when the experiment finishes, so the store
# only ever holds FINISHED experiments: parallel siblings never see each other's work in progress.
STAGE = Path(os.environ["LAB_STAGE"]) if os.environ.get("LAB_STAGE") else STORE
SCORE = re.compile(r"score=([-+0-9.eE]+|nan|inf)\b")
# The grader signs its score line (`score=<s> sig=<hmac16>`); the record keeps that line verbatim as "signed", which
# the trainer verifies with the task's score key (spool_rollout._lab_store). Records without it never count.
SIGNED = re.compile(r"score=(\S+)\s+sig=([0-9a-f]{16})")


def phase() -> int:
    try:
        return int((LAB / "phase").read_text().strip())
    except Exception:
        return 1


def records():
    out = []
    for f in STORE.glob("*/record.json"):
        try:
            out.append(json.loads(f.read_text()))
        except Exception:
            pass
    return out


def lower_is_better() -> bool:
    try:
        return json.loads((LAB / "direction.json").read_text()).get("lower_is_better", False)
    except Exception:
        return False


def ranked(rs):
    scored = [r for r in rs if r.get("score") is not None]
    rest = [r for r in rs if r.get("score") is None]
    return sorted(scored, key=lambda r: r["score"], reverse=not lower_is_better()) + rest


def require_hypothesis() -> bool:
    try:
        return (LAB / "require_hypothesis").read_text().strip() != "0"
    except Exception:
        return False


def cmd_record(a):
    if getattr(a, "output", None) is None and require_hypothesis() and not (a.hypothesis.strip() and a.conclusion.strip()):
        print("experiments validate: give a non-empty --hypothesis (your idea) and --conclusion (what you learned)", file=sys.stderr)
        return 2
    sub = Path(a.submission).resolve()
    if not sub.is_file():
        print(f"experiments: no such file: {a.submission}", file=sys.stderr); return 2
    if getattr(a, "output", None) is not None:  # called by the `validate` wrapper with the grader's output
        class _R: pass
        r = _R(); r.stdout = Path(a.output).read_text(errors="replace"); r.stderr = ""
    else:
        grader = "/usr/local/bin/validate.orig" if Path("/usr/local/bin/validate.orig").exists() else "validate"
        r = subprocess.run([grader, str(sub)], capture_output=True, text=True)
        sys.stdout.write(r.stdout); sys.stderr.write(r.stderr)
    m = SCORE.findall(r.stdout)
    score = float(m[-1]) if m else None
    sm = SIGNED.findall(r.stdout)
    signed = f"score={sm[-1][0]} sig={sm[-1][1]}" if sm else None
    # Credit goes to the experiment that RAN the command (its terminal's LAB_EXP), not to the folder the file is in.
    exp = os.environ.get("LAB_EXP") or (Path.cwd().name if Path.cwd().name.startswith("exp_") else sub.parent.name)
    # The experiment folder the file is in (also from a subfolder such as exp_x/submissions/), else its directory name.
    fexp = next((q.name for q in [sub.parent, *sub.parent.parents] if q.name.startswith("exp_")), sub.parent.name)
    rid = f"{exp}-{secrets.token_hex(3)}"  # random suffix: ids reveal no order
    d = STAGE / rid
    d.mkdir(parents=True, exist_ok=True)
    src = sub.parent
    for f in list(src.glob("*.py")) + list(src.glob("*.md")) + [sub]:
        try:
            # code and notes up to 2 MB; the validated submission always (the round's final answer is chosen from it)
            if f.is_file() and (f == sub or f.stat().st_size < 2_000_000):
                shutil.copy(f, d / f.name)
        except Exception:
            pass
    rec = {"id": rid, "experiment": exp, "tag": _tag(exp), "phase": phase(), "hypothesis": a.hypothesis, "conclusion": a.conclusion,
           "score": score, "signed": signed, "submission": sub.name, "file_experiment": fexp,
           "own_file": fexp == exp, "workdir": str(src), "files": sorted(p.name for p in d.iterdir()),
           "time": time.strftime("%H:%M:%S")}
    (d / "record.json").write_text(json.dumps(rec, indent=1))
    print(f"recorded {rid}: score {score}" if getattr(a, "output", None) is None else f"(lab: recorded as {rid})")
    return 0 if score is not None else 1


def _tag(exp: str):
    try:
        return json.loads((LAB / "tags.json").read_text()).get(exp)
    except Exception:
        return None


def _public(r: dict) -> dict:
    """What an experiment sees of a record: publish order (seq) yes; session tag, phase, raw times and signature no."""
    return {k: v for k, v in r.items() if k not in ("time", "published_at", "phase", "tag", "signed", "own_file", "file_experiment")}


def gate():
    return True  # same tool in every phase; the store holds only experiments that have finished (see STAGE)


def cmd_list(a):
    if not gate(): return 0
    rs = records()
    if not rs:
        print("No finished experiments recorded yet."); return 0
    if getattr(a, "sort", "score") == "recent":
        rs = sorted(rs, key=lambda r: r.get("seq") or 0, reverse=True)
        head = "most recent first"
    else:
        rs = ranked(rs)
        head = f"best score first ({'lower' if lower_is_better() else 'higher'} is better)"
    n = len(rs); lim = getattr(a, "limit", 20) or n
    print(f"{n} finished experiment record(s), {head}" + (f"; showing {min(lim, n)} (--limit N for more)" if lim < n else ""))
    for r in rs[:lim]:
        seq = f"#{r['seq']}" if r.get("seq") else "#?"
        print(f"{seq:>5}  {r['id']}  score={r['score']}  hypothesis: {str(r.get('hypothesis', ''))[:140]}"
              f"  | conclusion: {str(r.get('conclusion', ''))[:120]}")
    return 0


def cmd_show(a):
    if not gate(): return 0
    for r in records():
        if r["id"] == a.id:
            print(json.dumps(_public(r), indent=1)); print(f"code and submission copies: {STORE / r['id']}"); return 0
    print(f"experiments: no experiment {a.id}"); return 1


def cmd_best(a):
    if not gate(): return 0
    rs = [r for r in ranked(records()) if r.get("score") is not None]
    if not rs:
        print("No finished scored experiments yet."); return 0
    r = rs[0]
    print(json.dumps(_public(r), indent=1)); print(f"code and submission copies: {STORE / r['id']}"); return 0


def main():
    ap = argparse.ArgumentParser(prog="experiments", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("validate"); p.add_argument("submission")
    p.add_argument("--hypothesis", required=True); p.add_argument("--conclusion", required=True); p.set_defaults(f=cmd_record)
    p = sp.add_parser("_autorecord"); p.add_argument("submission"); p.add_argument("output")
    p.set_defaults(f=cmd_record, hypothesis="(not stated: plain validate)", conclusion="(not stated)")
    p = sp.add_parser("list", help="finished experiments: --sort score (best first, default) or --sort recent")
    p.add_argument("--sort", choices=("score", "recent"), default="score")
    p.add_argument("--limit", type=int, default=20, help="how many to show (0 = all)")
    p.set_defaults(f=cmd_list)
    p = sp.add_parser("show"); p.add_argument("id"); p.set_defaults(f=cmd_show)
    sp.add_parser("best").set_defaults(f=cmd_best)
    a = ap.parse_args()
    sys.exit(a.f(a))


if __name__ == "__main__":
    main()
