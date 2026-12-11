"""MSL accumulating lab runner (docs/accum/DESIGN.md): one task, many experiments, each a fresh-context OpenHands
conversation (a sub-agent).

Installed in place of harbor's run_agent.py by src.rollout.openhands_agent:LabOpenHandsSDK. Same CLI as harbor's
runner (--instruction, --logs-dir, --trajectory-path). A round = LAB_PHASES phases (default 2) of LAB_K experiments
(default 4) run in parallel threads, each in its own directory /workspace/exp_<code> and on its own model session
<trial>-p<phase>e<k> (so the forwarder captures each experiment separately). Every phase reads the whole record through
`experiments`: the task's earlier rounds (/var/lib/msl-lab/archive, a read-only snapshot of runs/<run>/records/<task>
mounted by the dispatcher) plus this round's finished experiments (/var/lib/msl-lab/store).

An experiment ends with `experiments submit` (one record: its submission, validation score, code, write-up), or
without (the runner writes a `no-submission` record). Records and submissions are copied to <logs>/records/<id>/ and
<logs>/submissions/<tag>.csv: the verifier grades every submission on the test split, the dispatcher merges the
records into the task's persistent record.

Env: LLM_MODEL, LLM_API_KEY, LLM_BASE_URL (.../sessions/<trial>/v1), LLM_TIMEOUT, LLM_TEMPERATURE, LAB_PHASES (2),
LAB_K (4), LAB_EXP_MAX_ITER (100), LAB_EXP_MAX_SECONDS (5400), LAB_MIN_FIELD_CHARS (20), LAB_VALIDATE_CAP (0 = off),
LAB_KEEP_MAX_MB (200), LAB_CODE_MAX_MB (10), LAB_CODE_FILE_MAX_MB (2), CONDENSER_MAX_EVENTS, CONDENSER_KEEP_FIRST,
TERMINAL_MAX_TIMEOUT.
"""
import secrets
import argparse
import shutil
import subprocess
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from openhands.sdk import LLM, Agent, AgentContext, Conversation, Tool
from openhands.tools.file_editor import FileEditorTool
from openhands.tools.task_tracker import TaskTrackerTool
from openhands.tools.terminal import TerminalTool

LAB_DIR = Path(os.environ.get("LAB_DIR") or "/var/lib/msl-lab")

# The lab prompt is a template, src/rollout/prompts/lab_template.md, with one slot per section of the task's
# instruction.md: {task}, {metric_direction}, {other} (any further sections, e.g. Metric / Submission Format / Dataset of MLE-bench tasks), {workflow}, {rules}. Every slot is
# filled from the task's own section, except {workflow}, which is src/rollout/prompts/lab_workflow.md (its own
# placeholders: {dir}, {minutes}, {direction}); the task's single-agent Workflow is not used. Both files are uploaded
# next to this runner (LabOpenHandsSDK.install); LAB_PROMPT_DIR overrides where they are read from. LAB_WORKFLOW picks
# the {workflow} file: lab_workflow.md (default) or original_workflow.md (the dataset's single-agent Workflow, verbatim).
def _prompt_dir() -> Path:
    for d in (os.environ.get("LAB_PROMPT_DIR"), "/installed-agent", str(Path(__file__).resolve().parent / "prompts")):
        if d and (Path(d) / "lab_template.md").is_file():
            return Path(d)
    raise FileNotFoundError("lab_template.md not found (LAB_PROMPT_DIR, /installed-agent, prompts/)")


def _sections(instruction: str) -> dict[str, str]:
    """instruction.md split at its top-level `# ` headings: {heading in lower case: section text incl. heading}."""
    out: dict[str, str] = {}
    for m in re.finditer(r"(?ms)^# (.+?)\s*$.*?(?=^# |\Z)", instruction):
        out[m.group(1).strip().lower()] = m.group(0).strip()
    return out


def lab_prompt(instruction: str, d: Path) -> str:
    """One experiment's prompt: lab_template.md filled from the task's instruction sections and lab_workflow.md.
    Identical for every phase (only the record's contents differ)."""
    pd = _prompt_dir()
    minutes = max(1, round(float(os.environ.get("LAB_EXP_MAX_SECONDS", "5400")) / 60))
    direction = "lower" if os.environ.get("LAB_LOWER_IS_BETTER") == "1" else "higher"
    wf = os.environ.get("LAB_WORKFLOW") or "lab_workflow.md"  # or original_workflow.md (the task's own)
    workflow = ((pd / wf).read_text().replace("{dir}", str(d)).replace("{minutes}", str(minutes))
                .replace("{direction}", direction)
                .replace("{min_chars}", os.environ.get("LAB_MIN_FIELD_CHARS", "20"))
                .replace("{keep_mb}", os.environ.get("LAB_KEEP_MAX_MB", "200"))
                .replace("{cmd_minutes}", str(max(1, round(float(os.environ.get("TERMINAL_MAX_TIMEOUT") or 1800) / 60)))).strip())
    # Some tasks nest Workflow / Rules as "##" subsections (e.g. nomad2018): promote them so they are replaced too.
    if not re.search(r"(?m)^# Workflow\b", instruction):
        instruction = re.sub(r"(?m)^## (Workflow|Rules)\b", r"# \1", instruction)
    sec = _sections(instruction)
    rules = sec.pop("rules", "")
    rules = re.sub(r"(?ms)^- Keep iterating until.*?(?=^- |\Z)", "", rules)  # single-agent rule; experiments finish
    rules = re.sub(r"\b\d+ hours? in total", f"about {minutes} minutes for this experiment", rules).strip()
    slots = {"{task}": sec.pop("task", ""), "{metric_direction}": sec.pop("metric direction", ""),
             "{workflow}": workflow, "{rules}": rules}
    sec.pop("workflow", None)
    slots["{other}"] = "\n\n".join(sec.values())  # sections the template does not name, kept in their order
    text = (pd / "lab_template.md").read_text()
    for k, v in slots.items():
        text = text.replace(k, v)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return text.replace("/workspace/predictions.csv", f"{d}/predictions.csv")


def make_agent(model, api_key, base_url, exp=None):
    kw = {"model": model, "api_key": api_key, "base_url": base_url, "timeout": float(os.environ.get("LLM_TIMEOUT", "60"))}
    if os.environ.get("LLM_TEMPERATURE"):
        kw["temperature"] = float(os.environ["LLM_TEMPERATURE"])
    llm = LLM(**kw)
    # LAB_EXP in this experiment's own terminal: `experiments`/`validate` credit each record to the experiment that ran
    # it, wherever the submission file is (experiments share one process, so a process-wide env var cannot do this).
    # Each experiment also gets its own temp and cache folders inside its own directory, so siblings running in the
    # same sandbox do not share scratch files (/tmp, ~/.cache). HOME stays shared: packages may live under it.
    env = {"LAB_EXP": exp, "LAB_STAGE": f"/workspace/{exp}/.records", "TMPDIR": f"/workspace/{exp}/.tmp", "XDG_CACHE_HOME": f"/workspace/{exp}/.cache",
           "MPLCONFIGDIR": f"/workspace/{exp}/.cache/matplotlib"} if exp else None
    term = Tool(name=TerminalTool.name, params={"env": env}) if env else Tool(name=TerminalTool.name)
    agent_kwargs = {"llm": llm, "tools": [term, Tool(name=FileEditorTool.name),
                                          Tool(name=TaskTrackerTool.name)],
                    "agent_context": AgentContext(skills=[])}
    if os.environ.get("CONDENSER_MAX_EVENTS"):
        from openhands.sdk.context.condenser import LLMSummarizingCondenser
        agent_kwargs["condenser"] = LLMSummarizingCondenser(
            llm=llm.model_copy(update={"usage_id": "condenser"}), max_size=int(os.environ["CONDENSER_MAX_EVENTS"]),
            keep_first=int(os.environ.get("CONDENSER_KEEP_FIRST", "4")))
    return Agent(**agent_kwargs)


def cap_terminal():
    if os.environ.get("TERMINAL_MAX_TIMEOUT"):
        from openhands.tools.terminal.impl import TerminalExecutor
        cap, run = float(os.environ["TERMINAL_MAX_TIMEOUT"]), TerminalExecutor.__call__

        def capped(self, action, conversation=None):
            if action.timeout is not None and action.timeout > cap:
                action = action.model_copy(update={"timeout": cap})
            return run(self, action, conversation)
        TerminalExecutor.__call__ = capped




def _cli():
    """experiments_cli as a module (installed as /usr/local/bin/experiments; next to this file in the repo)."""
    import importlib.machinery, importlib.util
    for f in (os.environ.get("LAB_CLI"), "/usr/local/bin/experiments", str(Path(__file__).resolve().parent / "experiments_cli.py")):
        if f and Path(f).is_file():
            loader = importlib.machinery.SourceFileLoader("experiments_cli", f)
            spec = importlib.util.spec_from_loader("experiments_cli", loader)
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
            return mod
    raise FileNotFoundError("experiments_cli not found")


def _count_calls(conv) -> int:
    try:
        return sum(1 for ev in conv.state.events if type(ev).__name__ == "ActionEvent")
    except Exception:
        return 0


def run_experiment(tag, d, prompt, model, api_key, root, trial, logs_dir, results):
    """One experiment = one conversation. It ends when the agent submits (`experiments submit` writes d/.submitted;
    a watcher pauses the conversation), stops on its own, or hits LAB_EXP_MAX_SECONDS / LAB_EXP_MAX_ITER. An
    experiment without a submit gets a minimal `no-submission` record. The record is then published."""
    d.mkdir(parents=True, exist_ok=True)
    for sub in (".tmp", ".cache/matplotlib", ".records"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    log = logs_dir / tag
    log.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    status, calls, ended_by = "ok", 0, "agent"
    try:
        agent = make_agent(model, api_key, f"{root}{trial}-{tag}/v1", exp=d.name)
        conv = Conversation(agent=agent, workspace=str(d),
                            max_iteration_per_run=int(os.environ.get("LAB_EXP_MAX_ITER", "100")))
        why = {}

        def stop(reason):
            why.setdefault("r", reason)
            conv.pause()
        timer = threading.Timer(float(os.environ.get("LAB_EXP_MAX_SECONDS", "5400")), stop, args=("time",))
        timer.daemon = True
        timer.start()
        done = threading.Event()

        def watch():  # the submit ends the experiment
            while not done.wait(2.0):
                if (d / ".submitted").exists():
                    stop("submit")
                    return
        threading.Thread(target=watch, daemon=True).start()
        conv.send_message(prompt)
        conv.run()
        done.set()
        timer.cancel()
        ended_by = why.get("r", "agent")
        calls = _count_calls(conv)
        with open(log / "events.jsonl", "w") as fh:
            for ev in conv.state.events:
                try:
                    fh.write(json.dumps({"type": type(ev).__name__, "text": str(ev)[:20000]}) + "\n")
                except Exception:
                    pass
    except Exception as e:  # one experiment failing must not stop the others
        status = f"error: {type(e).__name__}: {e}"[:500]
    secs = round(time.time() - t0)
    submitted = (d / ".submitted").exists()
    if not submitted and not any((d / ".records").glob("*/record.json")):
        try:
            _cli().nosub_record(d, d / ".records", calls, secs)
        except Exception as e:
            print(f"[lab] {tag}: no-submission record failed: {e}", flush=True)
    ids = publish(d, tag, trial, logs_dir)
    results[tag] = {"dir": str(d), "seconds": secs, "status": status, "phase": int(tag[1:].split("e")[0]),
                    "submitted": submitted, "ended_by": ended_by if not submitted else "submit", "calls": calls,
                    "records": ids}
    print(f"[lab] {tag} done in {secs}s ({status}; {'submitted' if submitted else 'no submission'}, "
          f"ended by {results[tag]['ended_by']})", flush=True)


def publish(d: Path, tag: str | None = None, trial: str | None = None, logs_dir: Path | None = None) -> list[str]:
    """Move a finished experiment's staged record (d/.records/<id>/) into the round's store, stamp its publish order,
    and copy it (record + code + kept files + submission) to <logs>/records/<id>/ and its submission to
    <logs>/submissions/<tag>.csv: the logs are synced back, the verifier grades the submissions on the test split and
    the dispatcher merges the records into the task's persistent record."""
    ids = []
    stage = d / ".records"
    if not stage.is_dir():
        return ids
    for r in sorted(stage.iterdir()):
        dest = LAB_DIR / "store" / r.name
        try:
            if not (r.is_dir() and (r / "record.json").is_file()) or dest.exists():
                continue
            rec = json.loads((r / "record.json").read_text())
            rec.update(tag=tag, phase=int(tag[1:].split("e")[0]) if tag else None, round=trial, experiment=d.name)
            (r / "record.json").write_text(json.dumps(rec, indent=1))
            shutil.move(str(r), str(dest))
            _stamp(dest)
            ids.append(r.name)
            if logs_dir is not None:
                shutil.copytree(dest, logs_dir / "records" / r.name, dirs_exist_ok=True)
                sub = dest / str(rec.get("submission") or "")
                if tag and rec.get("status") == "submitted" and sub.is_file():
                    (logs_dir / "submissions").mkdir(parents=True, exist_ok=True)
                    shutil.copy(sub, logs_dir / "submissions" / f"{tag}.csv")
        except Exception as e:
            print(f"[lab] publish {r.name} failed: {e}", flush=True)
    return ids


_SEQ_LOCK = threading.Lock()


def _stamp(dest: Path) -> None:
    """Record publish order: "seq" continues the archive's numbering (LAB_DIR/seq starts at the archive's highest),
    so `experiments list --sort recent` orders the whole record. The dispatcher renumbers at merge."""
    f = dest / "record.json"
    if not f.is_file():
        return
    with _SEQ_LOCK:
        seqf = LAB_DIR / "seq"
        try:
            seq = int(seqf.read_text().strip()) + 1
        except Exception:
            seq = 1
        seqf.write_text(str(seq))
        rec = json.loads(f.read_text())
        rec.update(seq=seq, published_at=round(time.time(), 1))
        (dest / "record.json.tmp").write_text(json.dumps(rec, indent=1))
        os.replace(dest / "record.json.tmp", f)


def _code(taken: set) -> str:
    alphabet = "abcdefghijkmnpqrstuvwxyz23456789"  # no 0/o, 1/l look-alikes
    while True:
        c = "".join(secrets.choice(alphabet) for _ in range(int(os.environ.get("LAB_DIR_CODE_LEN", "16"))))
        if f"exp_{c}" not in taken:
            return c


def phase(n, count, instruction, model, api_key, root, trial, logs_dir, results):
    (LAB_DIR / "phase").write_text(str(n))
    threads = []
    for k in range(1, count + 1):
        # Phases are operationally identical (same prompt, same tools); only the record's contents differ. Directory
        # names are random codes (exp_<16 alphanumerics>: unguessable, and /workspace is unlistable, see
        # LabOpenHandsSDK.install), so neither phase nor order shows and siblings cannot find each other; tags.json
        # maps each code to its session tag p<phase>e<k> for the trainer.
        tags = json.loads((LAB_DIR / "tags.json").read_text()) if (LAB_DIR / "tags.json").exists() else {}
        code = _code(set(tags))
        tag, d = f"p{n}e{k}", Path(f"/workspace/exp_{code}")
        tags[d.name] = tag
        (LAB_DIR / "tags.json").write_text(json.dumps(tags))
        prompt = lab_prompt(instruction, d)
        t = threading.Thread(target=run_experiment, args=(tag, d, prompt, model, api_key, root, trial, logs_dir, results))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()


def _read_records(root: Path) -> list[dict]:
    out = []
    for f in sorted(root.glob("*/record.json")):
        try:
            out.append(json.loads(f.read_text()))
        except Exception:
            pass
    return out


def choose_final(store: list[dict]) -> dict | None:
    """The round's final answer (/workspace/predictions.csv, graded by the verifier like any MLE-bench run): this
    round's submitted record with the best VALIDATION score (MLE-bench lab evals: final = best submitted record)."""
    lower = os.environ.get("LAB_LOWER_IS_BETTER") == "1"
    cands = sorted((r for r in store if r.get("status") == "submitted" and r.get("score") is not None),
                   key=lambda r: r["score"], reverse=not lower)
    for r in cands:
        f = LAB_DIR / "store" / r["id"] / str(r.get("submission"))
        if f.is_file():
            shutil.copy(f, "/workspace/predictions.csv")
            print(f"[lab] final submission: {r['id']} (validation score {r['score']})", flush=True)
            return {"id": r["id"], "tag": r.get("tag"), "score": r["score"]}
    print("[lab] final submission: none (no submitted record)", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--logs-dir", required=True)
    ap.add_argument("--trajectory-path", required=True)
    a = ap.parse_args()
    model, api_key, base_url = os.environ.get("LLM_MODEL"), os.environ.get("LLM_API_KEY"), os.environ.get("LLM_BASE_URL", "")
    m = re.match(r"^(.*/sessions/)([^/]+)/v1/?$", base_url)
    if not (model and api_key and m):
        print(f"lab runner: need LLM_MODEL, LLM_API_KEY and LLM_BASE_URL=.../sessions/<trial>/v1 (got {base_url!r})", file=sys.stderr)
        sys.exit(1)
    root, trial = m.group(1), m.group(2)
    logs_dir = Path(a.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    cap_terminal()
    (LAB_DIR / "store").mkdir(parents=True, exist_ok=True)
    env = os.environ.get
    (LAB_DIR / "config.json").write_text(json.dumps({
        "lower_is_better": env("LAB_LOWER_IS_BETTER") == "1",
        "min_field_chars": int(env("LAB_MIN_FIELD_CHARS") or 20), "validate_cap": int(env("LAB_VALIDATE_CAP") or 0),
        "keep_max_mb": float(env("LAB_KEEP_MAX_MB") or 200), "code_max_mb": float(env("LAB_CODE_MAX_MB") or 10),
        "code_file_max_mb": float(env("LAB_CODE_FILE_MAX_MB") or 2),
        "submission_max_mb": float(env("LAB_SUBMISSION_MAX_MB") or 500)}))
    archive = _read_records(LAB_DIR / "archive")  # earlier rounds (read-only snapshot mounted by the dispatcher)
    try:  # diagnostics: is the archive mount there and readable?
        diag = subprocess.run("id; ls -la /var/lib/msl-lab /var/lib/msl-lab/archive 2>&1 | head -20; "
                              "grep msl-lab /proc/mounts", shell=True, capture_output=True, text=True, timeout=30)
        (logs_dir / "lab_env.txt").write_text(diag.stdout + diag.stderr)
    except Exception:
        pass
    (LAB_DIR / "seq").write_text(str(max([int(r.get("seq") or 0) for r in archive] + [0])))
    P, K = int(env("LAB_PHASES") or 2), int(env("LAB_K") or 4)
    print(f"[lab] trial {trial}: {P} phases x {K} experiments; record holds {len(archive)} earlier experiment(s)", flush=True)
    results: dict = {}
    for n in range(1, P + 1):
        phase(n, K, a.instruction, model, api_key, root, trial, logs_dir, results)
    # Safety net: publish anything still staged (e.g. an experiment thread that died) before the store is read.
    tags = json.loads((LAB_DIR / "tags.json").read_text()) if (LAB_DIR / "tags.json").exists() else {}
    for name, tag in tags.items():
        publish(Path("/workspace") / name, tag, trial, logs_dir)
    store = _read_records(LAB_DIR / "store")
    final = choose_final(store) if env("LAB_FINAL", "best") == "best" else None
    keep = ("id", "seq", "status", "score", "signed", "sha256", "tag")
    Path(a.trajectory_path).write_text(json.dumps({
        "lab": True, "accum": True, "trial": trial, "phases": P, "k": K, "experiments": results, "store": store,
        "archive": [{k: r.get(k) for k in keep} for r in archive], "final": final}, indent=1))
    print(f"[lab] done: {len(results)} experiments, {len(store)} new records "
          f"({sum(r.get('status') == 'submitted' for r in store)} submitted)", flush=True)


if __name__ == "__main__":
    main()
