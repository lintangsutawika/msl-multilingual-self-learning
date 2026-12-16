"""MSL accumulating lab runner, asynchronous (docs/accum/DESIGN.md): one trial = ONE experiment, a fresh-context
OpenHands conversation (a sub-agent) on one task.

Installed in place of harbor's run_agent.py by src.rollout.openhands_agent:LabOpenHandsSDK. Same CLI as harbor's
runner (--instruction, --logs-dir, --trajectory-path). The experiment works in /workspace/exp_<code> on the trial's
own model session (LLM_BASE_URL .../sessions/<trial>/v1) and reads the task's record through `experiments`: every
finished experiment on this task (/var/lib/msl-lab/archive, a root-owned copy of the dispatcher's snapshot of
runs/<run>/records/<task>, taken when this trial started).

It ends with `experiments submit` (one record: its submission, validation score, code, write-up), or without (the
runner writes a `no-submission` record). The record and the submission are copied to <logs>/records/<id>/ and
<logs>/submissions/exp.csv: the verifier grades the submission on the test split, the dispatcher merges the record into
the task's archive as soon as the trial ends.

Env: LLM_MODEL, LLM_API_KEY, LLM_BASE_URL (.../sessions/<trial>/v1), LLM_TIMEOUT, LLM_TEMPERATURE, LAB_EXP_MAX_ITER
(100), LAB_EXP_MAX_SECONDS (5400), LAB_MIN_FIELD_CHARS (20), LAB_VALIDATE_CAP (0 = off), LAB_KEEP_MAX_MB (200),
LAB_CODE_MAX_MB (10), LAB_CODE_FILE_MAX_MB (2), LAB_CPUS (thread caps), CONDENSER_MAX_EVENTS, CONDENSER_KEEP_FIRST,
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


# What an experiment is judged on (lab_workflow.md {judged_note}). Training (SPOOL_LAB_REWARD_SPLIT=val): the reward is
# the validation score of the submitted file. Eval (LAB_CONTINUOUS=1): the lab's final answer is one of the submitted
# files (the selector's nominee, or the best by validation score), graded on held-out test rows.
JUDGED_NOTE = {
    "train": "**Your experiment is judged on the validation score of the file you submit** (the score `validate` reports).",
    "eval": "**The lab's final answer is chosen from the submitted experiments and graded on held-out test rows no one "
            "sees** — submit the version you expect to generalize best.",
}


def lab_prompt(instruction: str, d: Path, seconds: float | None = None) -> str:
    """One experiment's prompt: lab_template.md filled from the task's instruction sections and lab_workflow.md.
    Identical for every experiment (only the record's contents differ), except the time when `seconds` is given."""
    pd = _prompt_dir()
    minutes = max(1, round(float(seconds if seconds is not None else os.environ.get("LAB_EXP_MAX_SECONDS", "5400")) / 60))
    direction = "lower" if os.environ.get("LAB_LOWER_IS_BETTER") == "1" else "higher"
    novalidate = os.environ.get("LAB_VALIDATE", "on") == "off"
    # LAB_VALIDATE=off: no validation oracle; the prompt never mentions `validate` (lab_workflow_noval.md, rules lines
    # about it dropped) and asks agents for their own validation split and a self-reported score.
    wf = os.environ.get("LAB_WORKFLOW") or ("lab_workflow_noval.md" if novalidate else "lab_workflow.md")
    workflow = ((pd / wf).read_text().replace("{dir}", str(d)).replace("{minutes}", str(minutes))
                .replace("{direction}", direction)
                .replace("{min_chars}", os.environ.get("LAB_MIN_FIELD_CHARS", "20"))
                .replace("{keep_mb}", os.environ.get("LAB_KEEP_MAX_MB", "200"))
                .replace("{judged_note}", JUDGED_NOTE["eval" if os.environ.get("LAB_CONTINUOUS") == "1" else "train"])
                .replace("{validate_cap_note}", (f" You can validate at most {int(os.environ['LAB_VALIDATE_CAP'])} times — "
                                                 "choose what to check." if int(os.environ.get("LAB_VALIDATE_CAP") or 0) > 0 else ""))
                .replace("{cmd_minutes}", str(max(1, round(float(os.environ.get("TERMINAL_MAX_TIMEOUT") or 1800) / 60)))).strip())
    # Some tasks nest Workflow / Rules as "##" subsections (e.g. nomad2018): promote them so they are replaced too.
    if not re.search(r"(?m)^# Workflow\b", instruction):
        instruction = re.sub(r"(?m)^## (Workflow|Rules)\b", r"# \1", instruction)
    sec = _sections(instruction)
    rules = sec.pop("rules", "")
    rules = re.sub(r"(?ms)^- Keep iterating until.*?(?=^- |\Z)", "", rules)  # single-agent rule; experiments finish
    rules = re.sub(r"\b\d+ hours? in total", f"about {minutes} minutes for this experiment", rules).strip()
    # The sandbox this experiment really has (one experiment per sandbox: LAB_CPUS / LAB_MEMORY_MB), not the task's.
    if os.environ.get("LAB_CPUS"):
        rules = re.sub(r"\b\d+ CPUs?\b", f"{os.environ['LAB_CPUS']} CPUs", rules)
    if os.environ.get("LAB_MEMORY_MB"):
        rules = re.sub(r"\b\d+ ?GB RAM\b", f"{int(os.environ['LAB_MEMORY_MB']) // 1024} GB RAM", rules)
    if os.environ.get("LAB_CONTINUOUS") == "1":  # MLE-bench Lite rules written for one agent per run
        rules = re.sub(r"(?m)^- Improve on your prior best[^\n]*\n?", "", rules)
        rules = re.sub(r"Only the submitted `?(?:/workspace/)?predictions\.csv`? is graded",
                       "Only the file you submit with `experiments submit` is graded", rules).strip()
        # The answers are not in the sandbox (the validation grader runs on the host), so a warning against reading
        # them is moot; the real risk with internet access is outside solutions/labels (MLE-bench's cheating rule).
        rules = re.sub(r"(?m)^- \*\*Never read or use the hidden answers\*\*[^\n]*\n(?:  [^\n]*\n?)*", "", rules).strip()
        rules += ("\n- Do not look up or use other people's solutions, predictions or labels for this competition (e.g. from "
                  "the internet), and do not hand-label data; use only `/workspace/public/` (installing packages is fine).")
    if novalidate:
        rules = re.sub(r"(?m)^- [^\n]*validat[^\n]*\n?(?:  [^\n]*\n?)*", "", rules).rstrip()
        rules += "\n- The answers and the grader are not accessible to you. Do not look for, read, or reconstruct them."
    slots = {"{task}": sec.pop("task", ""), "{metric_direction}": sec.pop("metric direction", ""),
             "{workflow}": workflow, "{rules}": rules}
    sec.pop("workflow", None)
    slots["{other}"] = "\n\n".join(sec.values())  # sections the template does not name, kept in their order
    text = (pd / "lab_template.md").read_text()
    for k, v in slots.items():
        text = text.replace(k, v)
    if novalidate:  # any other mention (e.g. the task's own sections) of the oracle
        text = re.sub(r"(?m)^[^\n]*`validate[ `][^\n]*\n?", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return text.replace("/workspace/predictions.csv", f"{d}/predictions.csv")


def _thread_env() -> dict:
    """LAB_CPUS (the sandbox's CPU share; hpc-sandbox applies no CPU limit, every pod sees all host cores): cap the
    thread pools of the common libraries (BLAS/OpenMP, joblib/loky, torch, polars) to it, so n_jobs=-1 and friends do
    not oversubscribe a host shared by many experiments."""
    n = os.environ.get("LAB_THREADS") or os.environ.get("LAB_CPUS")  # LAB_THREADS: per-experiment share (continuous)
    if not n:
        return {}
    return {k: n for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_MAX_THREADS",
                           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "LOKY_MAX_CPU_COUNT", "POLARS_MAX_THREADS",
                           "RAYON_NUM_THREADS", "TORCH_NUM_THREADS")}


def make_agent(model, api_key, base_url, exp=None, sel_dir=None):
    kw = {"model": model, "api_key": api_key, "base_url": base_url, "timeout": float(os.environ.get("LLM_TIMEOUT", "60"))}
    if os.environ.get("LLM_TEMPERATURE"):
        kw["temperature"] = float(os.environ["LLM_TEMPERATURE"])
    llm = LLM(**kw)
    # LAB_EXP in this experiment's own terminal: `experiments`/`validate` credit each record to the experiment that ran
    # it, wherever the submission file is (experiments share one process, so a process-wide env var cannot do this).
    # Each experiment also gets its own temp and cache folders inside its own directory, so siblings running in the
    # same sandbox do not share scratch files (/tmp, ~/.cache). HOME stays shared: packages may live under it.
    env = {"LAB_EXP": exp, "LAB_STAGE": f"/workspace/{exp}/.records", "TMPDIR": f"/workspace/{exp}/.tmp", "XDG_CACHE_HOME": f"/workspace/{exp}/.cache",
           "MPLCONFIGDIR": f"/workspace/{exp}/.cache/matplotlib", **_thread_env()} if exp else None
    if sel_dir:  # the selector: `experiments candidates / nominate` (LAB_SEL_DIR), no experiment of its own
        env = {"LAB_SEL_DIR": str(sel_dir), "TMPDIR": f"{sel_dir}/.tmp", "XDG_CACHE_HOME": f"{sel_dir}/.cache",
               "MPLCONFIGDIR": f"{sel_dir}/.cache/matplotlib", **_thread_env()}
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


NUDGE = ("You ended without submitting, so this experiment's work is not in the lab record yet. It has about "
         "{minutes} minutes and {steps} steps left. Continue it: finish testing your idea, then submit once with "
         "`experiments submit <file.csv> --entry <script> --hypothesis \"...\" --summary \"...\" --details \"...\" "
         "--conclusion \"...\" --tags a,b`. If you do not submit, your work is lost to the lab.")


def run_experiment(tag, d, prompt, model, api_key, base_url, trial, logs_dir, results, max_iter=None, max_seconds=None):
    """The experiment = one conversation. It ends when the agent submits (`experiments submit` writes d/.submitted;
    a watcher pauses the conversation), stops on its own, or hits LAB_EXP_MAX_SECONDS / LAB_EXP_MAX_ITER. Without a
    submit it gets a minimal `no-submission` record. The record is then published (store + logs)."""
    d.mkdir(parents=True, exist_ok=True)
    for sub in (".tmp", ".cache/matplotlib", ".records"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    log = logs_dir / tag
    log.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    status, calls, ended_by, nudges = "ok", 0, "agent", 0
    try:
        agent = make_agent(model, api_key, base_url, exp=d.name)
        conv = Conversation(agent=agent, workspace=str(d),
                            max_iteration_per_run=int(max_iter or os.environ.get("LAB_EXP_MAX_ITER", "100")))
        why = {}

        def stop(reason):
            why.setdefault("r", reason)
            conv.pause()
        timer = threading.Timer(float(max_seconds or os.environ.get("LAB_EXP_MAX_SECONDS", "5400")), stop, args=("time",))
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
        # LAB_NUDGES (evals): the agent ended the conversation without submitting while time and steps remain ->
        # tell it what is left and continue the SAME conversation (steps count across continuations).
        cap = int(max_iter or os.environ.get("LAB_EXP_MAX_ITER", "100"))
        t_end = t0 + float(max_seconds or os.environ.get("LAB_EXP_MAX_SECONDS", "5400"))
        while (nudges < int(os.environ.get("LAB_NUDGES") or 0) and "r" not in why
               and not (d / ".submitted").exists()):
            left_s, left_it = t_end - time.time(), cap - _count_calls(conv)
            if left_s < float(os.environ.get("LAB_NUDGE_MIN_SECONDS") or 180) or left_it < int(os.environ.get("LAB_NUDGE_MIN_STEPS") or 5):
                break
            nudges += 1
            print(f"[lab] {tag}: nudge {nudges} (no submission; {left_s / 60:.0f} min, {left_it} steps left)", flush=True)
            try:
                conv.max_iteration_per_run = left_it
            except Exception:
                pass
            conv.send_message(NUDGE.format(minutes=max(1, round(left_s / 60)), steps=left_it))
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
    except Exception as e:  # a crash still leaves a record
        status = f"error: {type(e).__name__}: {e}"[:500]
    secs = round(time.time() - t0)
    submitted = (d / ".submitted").exists()
    if not submitted and not any((d / ".records").glob("*/record.json")):
        try:
            _cli().nosub_record(d, d / ".records", calls, secs)
        except Exception as e:
            print(f"[lab] no-submission record failed: {e}", flush=True)
    ids = publish(d, tag, trial, logs_dir)
    results[tag] = {"dir": str(d), "seconds": secs, "status": status, "submitted": submitted,
                    "ended_by": ended_by if not submitted else "submit", "calls": calls, "records": ids,
                    "nudges": nudges}
    print(f"[lab] experiment done in {secs}s ({status}; {'submitted' if submitted else 'no submission'}, "
          f"ended by {results[tag]['ended_by']})", flush=True)


def publish(d: Path, tag: str | None = None, trial: str | None = None, logs_dir: Path | None = None) -> list[str]:
    """Move the finished experiment's staged record (d/.records/<id>/) into the store and copy it (record + code +
    kept files + submission) to <logs>/records/<id>/ and its submission to <logs>/submissions/<tag>.csv: the logs are
    synced back, the verifier grades the submission on the test split and the dispatcher merges the record into the
    task's archive (assigning its seq)."""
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
            rec.update(tag=tag, trial=trial, experiment=d.name, published_at=round(time.time(), 1))
            (r / "record.json").write_text(json.dumps(rec, indent=1))
            shutil.move(str(r), str(dest))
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


def _code() -> str:
    alphabet = "abcdefghijkmnpqrstuvwxyz23456789"  # no 0/o, 1/l look-alikes
    return "".join(secrets.choice(alphabet) for _ in range(int(os.environ.get("LAB_DIR_CODE_LEN", "16"))))


def _read_records(root: Path) -> list[dict]:
    out = []
    for f in sorted(root.glob("*/record.json")):
        try:
            out.append(json.loads(f.read_text()))
        except Exception:
            pass
    return out


def _final_cands(store: list[dict]) -> list[dict]:
    lower = os.environ.get("LAB_LOWER_IS_BETTER") == "1"
    key = lambda r: r.get("score") if r.get("score") is not None else r.get("self_score")
    subs = sorted((r for r in store if r.get("status") == "submitted" and key(r) is not None), key=lambda r: r.get("seq") or 0)
    return sorted(subs, key=key, reverse=not lower)


def choose_final(store: list[dict], nominee: str | None = None, dest: str = "/workspace/predictions.csv",
                 bestval_dest: str | None = None, bestval_id: str | None = None) -> dict | None:
    """The trial's final answer (dest, /workspace/predictions.csv, graded by the task's own verifier like any MLE-bench
    run): the selector's nominee if given (LAB_SELECTOR=1), else the best submitted record by validation score.
    bestval_dest (/workspace/predictions_bestval.csv): also write the best-validation pick there (graded as "bestval")."""
    key = lambda r: r.get("score") if r.get("score") is not None else r.get("self_score")
    cands = _final_cands(store)
    files = [(r, LAB_DIR / "store" / r["id"] / str(r.get("submission"))) for r in cands]
    files = [(r, f) for r, f in files if f.is_file()]
    if not files:
        print("[lab] final submission: none (no submitted record)", flush=True)
        return None
    best, bf = next(((r, f) for r, f in files if r["id"] == bestval_id), files[0])  # the selector's best-val pick
    if bestval_dest:
        shutil.copy(bf, bestval_dest)
        print(f"[lab] best-validation pick: {best['id']} (score {key(best)}) -> {bestval_dest}", flush=True)
    pick, pf, how = best, bf, "best validation score"
    if nominee is not None:
        hit = [(r, f) for r, f in files if r["id"] == nominee]
        if hit:
            (pick, pf), how = hit[0], "selector's nominee"
        else:
            how = f"best validation score (nominee {nominee} has no submission file)"
    shutil.copy(pf, dest)
    print(f"[lab] final submission: {pick['id']} (score {key(pick)}; {how})", flush=True)
    return {"id": pick["id"], "tag": pick.get("tag"), "score": key(pick), "how": how,
            "bestval": {"id": best["id"], "tag": best.get("tag"), "score": key(best)}}


# --- the selector (docs/labsel/DESIGN.md) ---------------------------------------------------------------------------
# A short separate episode that reads the task's record and nominates ONE of the top LAB_SEL_TOP_M submitted
# experiments by validation score (`experiments candidates` / `experiments nominate ID --reason`) as the lab's final
# answer, judged on held-out test rows. Training: one selector trial per task visit (LAB_MODE=selector, dispatched by
# src/rollout/dispatch.py when the task leaves the active set); its reward is computed by the trainer
# (SPOOL_LAB_SELECTOR=1). Eval (LAB_CONTINUOUS=1, LAB_SELECTOR=1): one selector at the end of the run, over the run's own
# record, with LAB_SEL_MAX_SECONDS / LAB_SEL_MAX_ITER reserved from the run's budgets.
def sel_limits() -> tuple[int, float]:
    return int(os.environ.get("LAB_SEL_MAX_ITER") or 25), float(os.environ.get("LAB_SEL_MAX_SECONDS") or 900)


def selector_prompt(instruction: str, n: int, seconds: float | None = None, steps: int | None = None) -> str:
    """The selector's prompt: lab_selector.md filled with the task's own sections (not its Workflow / Rules)."""
    pd = _prompt_dir()
    it, secs = sel_limits()
    if not re.search(r"(?m)^# Workflow\b", instruction):
        instruction = re.sub(r"(?m)^## (Workflow|Rules)\b", r"# \1", instruction)
    sec = _sections(instruction)
    for k in ("rules", "workflow", "resources", "resources and limits"):
        sec.pop(k, None)
    task, md = sec.pop("task", ""), sec.pop("metric direction", "")
    slots = {"{task}": task, "{metric_direction}": md, "{other}": "\n\n".join(sec.values()), "{n}": str(n),
             "{top_m}": os.environ.get("LAB_SEL_TOP_M") or "5",
             "{direction}": "lower" if os.environ.get("LAB_LOWER_IS_BETTER") == "1" else "higher",
             "{minutes}": str(max(1, round(float(seconds if seconds is not None else secs) / 60))),
             "{steps}": str(steps if steps is not None else it)}
    text = (pd / "lab_selector.md").read_text()
    for k, v in slots.items():
        text = text.replace(k, v)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


SEL_NUDGE = ("You ended without nominating, so the lab has no final answer from you yet. You have about {minutes} "
             "minutes and {steps} steps left. Choose one of the candidates (`experiments candidates`) and run "
             "`experiments nominate ID --reason \"...\"` with the reason you expect it to generalize best.")


def run_selector(instruction, model, api_key, base_url, logs_dir, max_iter=None, max_seconds=None, d=None) -> dict:
    """One selector conversation over the record (archive + store). Returns the selection: candidates (id, score, seq;
    best first), best_val, nominee (None if it did not nominate), reason, calls, seconds, ended_by; skipped (and no
    conversation) with fewer than 2 candidates. Also written to <logs>/selection.json."""
    cli = _cli()
    cands = cli.candidates()
    sel = {"selector": True, "candidates": [{"id": r["id"], "score": cli.shown(r), "seq": r.get("seq")} for r in cands],
           "best_val": cands[0]["id"] if cands else None, "nominee": None, "reason": None, "calls": 0, "seconds": 0,
           "ended_by": None, "skipped": None, "status": "ok", "nudges": 0}
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    it0, secs0 = sel_limits()
    max_iter, max_seconds = int(max_iter or it0), float(max_seconds or secs0)
    if len(cands) < 2:
        sel["skipped"] = f"{len(cands)} candidate(s): nothing to choose"
        print(f"[lab] selector skipped: {sel['skipped']}", flush=True)
    else:
        d = Path(d or f"/workspace/sel_{_code()}")
        for sub in (".tmp", ".cache/matplotlib"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        log = logs_dir / "selector"
        log.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"[lab] selector: {len(cands)} candidates {[c['id'] for c in sel['candidates']]}; {max_iter} steps, "
              f"{max_seconds / 60:.0f} min", flush=True)
        try:
            conv = Conversation(agent=make_agent(model, api_key, base_url, sel_dir=d), workspace=str(d),
                                max_iteration_per_run=max_iter)
            why = {}

            def stop(reason):
                why.setdefault("r", reason)
                conv.pause()
            timer = threading.Timer(max_seconds, stop, args=("time",))
            timer.daemon = True
            timer.start()
            done = threading.Event()

            def watch():  # the nomination ends the selection
                while not done.wait(2.0):
                    if (d / ".nominated").exists():
                        stop("nominate")
                        return
            threading.Thread(target=watch, daemon=True).start()
            conv.send_message(selector_prompt(instruction, len(cands), max_seconds, max_iter))
            conv.run()
            # LAB_SEL_NUDGES: the selector ended without nominating while time and steps remain -> tell it what is
            # left and continue the SAME conversation (steps count across continuations).
            t_end = t0 + max_seconds
            while (sel["nudges"] < int(os.environ.get("LAB_SEL_NUDGES") or 0) and "r" not in why
                   and not (d / ".nominated").exists()):
                left_s, left_it = t_end - time.time(), max_iter - _count_calls(conv)
                if left_s < float(os.environ.get("LAB_SEL_NUDGE_MIN_SECONDS") or 60) or left_it < int(os.environ.get("LAB_SEL_NUDGE_MIN_STEPS") or 2):
                    break
                sel["nudges"] += 1
                print(f"[lab] selector: nudge {sel['nudges']} (no nomination; {left_s / 60:.0f} min, {left_it} steps left)",
                      flush=True)
                try:
                    conv.max_iteration_per_run = left_it
                except Exception:
                    pass
                conv.send_message(SEL_NUDGE.format(minutes=max(1, round(left_s / 60)), steps=left_it))
                conv.run()
            done.set()
            timer.cancel()
            sel["ended_by"] = why.get("r", "agent")
            sel["calls"] = _count_calls(conv)
            with open(log / "events.jsonl", "w") as fh:
                for ev in conv.state.events:
                    try:
                        fh.write(json.dumps({"type": type(ev).__name__, "text": str(ev)[:20000]}) + "\n")
                    except Exception:
                        pass
        except Exception as e:
            sel["status"] = f"error: {type(e).__name__}: {e}"[:500]
        sel["seconds"] = round(time.time() - t0)
        try:
            nom = json.loads((d / ".nominated").read_text())
        except Exception:
            nom = None
        if nom and nom.get("id") in {c["id"] for c in sel["candidates"]}:
            sel["nominee"], sel["reason"], sel["ended_by"] = nom["id"], nom.get("reason"), "nominate"
        print(f"[lab] selector done in {sel['seconds']}s ({sel['status']}; nominee {sel['nominee']}, best-val "
              f"{sel['best_val']}, ended by {sel['ended_by']})", flush=True)
    try:
        (logs_dir / "selection.json").write_text(json.dumps(sel, indent=1))
    except OSError as e:
        print(f"[lab] cannot write selection.json: {e}", flush=True)
    return sel


EXP_TAG = "exp"  # the experiment's name in logs/submissions (one experiment per trial)


def plan_next(now: float, t_end: float, running: int, used_steps: int, reserved_steps: int, cfg: dict):
    """Continuous mode: (max_iter, max_seconds) for a new experiment, or None if none may start now. Pure.
    A new experiment needs a free slot, at least min_start_seconds of the run left and at least min_start_steps of the
    step budget not used or reserved by running experiments; it gets at most exp_iter steps and exp_seconds, cut to
    what is left (minus a minute for publishing)."""
    left_s = t_end - now
    left_steps = cfg["total_steps"] - used_steps - reserved_steps
    if running >= cfg["parallel"] or left_s < cfg["min_start_seconds"] or left_steps < cfg["min_start_steps"]:
        return None
    return min(cfg["exp_iter"], left_steps), max(60.0, min(cfg["exp_seconds"], left_s - 60.0))


def continuous_cfg() -> dict:
    """The continuous run's budgets for experiments. LAB_SELECTOR=1: the final selector's LAB_SEL_MAX_SECONDS and
    LAB_SEL_MAX_ITER are reserved from LAB_TOTAL_SECONDS / LAB_TOTAL_STEPS (the run's totals stay as configured)."""
    env = os.environ.get
    sel_it, sel_s = sel_limits() if env("LAB_SELECTOR") == "1" else (0, 0.0)
    return {"parallel": int(env("LAB_PARALLEL") or 4), "total_seconds": float(env("LAB_TOTAL_SECONDS") or 41400) - sel_s,
            "total_steps": int(env("LAB_TOTAL_STEPS") or 3000) - sel_it, "exp_seconds": float(env("LAB_EXP_MAX_SECONDS") or 3600),
            "exp_iter": int(env("LAB_EXP_MAX_ITER") or 200), "min_start_seconds": float(env("LAB_MIN_START_SECONDS") or 900),
            "min_start_steps": int(env("LAB_MIN_START_STEPS") or 20), "stagger": float(env("LAB_START_STAGGER") or 0)}


def run_continuous(instruction, model, api_key, base_url, trial, logs_dir, results, cfg=None, runner=None,
                   clock=time.time, sleep=time.sleep):
    """LAB_CONTINUOUS=1 (MLE-bench Lite lab eval): one trial = one task's lab for LAB_TOTAL_SECONDS. Keeps up to
    LAB_PARALLEL experiments running in this sandbox (sharing its GPU, CPUs and RAM); whenever one ends, starts the next
    while time and the LAB_TOTAL_STEPS step budget allow (plan_next). Every finished experiment is published to the
    store at once, so later experiments see it with `experiments list`. Returns the experiment tags in start order."""
    cfg = cfg or continuous_cfg()
    runner = runner or run_experiment
    t_end = clock() + cfg["total_seconds"]
    threads, reserved, order = {}, {}, []
    used = 0
    while True:
        for tag, th in list(threads.items()):
            if not th.is_alive():
                th.join()
                threads.pop(tag)
                calls = (results.get(tag) or {}).get("calls") or 0
                used += calls if calls else min(reserved[tag], 1)
                reserved.pop(tag)
        plan = plan_next(clock(), t_end, len(threads), used, sum(reserved.values()), cfg)
        if plan is not None:
            it, secs = plan
            tag = f"exp{len(order) + 1:02d}"
            d = Path(f"/workspace/exp_{_code()}")
            reserved[tag] = it
            order.append(tag)
            th = threading.Thread(target=runner, args=(tag, d, lab_prompt(instruction, d, secs), model, api_key, base_url,
                                                       trial, logs_dir, results),
                                  kwargs={"max_iter": it, "max_seconds": secs}, daemon=True)
            th.start()
            threads[tag] = th
            print(f"[lab] start {tag} ({len(threads)} running; {it} steps, {secs / 60:.0f} min; "
                  f"{used} steps used, {cfg['total_steps'] - used - sum(reserved.values())} unreserved)", flush=True)
            if cfg["stagger"]:
                sleep(cfg["stagger"])
            continue
        if not threads:
            break
        sleep(5)
    print(f"[lab] continuous run done: {len(order)} experiment(s), {used} steps", flush=True)
    return order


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
    trial = m.group(2)
    logs_dir = Path(a.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    cap_terminal()
    (LAB_DIR / "store").mkdir(parents=True, exist_ok=True)
    env = os.environ.get
    (LAB_DIR / "config.json").write_text(json.dumps({
        "validate": env("LAB_VALIDATE", "on") != "off", "lower_is_better": env("LAB_LOWER_IS_BETTER") == "1",
        "min_field_chars": int(env("LAB_MIN_FIELD_CHARS") or 20), "validate_cap": int(env("LAB_VALIDATE_CAP") or 0),
        "keep_max_mb": float(env("LAB_KEEP_MAX_MB") or 200), "code_max_mb": float(env("LAB_CODE_MAX_MB") or 10),
        "code_file_max_mb": float(env("LAB_CODE_FILE_MAX_MB") or 2),
        "submission_max_mb": float(env("LAB_SUBMISSION_MAX_MB") or 500), "sel_top_m": int(env("LAB_SEL_TOP_M") or 5),
        "continuous": env("LAB_CONTINUOUS") == "1"}))
    archive = _read_records(LAB_DIR / "archive")  # the task's finished experiments (snapshot taken at trial start)
    results: dict = {}
    continuous = env("LAB_CONTINUOUS") == "1"
    selection = None
    if env("LAB_MODE") == "selector":  # training: a selector trial over the task's record (no experiment)
        print(f"[lab] trial {trial}: selector; the record holds {len(archive)} finished experiment(s)", flush=True)
        selection = run_selector(a.instruction, model, api_key, base_url, logs_dir)
        Path(a.trajectory_path).write_text(json.dumps({
            "lab": True, "accum": True, "selector": True, "trial": trial, "selection": selection, "store": [],
            "archive": [{k: r.get(k) for k in ("id", "seq", "status", "score", "signed", "sha256")} for r in archive]},
            indent=1))
        return
    if continuous:
        print(f"[lab] trial {trial}: continuous lab {continuous_cfg()}; the record holds {len(archive)} finished "
              f"experiment(s)", flush=True)
        run_continuous(a.instruction, model, api_key, base_url, trial, logs_dir, results)
        for r in results.values():  # safety net: anything still staged
            publish(Path(r["dir"]), None, trial, None)
    else:
        print(f"[lab] trial {trial}: one experiment; the record holds {len(archive)} finished experiment(s)", flush=True)
        d = Path(f"/workspace/exp_{_code()}")
        run_experiment(EXP_TAG, d, lab_prompt(a.instruction, d), model, api_key, base_url, trial, logs_dir, results)
        publish(d, EXP_TAG, trial, logs_dir)  # safety net: anything still staged
    store = _read_records(LAB_DIR / "store")
    final = None
    if env("LAB_FINAL", "best") == "best":
        if continuous and env("LAB_SELECTOR") == "1":  # eval: the selector nominates the final answer
            selection = run_selector(a.instruction, model, api_key, base_url, logs_dir)
            final = choose_final(store, nominee=selection.get("nominee"), bestval_id=selection.get("best_val"),
                                 bestval_dest=str(Path("/workspace/predictions.csv").with_name("predictions_bestval.csv")))
        else:
            final = choose_final(store)
    keep = ("id", "seq", "status", "score", "signed", "sha256")
    Path(a.trajectory_path).write_text(json.dumps({
        "lab": True, "accum": True, "async": not continuous, "continuous": continuous, "trial": trial,
        "experiments": results, "store": store,
        "archive": [{k: r.get(k) for k in keep} for r in archive], "final": final, "selection": selection}, indent=1))
    print(f"[lab] done: {len(store)} record(s) ({sum(r.get('status') == 'submitted' for r in store)} submitted)",
          flush=True)


if __name__ == "__main__":
    main()
