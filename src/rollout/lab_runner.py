"""MSL lab runner: one task, many experiments, each a fresh-context OpenHands conversation (a sub-agent).

Installed in place of harbor's run_agent.py by src.rollout.openhands_agent:LabOpenHandsSDK. Same CLI as harbor's
runner (--instruction, --logs-dir, --trajectory-path). Phase 1 runs LAB_K experiments in parallel threads, each in its
own directory /workspace/exp_p1_<k> and on its own model session <trial>-p1e<k> (so the forwarder captures each
experiment separately). Phase 2 then runs LAB_M experiments (/workspace/exp_p2_<k>, sessions <trial>-p2e<k>) that can
read phase 1 through the `experiments` command. Every conversation starts from a fresh context: the task instruction
plus the lab protocol; earlier experiments are only reachable through `experiments`.

Env: LLM_MODEL, LLM_API_KEY, LLM_BASE_URL (.../sessions/<trial>/v1), LLM_TIMEOUT, LLM_TEMPERATURE, LAB_K (4), LAB_M (4),
LAB_EXP_MAX_ITER (100), LAB_EXP_MAX_SECONDS (5400), CONDENSER_MAX_EVENTS, CONDENSER_KEEP_FIRST, TERMINAL_MAX_TIMEOUT.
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

LAB_DIR = Path("/var/lib/msl-lab")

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


def run_experiment(tag, d, prompt, model, api_key, root, trial, logs_dir, results):
    d.mkdir(parents=True, exist_ok=True)
    for sub in (".tmp", ".cache/matplotlib", ".records"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    log = logs_dir / tag
    log.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    status = "ok"
    try:
        agent = make_agent(model, api_key, f"{root}{trial}-{tag}/v1", exp=d.name)
        conv = Conversation(agent=agent, workspace=str(d),
                            max_iteration_per_run=int(os.environ.get("LAB_EXP_MAX_ITER", "100")))
        timer = threading.Timer(float(os.environ.get("LAB_EXP_MAX_SECONDS", "5400")), conv.pause)
        timer.daemon = True
        timer.start()
        conv.send_message(prompt)
        conv.run()
        timer.cancel()
        with open(log / "events.jsonl", "w") as fh:
            for ev in conv.state.events:
                try:
                    fh.write(json.dumps({"type": type(ev).__name__, "text": str(ev)[:20000]}) + "\n")
                except Exception:
                    pass
    except Exception as e:  # one experiment failing must not stop the others
        status = f"error: {type(e).__name__}: {e}"[:500]
    publish(d)  # this experiment is finished: its records become visible to every other experiment
    results[tag] = {"dir": str(d), "seconds": round(time.time() - t0), "status": status}
    print(f"[lab] {tag} done in {results[tag]['seconds']}s ({status})", flush=True)


def publish(d: Path) -> int:
    """Move a finished experiment's staged records (d/.records/<id>/) into the shared store."""
    n = 0
    stage = d / ".records"
    if not stage.is_dir():
        return 0
    for r in sorted(stage.iterdir()):
        dest = LAB_DIR / "store" / r.name
        try:
            if r.is_dir() and not dest.exists():
                shutil.move(str(r), str(dest)); n += 1
                _stamp(dest)
        except Exception as e:
            print(f"[lab] publish {r.name} failed: {e}", flush=True)
    return n


_SEQ_LOCK = threading.Lock()


def _stamp(dest: Path) -> None:
    """Record publish order: "seq" (1, 2, ... across the whole store, which may span rounds when the record
    accumulates) and "published_at" (unix time), so `experiments list --sort recent` can order the record."""
    f = dest / "record.json"
    if not f.is_file():
        return
    with _SEQ_LOCK:
        seqf = LAB_DIR / "seq"
        try:
            seq = int(seqf.read_text().strip()) + 1
        except Exception:
            seq = 1 + sum(1 for _ in (LAB_DIR / "store").glob("*/record.json")) - 1
        seqf.write_text(str(seq))
        rec = json.loads(f.read_text())
        rec.update(seq=seq, published_at=round(time.time(), 1))
        f.write_text(json.dumps(rec, indent=1))


def _code(taken: set) -> str:
    alphabet = "abcdefghijkmnpqrstuvwxyz23456789"  # no 0/o, 1/l look-alikes
    while True:
        c = "".join(secrets.choice(alphabet) for _ in range(int(os.environ.get("LAB_DIR_CODE_LEN", "16"))))
        if f"exp_{c}" not in taken:
            return c


def phase(n, count, instruction, model, api_key, root, trial, logs_dir, results, offset=0):
    (LAB_DIR / "phase").write_text(str(n))
    threads = []
    for k in range(1, count + 1):
        # Phases are operationally identical (same prompt, same tools); only the record's contents differ. Directory
        # names are random codes (exp_<16 alphanumerics>: unguessable, and /workspace is unlistable, see
        # LabOpenHandsSDK.install), so neither phase nor order shows and siblings cannot find each other; tags.json maps each code
        # to its session tag p<phase>e<k> for the trainer.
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


def save_best_submissions(store: list[dict], logs_dir: Path, max_mb: float = 100.0) -> None:
    """Copy each experiment's best validated submission to <logs>/submissions/<tag>.csv (logs are synced back), so the
    trainer can compare predictions between experiments (the novelty term, spool_rollout._lab_novelty)."""
    lower = os.environ.get("LAB_LOWER_IS_BETTER") == "1"
    best: dict[str, dict] = {}
    for r in store:
        tag = r.get("tag")
        if not tag or r.get("score") is None or not r.get("signed"):
            continue
        if tag not in best or (r["score"] < best[tag]["score"] if lower else r["score"] > best[tag]["score"]):
            best[tag] = r
    out = logs_dir / "submissions"
    for tag, r in best.items():
        f = LAB_DIR / "store" / r["id"] / r["submission"]
        try:
            if f.is_file() and f.stat().st_size <= max_mb * 1e6:
                out.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, out / f"{tag}.csv")
        except Exception as e:
            print(f"[lab] saving {tag}'s submission failed: {e}", flush=True)


def choose_final(store: list[dict]) -> dict | None:
    """The round's final submission, graded by the task's verifier like any MLE-bench run: the submission with the best
    VALIDATION score across all experiments (selected on validation only), copied to /workspace/predictions.csv. Each
    candidate is re-validated first, so a file that changed after its validate is not submitted under an old score."""
    lower = os.environ.get("LAB_LOWER_IS_BETTER") == "1"
    grader = "/usr/local/bin/validate.orig" if Path("/usr/local/bin/validate.orig").exists() else "/usr/local/bin/validate"
    cands = sorted((r for r in store if r.get("score") is not None and r.get("signed")),
                   key=lambda r: r["score"], reverse=not lower)
    for r in cands[:8]:
        paths = [LAB_DIR / "store" / r["id"] / r["submission"], Path(r.get("workdir", "")) / r["submission"]]
        for f in paths:
            if not f.is_file():
                continue
            out = subprocess.run([grader, str(f)], capture_output=True, text=True).stdout
            m = re.findall(r"score=([-+0-9.eE]+)", out)
            if m and abs(float(m[-1]) - float(r["score"])) <= 1e-9 * max(1.0, abs(float(r["score"]))):
                shutil.copy(f, "/workspace/predictions.csv")
                print(f"[lab] final submission: {r['id']} (validation score {r['score']}) from {f}", flush=True)
                return {"id": r["id"], "experiment": r.get("experiment"), "tag": r.get("tag"), "score": r["score"], "file": str(f)}
    print("[lab] final submission: none (no re-validated record)", flush=True)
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
    # LAB_REQUIRE_HYPOTHESIS (default 1): plain `validate` gives no score; experiments must use `experiments validate`
    # with a hypothesis and a conclusion, so the record carries ideas, not just scores (read by the validate wrapper
    # and experiments_cli).
    (LAB_DIR / "require_hypothesis").write_text(os.environ.get("LAB_REQUIRE_HYPOTHESIS", "1"))
    (LAB_DIR / "direction.json").write_text(json.dumps({"lower_is_better": os.environ.get("LAB_LOWER_IS_BETTER") == "1"}))
    K, M = int(os.environ.get("LAB_K", "4")), int(os.environ.get("LAB_M", "4"))
    print(f"[lab] trial {trial}: phase 1 = {K} experiments, phase 2 = {M} experiments", flush=True)
    results: dict = {}
    phase(1, K, a.instruction, model, api_key, root, trial, logs_dir, results)
    phase(2, M, a.instruction, model, api_key, root, trial, logs_dir, results, offset=K)
    # Safety net: publish anything still staged (e.g. an experiment thread that died) before the store is read.
    tags = json.loads((LAB_DIR / "tags.json").read_text()) if (LAB_DIR / "tags.json").exists() else {}
    for name in tags:
        publish(Path("/workspace") / name)
    store = []
    for f in sorted((LAB_DIR / "store").glob("*/record.json")):
        try:
            store.append(json.loads(f.read_text()))
        except Exception:
            pass
    final = choose_final(store) if os.environ.get("LAB_FINAL", "best") == "best" else None
    save_best_submissions(store, logs_dir)
    Path(a.trajectory_path).write_text(json.dumps({"lab": True, "trial": trial, "experiments": results, "store": store,
                                                   "final": final}, indent=1))
    print(f"[lab] done: {len(results)} experiments, {len(store)} records", flush=True)


if __name__ == "__main__":
    main()
