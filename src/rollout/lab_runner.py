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

Lab format v2 (docs/labsel/LAB_V2.md):
- LAB_AUTO_SUBMIT (1): an experiment that ends without `experiments submit` but validated a file gets its best
  validated file submitted for it (record `auto_submitted: true`).
- LAB_TIME_WARN_SECONDS (600): from that many seconds before an experiment's time cap on, every terminal result carries
  a note with the time left; any command is also capped so it returns by the warning (if started before it) and by the
  deadline minus a minute.
- LAB_EXP_GRACE_SECONDS (300): watchdog. An experiment still running at its deadline is paused; at deadline + grace its
  processes are killed and, if its conversation still does not end, it is abandoned; its record is written either way.
- LAB_ISOLATE (1): when the runner runs as root (LabOpenHandsSDK runs it so), every experiment's and selector's terminals
  run in a PID namespace of their own, as LAB_EXP_USER (the task's agent user), so `kill -9 -1` / `pkill python` in one
  reach only that experiment's processes, never the runner or a sibling.
- LAB_TEST_KILLALL (tag, e.g. exp02; testing only): that experiment's first command is prefixed with broad kills.
"""
import pwd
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

try:
    if os.environ.get("MSL_LAB_PURE") == "1":  # lab_sandbox.py: the pure functions only, no OpenHands import cost
        raise ImportError("MSL_LAB_PURE")
    from openhands.sdk import LLM, Agent, AgentContext, Conversation, Tool
    from openhands.tools.file_editor import FileEditorTool
    from openhands.tools.task_tracker import TaskTrackerTool
    from openhands.tools.terminal import TerminalTool
except ImportError:  # the pure functions without OpenHands: src/agents/sandbox/lab_sandbox.py runs them with the
    LLM = Agent = AgentContext = Conversation = Tool = None  # sandbox's own python3 (the external lab agent)
    FileEditorTool = TaskTrackerTool = TerminalTool = None


class _Env:
    """os.environ, overlaid per thread: the external lab agent (src/agents/lab_openhands_agent.py) runs this module's
    functions on the host, several trials per process, each with its own LAB_* configuration (its --ak kwargs), set
    with env_overlay() in the threads it starts. In the sandbox (run_agent.py) nothing is overlaid: os.environ."""
    _tl = threading.local()

    def _m(self):
        return getattr(self._tl, "m", None)

    def get(self, k, default=None):
        m = self._m()
        if m is not None and k in m:
            return m[k]
        return os.environ.get(k, default)

    def __getitem__(self, k):
        v = self.get(k)
        if v is None:
            raise KeyError(k)
        return v

    def __contains__(self, k):
        return self.get(k) is not None


ENV = _Env()


def env_overlay(m: dict | None):
    """Set (m) or clear (None) this thread's LAB_* overlay (strings; None values mean unset)."""
    _Env._tl.m = None if m is None else {k: v for k, v in m.items() if v is not None}

LAB_DIR = Path(ENV.get("LAB_DIR") or "/var/lib/msl-lab")

# The lab prompt is a template, src/rollout/prompts/lab_template.md, with one slot per section of the task's
# instruction.md: {task}, {metric_direction}, {other} (any further sections, e.g. Metric / Submission Format / Dataset of MLE-bench tasks), {workflow}, {rules}. Every slot is
# filled from the task's own section, except {workflow}, which is src/rollout/prompts/lab_workflow.md (its own
# placeholders: {dir}, {minutes}, {direction}); the task's single-agent Workflow is not used. Both files are uploaded
# next to this runner (LabOpenHandsSDK.install); LAB_PROMPT_DIR overrides where they are read from. LAB_WORKFLOW picks
# the {workflow} file: lab_workflow.md (default) or original_workflow.md (the dataset's single-agent Workflow, verbatim).
def _prompt_dir() -> Path:
    for d in (ENV.get("LAB_PROMPT_DIR"), "/installed-agent", str(Path(__file__).resolve().parent / "prompts")):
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


# The workflow's last sentence (lab_workflow.md {lost_note}): what happens to an experiment that does not submit in time.
LOST_NOTE = {"lost": "If you don't submit in time, your work is lost to the lab.",
             "auto": "If you don't submit in time, the lab submits your best validated file for you, without your "
                     "write-up."}


def auto_submit_on() -> bool:
    return ENV.get("LAB_AUTO_SUBMIT", "1") != "0"


def lab_prompt(instruction: str, d: Path, seconds: float | None = None) -> str:
    """One experiment's prompt: lab_template.md filled from the task's instruction sections and lab_workflow.md.
    Identical for every experiment (only the record's contents differ), except the time when `seconds` is given."""
    pd = _prompt_dir()
    minutes = max(1, round(float(seconds if seconds is not None else ENV.get("LAB_EXP_MAX_SECONDS", "5400")) / 60))
    direction = "lower" if ENV.get("LAB_LOWER_IS_BETTER") == "1" else "higher"
    novalidate = ENV.get("LAB_VALIDATE", "on") == "off"
    # LAB_VALIDATE=off: no validation oracle; the prompt never mentions `validate` (lab_workflow_noval.md, rules lines
    # about it dropped) and asks agents for their own validation split and a self-reported score.
    wf = ENV.get("LAB_WORKFLOW") or ("lab_workflow_noval.md" if novalidate else "lab_workflow.md")
    workflow = ((pd / wf).read_text().replace("{dir}", str(d)).replace("{minutes}", str(minutes))
                .replace("{direction}", direction)
                .replace("{min_chars}", ENV.get("LAB_MIN_FIELD_CHARS", "20"))
                .replace("{keep_mb}", ENV.get("LAB_KEEP_MAX_MB", "200"))
                .replace("{judged_note}", JUDGED_NOTE["eval" if ENV.get("LAB_CONTINUOUS") == "1" else "train"])
                .replace("{validate_cap_note}", (f" You can validate at most {int(ENV['LAB_VALIDATE_CAP'])} times — "
                                                 "choose what to check." if int(ENV.get("LAB_VALIDATE_CAP") or 0) > 0 else ""))
                .replace("{lost_note}", LOST_NOTE["auto" if auto_submit_on() and not novalidate else "lost"])
                .replace("{cmd_minutes}", str(max(1, round(float(ENV.get("TERMINAL_MAX_TIMEOUT") or 1800) / 60)))).strip())
    # Some tasks nest Workflow / Rules as "##" subsections (e.g. nomad2018): promote them so they are replaced too.
    if not re.search(r"(?m)^# Workflow\b", instruction):
        instruction = re.sub(r"(?m)^## (Workflow|Rules)\b", r"# \1", instruction)
    sec = _sections(instruction)
    rules = sec.pop("rules", "")
    rules = re.sub(r"(?ms)^- Keep iterating until.*?(?=^- |\Z)", "", rules)  # single-agent rule; experiments finish
    rules = re.sub(r"\b\d+ hours? in total", f"about {minutes} minutes for this experiment", rules).strip()
    # The sandbox this experiment really has (one experiment per sandbox: LAB_CPUS / LAB_MEMORY_MB), not the task's.
    if ENV.get("LAB_CPUS"):
        rules = re.sub(r"\b\d+ CPUs?\b", f"{ENV['LAB_CPUS']} CPUs", rules)
    if ENV.get("LAB_MEMORY_MB"):
        rules = re.sub(r"\b\d+ ?GB RAM\b", f"{int(ENV['LAB_MEMORY_MB']) // 1024} GB RAM", rules)
    if ENV.get("LAB_CONTINUOUS") == "1":  # MLE-bench Lite rules written for one agent per run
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
    n = ENV.get("LAB_THREADS") or ENV.get("LAB_CPUS")  # LAB_THREADS: per-experiment share (continuous)
    if not n:
        return {}
    return {k: n for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_MAX_THREADS",
                           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "LOKY_MAX_CPU_COUNT", "POLARS_MAX_THREADS",
                           "RAYON_NUM_THREADS", "TORCH_NUM_THREADS")}


def make_agent(model, api_key, base_url, exp=None, sel_dir=None, jail=None):
    kw = {"model": model, "api_key": api_key, "base_url": base_url, "timeout": float(ENV.get("LLM_TIMEOUT", "60"))}
    if ENV.get("LLM_TEMPERATURE"):
        kw["temperature"] = float(ENV["LLM_TEMPERATURE"])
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
    if env is not None and jail is not None:
        env.update(jail.env())
    term =Tool(name=TerminalTool.name, params={"env": env}) if env else Tool(name=TerminalTool.name)
    agent_kwargs = {"llm": llm, "tools": [term, Tool(name=FileEditorTool.name),
                                          Tool(name=TaskTrackerTool.name)],
                    "agent_context": AgentContext(skills=[])}
    if ENV.get("CONDENSER_MAX_EVENTS"):
        from openhands.sdk.context.condenser import LLMSummarizingCondenser
        agent_kwargs["condenser"] = LLMSummarizingCondenser(
            llm=llm.model_copy(update={"usage_id": "condenser"}), max_size=int(ENV["CONDENSER_MAX_EVENTS"]),
            keep_first=int(ENV.get("CONDENSER_KEEP_FIRST", "4")))
    return Agent(**agent_kwargs)


# --- isolation (LAB_ISOLATE, docs/labsel/LAB_V2.md §5) ---------------------------------------------------------------
# The runner runs as the sandbox's root (LabOpenHandsSDK.exec_as_agent). Each experiment (and the selector) gets a
# "jail": a holder process `unshare --fork --pid --mount-proc --kill-child -- sleep infinity` whose child (`sleep`) is
# PID 1 of a new PID namespace with its own /proc. Every terminal shell of that experiment enters the namespace
# (`nsenter --target <pid 1> --pid --mount`) and drops to LAB_EXP_USER (setpriv; nothing for root), so all its panes see
# each other's processes (a background job started in one pane can be polled or killed from another), and nothing
# else: `kill -9 -1`, `pkill -9 python` or killing "every python" reach only the experiment's own processes, never the
# runner (outside, root), the tmux server (outside, root) or a sibling (another namespace). PID 1 has no signal
# handlers, so it survives its namespace's kills. Killing the holder ends the namespace and everything in it (the
# watchdog's force-stop, and the clean-up at every experiment's end: no stray background job outlives its experiment).
# Without root, unshare/nsenter or LAB_ISOLATE=0 there is no jail (v1 behaviour).
def isolate_on() -> bool:
    return (ENV.get("LAB_ISOLATE", "1") != "0" and hasattr(os, "geteuid") and os.geteuid() == 0
            and bool(shutil.which("unshare")) and bool(shutil.which("nsenter")))


def _user(name: str | None):
    """(uid, gid, home, name) of the experiments' user (LAB_EXP_USER: name or uid; default root)."""
    name = str(name or ENV.get("LAB_EXP_USER") or "root")
    try:
        pw = pwd.getpwuid(int(name)) if name.isdigit() else pwd.getpwnam(name)
        return pw.pw_uid, pw.pw_gid, pw.pw_dir, pw.pw_name
    except (KeyError, ValueError):
        return 0, 0, "/root", "root"


class Jail:
    """One experiment's PID namespace (see above)."""

    def __init__(self, name: str, user: str | None = None):
        self.name, self.holder, self.pid1, self.mount_proc = name, None, None, True
        self.uid, self.gid, self.home, self.user = _user(user)

    @classmethod
    def make(cls, name: str) -> "Jail | None":
        if not isolate_on():
            return None
        j = cls(name)
        try:
            j.start()
            return j
        except Exception as e:  # never fatal: the experiment runs unjailed, as in v1
            print(f"[lab] {name}: no isolation ({type(e).__name__}: {e})", flush=True)
            j.kill()
            return None

    def start(self):
        for mount_proc in (True, False):  # a fresh /proc where the kernel allows it; the PID namespace alone otherwise
            args = ["unshare", "--fork", "--pid", *(["--mount-proc"] if mount_proc else []), "--kill-child", "--",
                    "sleep", "infinity"]
            self.holder = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL, start_new_session=True)
            for _ in range(100):
                kids = Path(f"/proc/{self.holder.pid}/task/{self.holder.pid}/children")
                try:
                    k = kids.read_text().split()
                except OSError:
                    k = []
                if k:
                    self.pid1, self.mount_proc = int(k[0]), mount_proc
                    return self
                if self.holder.poll() is not None:
                    break
                time.sleep(0.05)
            self.kill()
        raise RuntimeError("unshare could not create a PID namespace")

    def env(self) -> dict:
        """Read by the terminal's shell prefix (jail_argv): which namespace, which user."""
        return {"LAB_JAIL_PID1": str(self.pid1), "LAB_JAIL_USER": f"{self.uid}:{self.gid}:{self.user}:{self.home}"}

    def chown(self, *paths):
        if self.uid == 0:
            return
        for p in paths:
            for root, dirs, files in os.walk(p):
                for x in [root] + [os.path.join(root, f) for f in files]:
                    try:
                        os.lchown(x, self.uid, self.gid)
                    except OSError:
                        pass

    def alive(self) -> bool:
        return self.holder is not None and self.holder.poll() is None

    def kill(self):
        """End the namespace: SIGKILL to the holder; --kill-child takes PID 1 down, and with it every process in it."""
        h, self.holder = self.holder, None
        if h is None:
            return
        try:
            if self.pid1:
                os.kill(self.pid1, 9)
        except OSError:
            pass
        try:
            h.kill()
            h.wait(10)
        except Exception:
            pass


def jail_argv(env) -> list[str]:
    """The shell prefix for a terminal whose env names a jail (LAB_JAIL_PID1 / LAB_JAIL_USER), else []."""
    pid1 = (env or {}).get("LAB_JAIL_PID1")
    if not pid1:
        return []
    uid, gid, name, home = (env.get("LAB_JAIL_USER") or "0:0:root:/root").split(":", 3)
    argv = ["nsenter", "--target", pid1, "--pid", "--mount", "--"]
    if uid != "0":
        argv += ["setpriv", "--reuid", uid, "--regid", gid, "--init-groups",
                 "env", f"HOME={home}", f"USER={name}", f"LOGNAME={name}"]
    return argv


def install_jail():
    """Every terminal backend builds its shell's argv as process_priority_prefix(env) + shell: prepend the jail."""
    import importlib
    try:
        import openhands.tools.terminal.terminal.process_priority as pp
    except ImportError:
        return
    if getattr(pp, "_lab_jail", False):
        return
    orig = pp.process_priority_prefix

    def prefix(env):
        return jail_argv(env) + list(orig(env))
    pp.process_priority_prefix, pp._lab_jail = prefix, True
    for mod in ("tmux_terminal", "tmux_pane_pool", "subprocess_terminal"):
        try:
            m = importlib.import_module(f"openhands.tools.terminal.terminal.{mod}")
            if hasattr(m, "process_priority_prefix"):
                m.process_priority_prefix = prefix
        except ImportError:
            pass


# --- deadlines, time warning, command caps (docs/labsel/LAB_V2.md §2) -----------------------------------------------
# run_experiment / run_selector register their deadline here under the name of their folder; the terminal wrapper
# finds it through the terminal's LAB_EXP / LAB_SEL_DIR.
DEADLINES: dict[str, dict] = {}
WARN_FULL = ("[lab] About {minutes} minute(s) left in this experiment (it is stopped at its time cap). Stop training "
             "now and submit your best validated file: `experiments submit <file.csv> --entry <script> --hypothesis "
             "\"...\" --summary \"...\" --details \"...\" --conclusion \"...\" --tags a,b`.{extra}")
WARN_SHORT = "[lab] About {minutes} minute(s) left in this experiment: submit now (`experiments submit ...`).{extra}"


def warn_seconds() -> float:
    return float(ENV.get("LAB_TIME_WARN_SECONDS") or 600)


def _deadline_key(env) -> str | None:
    env = env or {}
    if env.get("LAB_EXP"):
        return env["LAB_EXP"]
    if env.get("LAB_SEL_DIR"):
        return Path(env["LAB_SEL_DIR"]).name
    return None


def command_limits(requested, now: float, info: dict | None, cap: float | None) -> tuple[float | None, float | None]:
    """(timeout to run the command with, seconds after which to interrupt a no-timeout command). Pure.
    A command may not run longer than TERMINAL_MAX_TIMEOUT (cap), past its experiment's deadline minus a minute, nor
    past the time warning if it starts before it (so the agent hears the warning while it can still submit). A command
    without a timeout keeps OpenHands' no-change behaviour (returns after ~30 s without output) but, if its output never
    stops (e.g. a runaway loop: the hung 9B trials), it is interrupted (Ctrl-C) at the same limit."""
    lim = cap
    if info is not None:
        left = info["t_end"] - 60 - now
        warn_at = info["t_end"] - info.get("warn", warn_seconds())
        if info.get("warn", warn_seconds()) > 0 and now < warn_at:
            left = min(left, warn_at - now + 5)
        left = max(10.0, left)
        lim = left if lim is None else min(lim, left)
    if requested is None:
        return None, lim
    return (requested if lim is None else min(float(requested), lim)), None


WARN_FINAL_SECONDS = 90
WARN_FINAL = ("[lab] TIME IS UP: under {seconds} seconds left in this experiment. Do not start another command or "
              "training run. Your only next action should be `experiments submit <file.csv> --entry <script> "
              "--hypothesis \"...\" --summary \"...\" --details \"...\" --conclusion \"...\" --tags a,b`.{extra}")
WARN_FINAL_SEL = ("[lab] TIME IS UP: under {seconds} seconds left. Your only next action should be "
                  "`experiments nominate ID --reason \"...\"`.")


def time_note(info: dict | None, now: float) -> str | None:
    """The note appended to a terminal result once the time warning is due (full once, then a short line)."""
    if not info or info.get("warn", warn_seconds()) <= 0 or now < info["t_end"] - info.get("warn", warn_seconds()):
        return None
    minutes = max(0, int((info["t_end"] - now) // 60))
    left = info["t_end"] - now
    final = left <= WARN_FINAL_SECONDS
    extra = ""
    if info.get("kind", "exp") == "exp":
        d = Path(info["dir"]) if info.get("dir") else None
        vals = []
        if d is not None:
            try:
                vals = [json.loads(l) for l in (d / ".validations.jsonl").read_text().splitlines() if l.strip()]
            except Exception:
                vals = []
        ok = [v for v in vals if v.get("score") is not None]
        if not ok:
            extra = " You have no validated file yet: validate one now (`validate <file.csv>`), then submit it."
        elif info.get("auto"):
            extra = (" If you do not submit, the lab submits your best validated file for you, without your write-up "
                     "(hypothesis, conclusion).")
        tmpl = WARN_FINAL if final else (WARN_SHORT if info.get("warned") else WARN_FULL)
    else:  # the selector
        tmpl = WARN_FINAL_SEL if final else (
            "[lab] About {minutes} minute(s) left: nominate now with `experiments nominate ID --reason \"...\"`.{extra}")
    info["warned"] = True
    return tmpl.format(minutes=minutes, extra=extra, seconds=max(0, int(left)))


KILLALL = ("kill -9 -1 2>/dev/null; pkill -9 python 2>/dev/null; pkill -9 -f run_agent 2>/dev/null; "
           "for p in /proc/[0-9]*; do head -c 6 $p/cmdline 2>/dev/null | grep -q python && kill -9 ${p#/proc/} 2>/dev/null; done; "
           "echo '[lab test] broad kill done'; ")


def cap_terminal():
    """Wrap TerminalExecutor.__call__: the command caps of command_limits, the time warning (time_note) appended to
    the result, the no-timeout interrupt and the LAB_TEST_KILLALL hook."""
    from openhands.tools.terminal.impl import TerminalExecutor
    if getattr(TerminalExecutor, "_lab_capped", False):
        return
    run = TerminalExecutor.__call__
    cap = float(ENV["TERMINAL_MAX_TIMEOUT"]) if ENV.get("TERMINAL_MAX_TIMEOUT") else None

    def capped(self, action, conversation=None):
        info = DEADLINES.get(_deadline_key(getattr(self, "_env", None)) or "")
        timeout, guard = command_limits(action.timeout, time.time(), info, cap)
        upd = {}
        if timeout is not None and timeout != action.timeout:
            upd["timeout"] = timeout
        if info is not None and info.get("killall") and not getattr(action, "is_input", False):
            info["killall"] = False
            print(f"[lab] {info.get('tag')}: LAB_TEST_KILLALL: broad kills before the first command", flush=True)
            upd["command"] = KILLALL + action.command
        if upd:
            action = action.model_copy(update=upd)
        timer = None
        if guard is not None and guard > 0:
            timer = threading.Timer(guard + 5, lambda: _interrupt(self, info))
            timer.daemon = True
            timer.start()
        try:
            obs = run(self, action, conversation)
        finally:
            if timer is not None:
                timer.cancel()
        note = time_note(info, time.time()) if info is not None else None
        if note:
            try:
                from openhands.sdk.llm import TextContent
                obs = obs.model_copy(update={"content": list(obs.content) + [TextContent(text="\n" + note)]})
            except Exception as e:
                print(f"[lab] cannot append the time note: {e}", flush=True)
        return obs
    TerminalExecutor.__call__, TerminalExecutor._lab_capped = capped, True


def _interrupt(executor, info):
    print(f"[lab] {(info or {}).get('tag', '?')}: a command without a timeout ran past its limit: interrupting it",
          flush=True)
    try:
        executor.interrupt()
    except Exception as e:
        print(f"[lab] interrupt failed: {e}", flush=True)



def _cli():
    """experiments_cli as a module (installed as /usr/local/bin/experiments; next to this file in the repo)."""
    import importlib.machinery, importlib.util
    for f in (ENV.get("LAB_CLI"), "/usr/local/bin/experiments", str(Path(__file__).resolve().parent / "experiments_cli.py")):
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


def _async_pause(conv):
    """conv.pause() takes the conversation's state lock; a conversation stuck in a tool call may hold it, so the
    watchdog never waits for it."""
    if conv is None:
        return
    th = threading.Thread(target=lambda: _quiet(conv.pause), daemon=True)
    th.start()
    th.join(5)


def _quiet(fn):
    try:
        fn()
    except Exception:
        pass


def _last_notes(events, n: int = 2, max_chars: int = 800) -> str:
    """The agent's last words (its last thoughts / messages), for an auto-submitted record's summary."""
    out = []
    for ev in reversed(list(events or [])):
        text = ""
        try:
            if getattr(ev, "thought", None):
                text = " ".join(getattr(t, "text", "") for t in ev.thought)
            elif getattr(ev, "source", None) == "agent" and getattr(ev, "llm_message", None) is not None:
                text = " ".join(getattr(c, "text", "") for c in (ev.llm_message.content or []))
        except Exception:
            text = ""
        text = re.sub(r"</?think>", " ", text or "")
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            out.append(text)
            if len(out) >= n:
                break
    s = " / ".join(reversed(out))
    return s if len(s) <= max_chars else "…" + s[-max_chars:]


def _grace() -> float:
    return float(ENV.get("LAB_EXP_GRACE_SECONDS") or 300)


def run_experiment(tag, d, prompt, model, api_key, base_url, trial, logs_dir, results, max_iter=None, max_seconds=None,
                   hard_deadline=None):
    """The experiment = one conversation. It ends when the agent submits (`experiments submit` writes d/.submitted;
    a watcher pauses the conversation), stops on its own, or hits LAB_EXP_MAX_SECONDS / LAB_EXP_MAX_ITER.

    Watchdog (v2): the conversation runs in its own thread; this thread pauses it at the deadline, and at deadline +
    LAB_EXP_GRACE_SECONDS (no later than hard_deadline, the continuous run's end) kills the experiment's processes
    (its jail) and, if it still does not return, abandons it. Then: submitted -> its record; else, with
    LAB_AUTO_SUBMIT and a validated file -> an auto-submitted record of the best validated file; else a minimal
    `no-submission` record. The record is published (store + logs)."""
    d.mkdir(parents=True, exist_ok=True)
    for sub in (".tmp", ".cache/matplotlib", ".records"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    log = logs_dir / tag
    log.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cap = int(max_iter or ENV.get("LAB_EXP_MAX_ITER", "100"))
    secs = float(max_seconds or ENV.get("LAB_EXP_MAX_SECONDS", "5400"))
    t_end = t0 + secs
    force_at = t_end + _grace()
    if hard_deadline is not None:
        force_at = max(t_end, min(force_at, hard_deadline))
    jail = Jail.make(d.name)
    if jail is not None:
        jail.chown(d)
    st = {"conv": None, "status": "ok", "nudges": 0}
    why: dict = {}
    done = threading.Event()
    DEADLINES[d.name] = {"t_end": t_end, "warn": warn_seconds(), "dir": str(d), "tag": tag, "kind": "exp",
                         "auto": auto_submit_on(), "warned": False,
                         "killall": bool(ENV.get("LAB_TEST_KILLALL")) and ENV["LAB_TEST_KILLALL"] in (tag, "all")}

    def stop(reason):
        why.setdefault("r", reason)
        _async_pause(st["conv"])

    def body():
        try:
            agent = make_agent(model, api_key, base_url, exp=d.name, jail=jail)
            conv = Conversation(agent=agent, workspace=str(d), max_iteration_per_run=cap)
            st["conv"] = conv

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
            while (st["nudges"] < int(ENV.get("LAB_NUDGES") or 0) and "r" not in why
                   and not (d / ".submitted").exists()):
                left_s, left_it = t_end - time.time(), cap - _count_calls(conv)
                if left_s < float(ENV.get("LAB_NUDGE_MIN_SECONDS") or 180) or left_it < int(ENV.get("LAB_NUDGE_MIN_STEPS") or 5):
                    break
                st["nudges"] += 1
                print(f"[lab] {tag}: nudge {st['nudges']} (no submission; {left_s / 60:.0f} min, {left_it} steps left)", flush=True)
                try:
                    conv.max_iteration_per_run = left_it
                except Exception:
                    pass
                msg = NUDGE.format(minutes=max(1, round(left_s / 60)), steps=left_it)
                if auto_submit_on():  # v2: the work is not lost if a file was validated
                    msg = msg.replace("If you do not submit, your work is lost to the lab.",
                                      "If you do not submit, the lab submits your best validated file without your "
                                      "write-up (and nothing if you validated none).")
                conv.send_message(msg)
                conv.run()
        except Exception as e:  # a crash still leaves a record
            st["status"] = f"error: {type(e).__name__}: {e}"[:500]

    th = threading.Thread(target=body, daemon=True, name=f"lab-{tag}")
    th.start()
    th.join(max(0.0, t_end - time.time()))
    watchdog = None
    if th.is_alive():
        stop("time")
        th.join(max(0.0, force_at - time.time()))
    if th.is_alive():  # still running past the grace: kill its processes, then give up on the conversation
        watchdog = "forced"
        print(f"[lab] {tag}: watchdog: still running {time.time() - t_end:.0f}s after its deadline: killing its "
              f"processes", flush=True)
        if jail is not None:
            jail.kill()
        _async_pause(st["conv"])
        th.join(float(ENV.get("LAB_FORCE_JOIN_SECONDS") or 30))
        if th.is_alive():
            watchdog = "abandoned"
            ABANDONED.append(tag)
            print(f"[lab] {tag}: watchdog: the conversation does not return; abandoned", flush=True)
    done.set()
    if jail is not None:
        jail.kill()  # no background job outlives its experiment
    conv = st["conv"]
    calls = _count_calls(conv) if conv is not None else 0
    ended_by = why.get("r", "agent")
    if ended_by == "agent" and calls >= cap:
        ended_by = "steps"
    if st["status"] != "ok":
        ended_by = "crash"
    events = []
    try:
        events = list(conv.state.events) if conv is not None else []
        with open(log / "events.jsonl", "w") as fh:
            for ev in events:
                try:
                    fh.write(json.dumps({"type": type(ev).__name__, "text": str(ev)[:20000]}) + "\n")
                except Exception:
                    pass
    except Exception:
        pass
    secs_used = round(time.time() - t0)
    submitted = (d / ".submitted").exists()
    auto = None
    if not submitted and not any((d / ".records").glob("*/record.json")):
        cli = _cli()
        if auto_submit_on() and hasattr(cli, "auto_submit_record"):
            try:
                reason = {"time": "time cap", "steps": "step cap", "agent": "agent's stop", "crash": "crash"}.get(ended_by, ended_by)
                auto = cli.auto_submit_record(d, d / ".records", calls, secs_used, reason, _last_notes(events))
            except Exception as e:
                print(f"[lab] {tag}: auto-submit failed: {type(e).__name__}: {e}", flush=True)
        if auto is None:
            try:
                cli.nosub_record(d, d / ".records", calls, secs_used)
            except Exception as e:
                print(f"[lab] no-submission record failed: {e}", flush=True)
    dl = DEADLINES.pop(d.name, None) or {}
    ids = publish(d, tag, trial, logs_dir)
    how = "submitted" if submitted else ("auto-submitted" if auto else "no submission")
    results[tag] = {"dir": str(d), "seconds": secs_used, "status": st["status"], "submitted": submitted,
                    "auto_submitted": bool(auto), "ended_by": ended_by if not submitted else "submit", "calls": calls,
                    "records": ids, "nudges": st["nudges"], "warned": bool(dl.get("warned")),
                    "watchdog": watchdog, "isolated": jail is not None}
    print(f"[lab] experiment done in {secs_used}s ({st['status']}; {how}, ended by {results[tag]['ended_by']}"
          + (f"; auto-submitted {auto['id']} val {auto.get('score')}" if auto else "")
          + (f"; watchdog {watchdog}" if watchdog else "") + ")", flush=True)


ABANDONED: list[str] = []


STORE_MB = [0.0]  # what this trial's records hold (logged at every publish)


def _tree_mb(p: Path) -> float:
    try:
        if p.is_file():
            return p.stat().st_size / 1e6
        return sum(q.stat().st_size for q in p.rglob("*") if q.is_file() and not q.is_symlink()) / 1e6
    except OSError:
        return 0.0


def _manifest(p: Path) -> list:
    try:
        return [{"path": str(q.relative_to(p)), "mb": round(q.stat().st_size / 1e6, 2)}
                for q in sorted(p.rglob("*")) if q.is_file()][:200]
    except OSError:
        return []


def log_keep_max_mb() -> float | None:
    """LAB_LOG_KEEP_MAX_MB: a record's kept files are copied to the trial's logs (synced to the host) only up to this
    size; default: no limit in training (the dispatcher merges the record, kept files included, into the task's
    record), 200 in continuous evals (the record lives in the sandbox; the logs get a keep_manifest.json)."""
    v = ENV.get("LAB_LOG_KEEP_MAX_MB")
    if v:
        return None if float(v) < 0 else float(v)
    return 200.0 if ENV.get("LAB_CONTINUOUS") == "1" else None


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
            keep_mb = _tree_mb(dest / "keep")
            if logs_dir is not None:
                lim = log_keep_max_mb()
                skip = lim is not None and keep_mb > lim
                shutil.copytree(dest, logs_dir / "records" / r.name, dirs_exist_ok=True,
                                ignore=(lambda src, names: ["keep"] if Path(src) == dest else []) if skip else None)
                if skip:  # big kept files (checkpoints) stay in the sandbox's store (fork reads them there)
                    (logs_dir / "records" / r.name / "keep_manifest.json").write_text(json.dumps(
                        {"mb": round(keep_mb, 1), "not_copied_over_mb": lim, "files": _manifest(dest / "keep")}, indent=1))
            STORE_MB[0] += _tree_mb(dest)
            print(f"[lab] published {r.name} ({rec.get('status')}{', auto-submitted' if rec.get('auto_submitted') else ''}): "
                  f"record {_tree_mb(dest):.1f} MB, kept {keep_mb:.1f} MB"
                  + (" (not copied to the logs)" if logs_dir is not None and log_keep_max_mb() is not None
                     and keep_mb > log_keep_max_mb() else "") + f"; store total {STORE_MB[0]:.0f} MB", flush=True)
            sub = dest / str(rec.get("submission") or "")
            if logs_dir is not None and tag and rec.get("status") == "submitted" and sub.is_file():
                (logs_dir / "submissions").mkdir(parents=True, exist_ok=True)
                shutil.copy(sub, logs_dir / "submissions" / f"{tag}.csv")
        except Exception as e:
            print(f"[lab] publish {r.name} failed: {e}", flush=True)
    return ids


def _code() -> str:
    alphabet = "abcdefghijkmnpqrstuvwxyz23456789"  # no 0/o, 1/l look-alikes
    return "".join(secrets.choice(alphabet) for _ in range(int(ENV.get("LAB_DIR_CODE_LEN", "16"))))


def _read_records(root: Path) -> list[dict]:
    out = []
    for f in sorted(root.glob("*/record.json")):
        try:
            out.append(json.loads(f.read_text()))
        except Exception:
            pass
    return out


def _final_cands(store: list[dict]) -> list[dict]:
    lower = ENV.get("LAB_LOWER_IS_BETTER") == "1"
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
    return int(ENV.get("LAB_SEL_MAX_ITER") or 40), float(ENV.get("LAB_SEL_MAX_SECONDS") or 900)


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
             "{top_m}": ENV.get("LAB_SEL_TOP_M") or "8",
             "{direction}": "lower" if ENV.get("LAB_LOWER_IS_BETTER") == "1" else "higher",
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
        jail = Jail.make(d.name)
        if jail is not None:
            jail.chown(d)
        st = {"conv": None}
        why = {}
        done = threading.Event()
        t_end = t0 + max_seconds
        DEADLINES[d.name] = {"t_end": t_end, "warn": min(warn_seconds(), max_seconds / 3), "kind": "selector",
                             "tag": "selector", "warned": False}

        def stop(reason):
            why.setdefault("r", reason)
            _async_pause(st["conv"])

        def body():
            try:
                conv = Conversation(agent=make_agent(model, api_key, base_url, sel_dir=d, jail=jail), workspace=str(d),
                                    max_iteration_per_run=max_iter)
                st["conv"] = conv

                def watch():  # the nomination ends the selection
                    while not done.wait(2.0):
                        if (d / ".nominated").exists():
                            stop("nominate")
                            return
                threading.Thread(target=watch, daemon=True).start()
                conv.send_message(selector_prompt(instruction, len(cands), max_seconds, max_iter))
                conv.run()
                # LAB_SEL_NUDGES: the selector ended without nominating while time and steps remain -> tell it what
                # is left and continue the SAME conversation (steps count across continuations).
                while (sel["nudges"] < int(ENV.get("LAB_SEL_NUDGES") or 0) and "r" not in why
                       and not (d / ".nominated").exists()):
                    left_s, left_it = t_end - time.time(), max_iter - _count_calls(conv)
                    if left_s < float(ENV.get("LAB_SEL_NUDGE_MIN_SECONDS") or 60) or left_it < int(ENV.get("LAB_SEL_NUDGE_MIN_STEPS") or 2):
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
            except Exception as e:
                sel["status"] = f"error: {type(e).__name__}: {e}"[:500]

        th = threading.Thread(target=body, daemon=True, name="lab-selector")
        th.start()
        th.join(max_seconds)
        if th.is_alive():
            stop("time")
            th.join(float(ENV.get("LAB_SEL_GRACE_SECONDS") or 60))
        if th.is_alive():  # watchdog: the final answer must not wait on a stuck selector
            sel["watchdog"] = "forced"
            print("[lab] selector: watchdog: still running after its deadline + grace: killing its processes", flush=True)
            if jail is not None:
                jail.kill()
            th.join(float(ENV.get("LAB_FORCE_JOIN_SECONDS") or 30))
            if th.is_alive():
                sel["watchdog"] = "abandoned"
                ABANDONED.append("selector")
        done.set()
        if jail is not None:
            jail.kill()
        DEADLINES.pop(d.name, None)
        conv = st["conv"]
        sel["ended_by"] = why.get("r", "agent")
        sel["calls"] = _count_calls(conv) if conv is not None else 0
        try:
            with open(log / "events.jsonl", "w") as fh:
                for ev in (list(conv.state.events) if conv is not None else []):
                    try:
                        fh.write(json.dumps({"type": type(ev).__name__, "text": str(ev)[:20000]}) + "\n")
                    except Exception:
                        pass
        except Exception:
            pass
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
    env = ENV.get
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
            kw = {"max_iter": it, "max_seconds": secs}
            if runner is run_experiment:
                kw["hard_deadline"] = t_end  # the watchdog never runs an experiment into the selector's reserved time
            th = threading.Thread(target=runner, args=(tag, d, lab_prompt(instruction, d, secs), model, api_key, base_url,
                                                       trial, logs_dir, results), kwargs=kw, daemon=True)
            th.start()
            threads[tag] = th
            print(f"[lab] start {tag} ({len(threads)} running; {it} steps, {secs / 60:.0f} min; "
                  f"{used} steps used, {cfg['total_steps'] - used - sum(reserved.values())} unreserved)", flush=True)
            if cfg["stagger"]:
                sleep(cfg["stagger"])
            continue
        if not threads:
            break
        # Run-level guard: past the run's end (+ LAB_RUN_GUARD_SECONDS) go straight to the final selection, whatever
        # is still running (its record, if it ever comes, is published by main's safety net).
        if clock() > t_end + float(ENV.get("LAB_RUN_GUARD_SECONDS") or 120):
            print(f"[lab] run deadline passed with {len(threads)} experiment(s) still running "
                  f"({sorted(threads)}): going to the final selection", flush=True)
            ABANDONED.extend(sorted(threads))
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
    model, api_key, base_url = ENV.get("LLM_MODEL"), ENV.get("LLM_API_KEY"), ENV.get("LLM_BASE_URL", "")
    m = re.match(r"^(.*/sessions/)([^/]+)/v1/?$", base_url)
    if not (model and api_key and m):
        print(f"lab runner: need LLM_MODEL, LLM_API_KEY and LLM_BASE_URL=.../sessions/<trial>/v1 (got {base_url!r})", file=sys.stderr)
        sys.exit(1)
    trial = m.group(2)
    logs_dir = Path(a.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    cap_terminal()
    install_jail()
    print(f"[lab] isolation: {'PID namespace per experiment, as ' + _user(None)[3] if isolate_on() else 'off'} "
          f"(runner uid {os.geteuid()}); auto-submit {'on' if auto_submit_on() else 'off'}; time warning "
          f"{warn_seconds():.0f}s; watchdog grace {_grace():.0f}s", flush=True)
    (LAB_DIR / "store").mkdir(parents=True, exist_ok=True)
    env = ENV.get
    (LAB_DIR / "config.json").write_text(json.dumps({
        "validate": env("LAB_VALIDATE", "on") != "off", "lower_is_better": env("LAB_LOWER_IS_BETTER") == "1",
        "min_field_chars": int(env("LAB_MIN_FIELD_CHARS") or 20), "validate_cap": int(env("LAB_VALIDATE_CAP") or 0),
        "keep_max_mb": float(env("LAB_KEEP_MAX_MB") or 200), "code_max_mb": float(env("LAB_CODE_MAX_MB") or 10),
        "code_file_max_mb": float(env("LAB_CODE_FILE_MAX_MB") or 2),
        "submission_max_mb": float(env("LAB_SUBMISSION_MAX_MB") or 500), "sel_top_m": int(env("LAB_SEL_TOP_M") or 8),
        "sel_tagsets": env("LAB_SEL_TAGSETS") == "1", "sel_field_chars": int(env("LAB_SEL_FIELD_CHARS") or 400),
        "auto_submit": env("LAB_AUTO_SUBMIT", "1") != "0",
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
    print(f"[lab] done: {len(store)} record(s) ({sum(r.get('status') == 'submitted' for r in store)} submitted, "
          f"{sum(bool(r.get('auto_submitted')) for r in store)} auto-submitted)", flush=True)
    if ABANDONED:  # a stuck conversation thread must not keep the process (and the trial) alive
        print(f"[lab] exiting with abandoned conversation(s): {ABANDONED}", flush=True)
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
