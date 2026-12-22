#!/usr/bin/env python3
"""The external lab agent's helper in the sandbox (docs/agents/EXTERNAL_LAB_AGENT.md §4, §8). Runs as root with the
OpenHands venv's python (/opt/openhands-sdk-venv/bin/python, >= 3.10; MSL_LAB_PURE=1: no OpenHands import); the lab logic stays in src/rollout/lab_runner.py (uploaded next to this file, imported without
OpenHands) and the `experiments` CLI (/usr/local/bin/experiments), so records, auto-submits, publishing and the final
answer are byte-for-byte what the in-sandbox runner does. The LAB_* configuration comes in the environment of the exec.

    lab_sandbox.py config <base64 json>            write <LAB_DIR>/config.json, create store/ and fe/
    lab_sandbox.py exp-init DIR USER               the experiment's folders, owned by USER; prints {"uid","gid",...}
    lab_sandbox.py jail-start NAME USER            PID namespace holder (lab_runner.Jail); prints {"holder","pid1",...}
    lab_sandbox.py jail-kill HOLDER PID1           end it (and everything in it)
    lab_sandbox.py exp-end DIR TAG TRIAL CALLS SECS ENDED_BY NOTES_B64
                                                   auto-submit / no-submission record if none, then publish to the
                                                   store, /logs/agent/records/<id>/ and /logs/agent/submissions/<tag>.csv
    lab_sandbox.py candidates                      the selector's candidates (experiments candidates), JSON
    lab_sandbox.py final NOMINEE BESTVAL           lab_runner.choose_final over the store ("-" = none), JSON
    lab_sandbox.py records                         the store's records, JSON
    lab_sandbox.py screen SOCK PANE SINCE MAX_S    capture-pane -J -pS - of PANE, waiting up to MAX_S for its md5 to
                                                   differ from SINCE (remote tmux reads, src/agents/remote_tmux.py)
"""
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _lr():
    import lab_runner  # /installed-agent/lab_runner.py (src/rollout/lab_runner.py)
    return lab_runner


def _out(obj):
    sys.stdout.write("@@MSL_LAB@@" + json.dumps(obj) + "\n")
    sys.stdout.flush()


def cmd_screen(sock, pane, since, max_s):
    t_end = time.monotonic() + float(max_s)
    argv = ["tmux", "-S", sock, "capture-pane", "-J", "-pS", "-", "-t", pane]
    while True:
        r = subprocess.run(argv, capture_output=True)
        if r.returncode != 0:
            sys.stderr.write(r.stderr.decode("utf-8", "backslashreplace"))
            return r.returncode
        text = r.stdout.decode("utf-8", "backslashreplace")
        if hashlib.md5(text.encode("utf-8", "backslashreplace")).hexdigest() != since or time.monotonic() >= t_end:
            sys.stdout.write(text)
            return 0
        time.sleep(0.05)


def cmd_config(b64):
    lr = _lr()
    cfg = json.loads(base64.b64decode(b64).decode())
    lab = lr.LAB_DIR
    for d in (lab, lab / "store", lab / "fe", lab / "tmux"):
        d.mkdir(parents=True, exist_ok=True)
    os.chmod(lab, 0o1777)
    os.chmod(lab / "store", 0o1777)
    os.chmod(lab / "fe", 0o711)
    os.chmod(lab / "tmux", 0o700)
    (lab / "config.json").write_text(json.dumps(cfg))
    _out({"ok": True})
    return 0


def cmd_exp_init(d, user):
    lr = _lr()
    d = Path(d)
    for sub in (".tmp", ".cache/matplotlib", ".records"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    fe = lr.LAB_DIR / "fe" / d.name
    fe.mkdir(parents=True, exist_ok=True)
    uid, gid, home, name = lr._user(user)
    if uid != 0:
        for p in (d, fe):
            for root, dirs, files in os.walk(p):
                for x in [root] + [os.path.join(root, f) for f in files]:
                    try:
                        os.lchown(x, uid, gid)
                    except OSError:
                        pass
    _out({"uid": uid, "gid": gid, "home": home, "user": name, "fe": str(fe)})
    return 0


def cmd_jail_start(name, user):
    lr = _lr()
    if not lr.isolate_on():
        _out({"jail": None, "why": "isolation off (LAB_ISOLATE=0, not root, or no unshare/nsenter)"})
        return 0
    j = lr.Jail(name, user)
    try:
        j.start()
    except Exception as e:
        j.kill()
        _out({"jail": None, "why": f"{type(e).__name__}: {e}"})
        return 0
    _out({"jail": {"holder": j.holder.pid, "pid1": j.pid1, "mount_proc": j.mount_proc, **j.env()}})
    os._exit(0)  # leave the holder running (no Popen clean-up)


def cmd_jail_kill(holder, pid1):
    for p in (pid1, holder):
        try:
            os.kill(int(p), 9)
        except (OSError, ValueError):
            pass
    _out({"ok": True})
    return 0


def cmd_exp_end(d, tag, trial, calls, secs, ended_by, notes_b64):
    lr = _lr()
    d = Path(d)
    calls, secs = int(calls), float(secs)
    notes = base64.b64decode(notes_b64).decode() if notes_b64 not in ("", "-") else ""
    submitted = (d / ".submitted").exists()
    auto, err = None, None
    if not submitted and not any((d / ".records").glob("*/record.json")):
        cli = lr._cli()
        if lr.auto_submit_on() and hasattr(cli, "auto_submit_record"):
            try:
                reason = {"time": "time cap", "steps": "step cap", "agent": "agent's stop", "crash": "crash"}.get(
                    ended_by, ended_by)
                auto = cli.auto_submit_record(d, d / ".records", calls, secs, reason, notes)
            except Exception as e:
                err = f"auto-submit failed: {type(e).__name__}: {e}"
                print(f"[lab] {tag}: {err}", flush=True)
        if auto is None:
            try:
                cli.nosub_record(d, d / ".records", calls, secs)
            except Exception as e:
                err = f"no-submission record failed: {e}"
                print(f"[lab] {err}", flush=True)
    logs = Path(os.environ.get("LAB_LOGS_DIR") or "/logs/agent")
    logs.mkdir(parents=True, exist_ok=True)
    ids = lr.publish(d, tag, trial, logs)
    recs = []
    for i in ids:
        try:
            recs.append(json.loads((lr.LAB_DIR / "store" / i / "record.json").read_text()))
        except Exception:
            pass
    _out({"submitted": submitted, "auto": auto, "ids": ids, "records": recs, "error": err})
    return 0


def cmd_candidates():
    lr = _lr()
    cli = lr._cli()
    cands = cli.candidates()
    _out([{"id": r["id"], "score": cli.shown(r), "seq": r.get("seq")} for r in cands])
    return 0


def cmd_final(nominee, bestval):
    lr = _lr()
    store = lr._read_records(lr.LAB_DIR / "store")
    nom = None if nominee == "-" else nominee
    bv = None if bestval == "-" else bestval
    if os.environ.get("LAB_FINAL_MODE") == "selector":
        final = lr.choose_final(store, nominee=nom, bestval_id=bv,
                                bestval_dest=str(Path("/workspace/predictions.csv").with_name("predictions_bestval.csv")))
    else:
        final = lr.choose_final(store)
    _out({"final": final, "store": store})
    return 0


def cmd_records():
    lr = _lr()
    _out({"store": lr._read_records(lr.LAB_DIR / "store"), "archive": lr._read_records(lr.LAB_DIR / "archive")})
    return 0


def main(argv):
    cmds = {"screen": cmd_screen, "config": cmd_config, "exp-init": cmd_exp_init, "jail-start": cmd_jail_start,
            "jail-kill": cmd_jail_kill, "exp-end": cmd_exp_end, "candidates": cmd_candidates, "final": cmd_final,
            "records": cmd_records}
    if len(argv) < 2 or argv[1] not in cmds:
        print(__doc__, file=sys.stderr)
        return 2
    return cmds[argv[1]](*argv[2:])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
