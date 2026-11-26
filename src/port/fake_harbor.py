"""Fake `harbor run` for dispatcher load tests (DISPATCH_HARBOR=<this file>): no sandbox, no agent. It parses the
arguments dispatch.py passes, optionally imports harbor (FAKE_HARBOR_IMPORT=1, to pay the real process's import cost
and memory), makes FAKE_HARBOR_CALLS chat calls through the trial's forwarder session (FAKE_HARBOR_BASE replaces the
pod-only http://llm:<port> host), sleeps FAKE_HARBOR_SECS between them, and writes <jobs dir>/<trial>/<trial>__fake/
result.json like a finished harbor trial. SIGTERM ends it early (exit 143), as harbor does.
"""
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

if os.environ.get("FAKE_HARBOR_IMPORT") == "1":
    import harbor.cli.main  # noqa: F401  (the real CLI's import cost)
import httpx


def main() -> int:
    argv = sys.argv[1:]
    ae = {}
    job = out = None
    for i, x in enumerate(argv):
        if x == "--ae":
            k, v = argv[i + 1].split("=", 1)
            ae[k] = v
        elif x == "--job-name":
            job = argv[i + 1]
        elif x == "-o":
            out = argv[i + 1]
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    base = ae["LLM_BASE_URL"]
    if os.environ.get("FAKE_HARBOR_BASE"):
        base = os.environ["FAKE_HARBOR_BASE"].rstrip("/") + base[base.index("/sessions/"):]
    secs = float(os.environ.get("FAKE_HARBOR_SECS", "5"))
    msgs = [{"role": "user", "content": "task"}]
    ok = 0
    t0 = time.time()
    with httpx.Client(timeout=600) as c:
        for _ in range(int(os.environ.get("FAKE_HARBOR_CALLS", "5"))):
            time.sleep(secs * random.random() * 2)
            r = c.post(f"{base}/chat/completions", headers={"authorization": f"Bearer {ae['LLM_API_KEY']}"},
                       json={"model": "x", "messages": msgs})
            if r.status_code == 200:
                ok += 1
                msgs += [{"role": "assistant", "content": r.json()["choices"][0]["message"]["content"]},
                         {"role": "user", "content": "more"}]
    d = Path(out) / job / f"{job}__fake"
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps({"trial_name": job, "fake": True, "calls_ok": ok,
                                               "seconds": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
