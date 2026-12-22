"""Admin CLI of the experience service (launchers; login-node safe: HTTP calls and file reads only).

    python -m src.experience.admin wait   --store DIR [--timeout S]           # until service.json + /v1/health
    python -m src.experience.admin create --store DIR --run RUN --config JSON # creates the run (idempotent)
    python -m src.experience.admin metrics --store DIR --run RUN [--out F]   # the run's pipeline metrics
Prints the service URL (wait) or the run's token file path (create). Never prints a token."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _http(url: str, method: str, path: str, token: str, body=None):
    import httpx

    headers = {"Authorization": f"Bearer {token}"} if token else {}  # "Bearer " alone is an invalid header
    r = httpx.request(method, url.rstrip("/") + path, json=body, headers=headers, timeout=60, trust_env=False)
    return r.status_code, (r.json() if r.content else None)


def service_url(store: Path) -> str:
    return json.loads((store / "service.json").read_text())["url"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["wait", "create", "metrics"])
    ap.add_argument("--store", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--config", default="{}")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    store = Path(a.store)
    admin = (store / "admin_token").read_text().strip() if (store / "admin_token").exists() else ""
    if a.cmd == "wait":
        t0 = time.time()
        while time.time() - t0 < a.timeout:
            try:
                url = service_url(store)
                code, _ = _http(url, "GET", "/v1/health", "")
                if code == 200:
                    print(url)
                    return 0
            except Exception:
                pass
            time.sleep(5)
        print(f"experience service at {store} not up after {a.timeout:.0f}s", file=sys.stderr)
        return 1
    url = service_url(store)
    if a.cmd == "create":
        cfg = json.loads(a.config)
        code, out = _http(url, "POST", "/v1/runs", admin, {"run": a.run, "config": cfg})
        if code == 409:
            code, cur = _http(url, "GET", f"/v1/runs/{a.run}", admin)
            want = {k: v for k, v in cfg.items()}
            diff = {k: (cur["config"].get(k), v) for k, v in want.items() if cur["config"].get(k) != v}
            if diff:
                print(f"run {a.run} exists with another config: {diff}", file=sys.stderr)
                return 1
        elif code != 200:
            print(f"create {a.run}: {code} {out}", file=sys.stderr)
            return 1
        print(store / "runs" / a.run / "token")
        return 0
    code, out = _http(url, "GET", f"/v1/runs/{a.run}/metrics", admin)
    txt = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt if not a.out else a.out)
    return 0 if code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
