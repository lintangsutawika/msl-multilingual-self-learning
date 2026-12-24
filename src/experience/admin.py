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


def admin_token(store: Path) -> str:
    f = Path(store) / "admin_token"
    return f.read_text().strip() if f.exists() else ""


def wait_url(store: Path, timeout: float, poll: float = 5.0) -> str | None:
    """The service URL once service.json exists and /v1/health answers 200 (None after `timeout` seconds)."""
    t0 = time.time()
    while True:
        try:
            url = service_url(Path(store))
            code, _ = _http(url, "GET", "/v1/health", "")
            if code == 200:
                return url
        except Exception:
            pass
        if time.time() - t0 >= timeout:
            return None
        time.sleep(poll)


def create_run(store: Path, run: str, cfg: dict) -> Path:
    """Create the run (idempotent: an existing run with the same config is fine); returns its token FILE path."""
    url = service_url(Path(store))
    code, out = _http(url, "POST", "/v1/runs", admin_token(store), {"run": run, "config": cfg})
    if code == 409:
        code, cur = _http(url, "GET", f"/v1/runs/{run}", admin_token(store))
        diff = {k: (cur["config"].get(k), v) for k, v in cfg.items() if cur["config"].get(k) != v}
        if diff:
            raise RuntimeError(f"run {run} exists with another config: {diff}")
    elif code != 200:
        raise RuntimeError(f"create {run}: {code} {out}")
    return Path(store) / "runs" / run / "token"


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
        url = wait_url(store, a.timeout)
        if url:
            print(url)
            return 0
        print(f"experience service at {store} not up after {a.timeout:.0f}s", file=sys.stderr)
        return 1
    url = service_url(store)
    if a.cmd == "create":
        try:
            print(create_run(store, a.run, json.loads(a.config)))
        except RuntimeError as e:
            print(str(e), file=sys.stderr)
            return 1
        return 0
    code, out = _http(url, "GET", f"/v1/runs/{a.run}/metrics", admin)
    txt = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt if not a.out else a.out)
    return 0 if code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
