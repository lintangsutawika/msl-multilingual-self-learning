"""MLE-bench data from a data server: evaluation jobs download what they need instead of reading a shared disk.

For a setup where the data lives on one machine (the data host) and the evaluation jobs run elsewhere. Standard
library only, so it runs in any Python >= 3.11 on either side.

Data host (has the data and the repo):
    scripts/prepare_mlebench.sh lite --data DATA ...              # download, as usual
    OUT=TASKS scripts/mlebench_tasks.sh lite --data DATA --mount-data # split + build, as usual
    python -m src.benchmarks.mlebench.datasource pack TASKS/mlebench-low-split/* --out ROOT
    python -m src.benchmarks.mlebench.datasource serve --root ROOT --port 8765 --token-file TOKEN_FILE

`pack` writes, per competition, three archives and a manifest (sha256 and sizes of each):
    ROOT/data/<comp>/public.tar        the public data the agent sees (valsplit/public)
    ROOT/data/<comp>/private_val.tar   the validation answers (graded on the evaluation host, never mounted)
    ROOT/tasks/<level dir>/<comp>.tar  the Harbor task; task.toml names the two archives (public_data_url,
                                       val_answers_url) with their sha256 and unpacked size instead of local paths;
                                       the test answers are in its tests/
    ROOT/manifest.json
ROOT and everything in it is readable by its owner only (the archives hold answers). Packing again adds or replaces
competitions; the others stay. `serve` is a plain HTTP file server that requires the token (header
"Authorization: Bearer <token>") and answers Range requests, so e.g. `curl -C -` can resume; `fetch` itself restarts a
failed download. Any web server that checks the same header can serve ROOT instead.

Evaluation side: an env file (mode 600) with MLEDATA_URL (the server's URL) and MLEDATA_TOKEN; then
    python -m src.benchmarks.mlebench.datasource fetch-tasks --env-file ~/.config/msl/mledata.env --out TASKS [COMP ...]
    DATA_ENV_FILE=~/.config/msl/mledata.env src/benchmarks/mlebench/run_babel.sh TASKS/mlebench-low-split/<comp>
run_babel.sh downloads a task's public data once per node into its node-local stage (same lock and eviction as a
staged copy from the shared disk) and its validation answers into the same user-only stage (never mounted), checking
each archive against the sha256 in task.toml. A task is thus pinned to the data it was packed with, and a node that
already holds that data runs it without the server. The token is read from the env file only: it is on no command
line and in no job config.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CHUNK = 1 << 20
MANIFEST = "manifest.json"


# ---------------------------------------------------------------------------------------------------- data host: pack
def _tar_to(src: Path, dest: Path, *, prefix: str | None = None) -> dict:
    """tar `src` (its contents, or `src` itself under the name `prefix`) into `dest`; returns sha256 and sizes.
    The same files give the same archive (names sorted), so repacking unchanged data keeps every task's pins valid."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tar = ["tar", "-ch", "--sort=name"]  # -h: follow symlinks, so the archive holds the files themselves
    if prefix is None:  # the contents of src
        cmd = [*tar, "-C", str(src), "-f", "-", "."]
    else:
        cmd = [*tar, "-C", str(src.parent), "-f", "-", "--transform", f"s,^{src.name},{prefix},", src.name]
    h, n = hashlib.sha256(), 0
    tmp = dest.with_name(dest.name + ".part")
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p, open(tmp, "wb") as f:
        while chunk := p.stdout.read(CHUNK):
            h.update(chunk)
            f.write(chunk)
            n += len(chunk)
    if p.returncode:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"tar of {src} failed ({p.returncode})")
    os.replace(tmp, dest)
    unpacked = int(subprocess.run(["du", "-sbL", str(src)], capture_output=True, text=True, check=True).stdout.split()[0])
    return {"sha256": h.hexdigest(), "bytes": n, "unpacked_bytes": unpacked}


def _rewrite_toml(text: str, public: dict, val_answers: dict) -> str:
    """Local data paths -> archive paths relative to the server's root, with each archive's sha256 and unpacked size
    (the task is pinned to this data; run_babel.sh needs no server round trip to check or size it)."""
    out, done = [], set()
    for line in text.splitlines():
        for key, e, note in (("public_data", public, "downloaded and mounted at /workspace/public"),
                             ("val_answers", val_answers, "downloaded to the host, graded there")):
            if line.startswith(f"{key} = "):
                line = (f'{key}_url = "{e["path"]}"  # {note}\n'
                        f'{key}_sha256 = "{e["sha256"]}"\n{key}_unpacked_bytes = {e["unpacked_bytes"]}')
                done.add(key)
        out.append(line)
    if done != {"public_data", "val_answers"}:
        raise RuntimeError(f"task.toml: no line for {sorted({'public_data', 'val_answers'} - done)}")
    return "\n".join(out) + "\n"


def pack(task_dirs: list[Path], root: Path) -> None:
    os.umask(0o077)  # the archives hold answers: readable by the owner only
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)
    mpath = root / MANIFEST
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"version": 1, "competitions": {}}
    for task in task_dirs:
        task = task.resolve()
        meta = tomllib.loads((task / "task.toml").read_text())["metadata"]
        comp = meta["competition_id"]
        if "public_data" not in meta or "val_answers" not in meta:
            sys.exit(f"{task}: not a split task built with --mount-data (needs public_data and val_answers)")
        level = task.parent.name
        print(f"pack {comp} ({level})", flush=True)
        entry = {"level_dir": level, "packed": time.strftime("%Y-%m-%d %H:%M")}
        entry["public"] = {"path": f"data/{comp}/public.tar",
                           **_tar_to(Path(meta["public_data"]), root / "data" / comp / "public.tar")}
        entry["val_answers"] = {"path": f"data/{comp}/private_val.tar",
                                **_tar_to(Path(meta["val_answers"]), root / "data" / comp / "private_val.tar")}
        with tempfile.TemporaryDirectory(dir=root) as tmp:  # the task with archive paths instead of local paths
            t = Path(tmp) / comp
            shutil.copytree(task, t, symlinks=True)
            (t / "task.toml").write_text(_rewrite_toml((t / "task.toml").read_text(), entry["public"],
                                                       entry["val_answers"]))
            st = (task / "task.toml").stat()  # the original's time: an unchanged task packs to the same archive
            os.utime(t / "task.toml", ns=(st.st_atime_ns, st.st_mtime_ns))
            entry["task"] = {"path": f"tasks/{level}/{comp}.tar",
                             **_tar_to(t, root / "tasks" / level / f"{comp}.tar", prefix=comp)}
        manifest["competitions"][comp] = entry
        tmp = mpath.with_name(MANIFEST + ".part")
        tmp.write_text(json.dumps(manifest, indent=1))
        os.replace(tmp, mpath)
        print(f"  public {entry['public']['bytes'] / 1e9:.2f} GB, val answers "
              f"{entry['val_answers']['bytes'] / 1e6:.1f} MB, task {entry['task']['bytes'] / 1e6:.1f} MB", flush=True)
    print(f"manifest: {mpath} ({len(manifest['competitions'])} competitions)")


# --------------------------------------------------------------------------------------------------- data host: serve
def serve(root: Path, host: str, port: int, token: str) -> None:
    root = root.resolve()
    expected = f"Bearer {token}".encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _file(self) -> Path | None:
            # bytes, not str: compare_digest rejects non-ASCII str (a header decoded as latin-1 can be)
            got = self.headers.get("Authorization", "").encode("latin-1", "replace")
            if not hmac.compare_digest(got, expected):
                self.send_error(401)
                return None
            p = (root / self.path.split("?", 1)[0].lstrip("/")).resolve()
            if root not in p.parents or not p.is_file() or p.name.endswith(".part"):
                self.send_error(404)
                return None
            return p

        def _head(self, p: Path) -> tuple[int, int] | None:
            """Send the headers; returns (start, size), or None after a 416. Only open ranges ("bytes=N-") are
            honored (all a resuming client needs); other Range forms get the whole file, which HTTP allows."""
            size = p.stat().st_size
            start = 0
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes=") and rng[6:].endswith("-") and rng[6:-1].isdigit():
                start = int(rng[6:-1])
                if start and start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return None
            self.send_response(206 if start else 200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size - start))
            if start:
                self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
            self.end_headers()
            return start, size

        def do_HEAD(self):
            if p := self._file():
                self._head(p)

        def do_GET(self):
            if not (p := self._file()) or not (head := self._head(p)):
                return
            start, _ = head
            with open(p, "rb") as f:
                f.seek(start)
                try:
                    shutil.copyfileobj(f, self.wfile, CHUNK)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def log_message(self, fmt, *args):
            sys.stderr.write(f"[{time.strftime('%m-%d %H:%M:%S')}] {self.client_address[0]} {fmt % args}\n")

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    print(f"serving {root} on http://{os.uname().nodename}:{srv.server_address[1]}", flush=True)
    srv.serve_forever()


# --------------------------------------------------------------------------------------------------------- client side
def _env(env_file: str | None) -> tuple[str, str]:
    path = Path(env_file or os.environ.get("DATA_ENV_FILE") or "~/.config/msl/mledata.env").expanduser()
    if not path.is_file():
        sys.exit(f"{path}: no such env file (MLEDATA_URL and MLEDATA_TOKEN; see --env-file / DATA_ENV_FILE)")
    if path.stat().st_mode & 0o077:
        sys.exit(f"{path}: readable by others; chmod 600 it (it holds the data server's token)")
    env = {}
    for line in path.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip("'\"")
    if not env.get("MLEDATA_URL") or not env.get("MLEDATA_TOKEN"):
        sys.exit(f"{path}: needs MLEDATA_URL and MLEDATA_TOKEN")
    return env["MLEDATA_URL"].rstrip("/"), env["MLEDATA_TOKEN"]


class ServerError(Exception):
    """An answer from the data server that retrying will not change (4xx: token, path)."""


def _open(url: str, token: str, rel: str):
    req = urllib.request.Request(f"{url}/{rel}", headers={"Authorization": f"Bearer {token}"})
    try:
        return urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise ServerError(f"{url}: 401 Unauthorized (check MLEDATA_TOKEN)") from None
        if 400 <= e.code < 500:
            raise ServerError(f"{url}/{rel}: HTTP {e.code} {e.reason}") from None
        raise


def manifest(url: str, token: str) -> dict:
    with _open(url, token, MANIFEST) as r:
        return json.load(r)


def _find(man: dict, rel: str) -> dict:
    for entry in man["competitions"].values():
        for part in ("public", "val_answers", "task"):
            if entry[part]["path"] == rel:
                return entry[part]
    sys.exit(f"{rel}: not in the server's manifest")


REPACKED = "the server's archive is not the one this task was packed with (repacked since? run fetch-tasks again)"


def fetch(url: str, token: str, rel: str, sha256: str, dest: Path, tries: int = 3) -> None:
    """Download archive `rel` and unpack it into `dest` (created; must not exist), checking its sha256."""
    if dest.exists():
        sys.exit(f"{dest} exists")
    for attempt in range(1, tries + 1):
        part = dest.with_name(dest.name + ".part")
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        h = hashlib.sha256()
        try:
            with _open(url, token, rel) as r, subprocess.Popen(["tar", "-xf", "-", "-C", str(part)],
                                                                stdin=subprocess.PIPE) as tar:
                while chunk := r.read(CHUNK):
                    h.update(chunk)
                    tar.stdin.write(chunk)
                tar.stdin.close()
            if tar.returncode:
                raise RuntimeError(f"tar exited {tar.returncode}")
            if h.hexdigest() != sha256:
                raise RuntimeError("sha256 mismatch")
            os.replace(part, dest)
            return
        except ServerError:
            shutil.rmtree(part, ignore_errors=True)
            raise
        except (OSError, RuntimeError) as e:  # network errors (URLError is an OSError), truncation, corruption
            shutil.rmtree(part, ignore_errors=True)
            print(f"fetch {rel}: attempt {attempt}/{tries} failed: {e}", file=sys.stderr, flush=True)
            if attempt == tries:
                sys.exit(f"fetch {rel}: {REPACKED}" if "sha256" in str(e) else 1)
            time.sleep(10 * attempt)


def fetch_tasks(url: str, token: str, out: Path, comps: list[str]) -> None:
    man = manifest(url, token)
    for comp in comps or sorted(man["competitions"]):
        entry = man["competitions"].get(comp) or sys.exit(f"{comp}: not on the data server")
        level_dir = out / entry["level_dir"]
        dest = level_dir / comp
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            fetch(url, token, entry["task"]["path"], entry["task"]["sha256"], Path(tmp) / "t")
            level_dir.mkdir(parents=True, exist_ok=True)
            if dest.exists():  # only once the new copy is complete: a failed fetch leaves the old task in place
                old = dest.with_name(f".{comp}.old-{time.strftime('%Y%m%d-%H%M%S')}")
                dest.rename(old)  # keep the previous copy aside rather than delete it
                print(f"{comp}: previous task moved to {old}")
            os.replace(Path(tmp) / "t" / comp, dest)
        print(f"{comp}: task -> {dest} (public data {entry['public']['unpacked_bytes'] / 1e9:.2f} GB on first use)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="archive split tasks (built with --mount-data) and their data under ROOT")
    p.add_argument("tasks", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("serve", help="serve ROOT over HTTP, token required")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--token-file", required=True, help="file holding the token (mode 600)")
    p = sub.add_parser("fetch-tasks", help="download tasks from the server")
    p.add_argument("comps", nargs="*")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--env-file")
    p = sub.add_parser("info", help="(run_babel.sh) print '<sha256> <unpacked bytes>' of an archive")
    p.add_argument("rel")
    p.add_argument("--env-file")
    p = sub.add_parser("fetch", help="(run_babel.sh) download and unpack one archive into DEST")
    p.add_argument("rel")
    p.add_argument("--sha256", required=True)
    p.add_argument("--dest", required=True, type=Path)
    p.add_argument("--env-file")
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.tasks, a.out)
    elif a.cmd == "serve":
        tf = Path(a.token_file).expanduser()
        if tf.stat().st_mode & 0o077:
            sys.exit(f"{tf}: readable by others; chmod 600 it")
        serve(a.root, a.host, a.port, tf.read_text().strip())
    else:
        url, token = _env(a.env_file)
        try:
            if a.cmd == "fetch-tasks":
                a.out.mkdir(parents=True, exist_ok=True)
                fetch_tasks(url, token, a.out.resolve(), a.comps)
            elif a.cmd == "info":
                e = _find(manifest(url, token), a.rel)
                print(e["sha256"], e["unpacked_bytes"])
            else:
                try:  # a repacked archive fails at once, not after the download retries
                    e = _find(manifest(url, token), a.rel)
                except OSError:  # unreachable for now: leave it to fetch's retries
                    e = None
                if e and e["sha256"] != a.sha256:
                    sys.exit(f"fetch {a.rel}: {REPACKED}")
                fetch(url, token, a.rel, a.sha256, a.dest)
        except ServerError as e:
            sys.exit(f"data server: {e}")
        except urllib.error.URLError as e:  # unreachable, or a 5xx from manifest()
            sys.exit(f"data server {url}: {getattr(e, 'reason', e)}")


if __name__ == "__main__":
    main()
