"""WeightPusher: put the trainer engine's saved weights into every engine lent to the run, label them, record them
(docs/port/infra-ownership.md 3.3-3.4). The trainer engine (miles-tinker) only trains and saves; it never talks to a
lent engine.

Full weights (the disk-delta stream miles writes to <trainer run>/backend/weights/delta/weight_vNNNNNN/):
    push_delta(source_dir, file_version)
      1. per lent host, bring the host-local copy <engine_local_dir>/<stream_id> to file_version: SGLang's /pull_weights
         on one engine of the host (its per-host flock makes the others no-ops; host_apply="agent" will hand this to the
         MSL node agent instead, stock SGLang only);
      2. per engine, in parallel, today's frame: pause_generation(retract) -> flush_cache ->
         update_weights_from_disk(model_path=<local>, weight_version=str(label)) -> continue_generation.
      label = offset + file_version - label_shift (label_shift: 0 for msl-kl, whose first publish is the launch save;
      1 for mainline, whose warmup publishes v1 = the loaded weights). A new stream (miles restarted: the delta dir is
      recreated) gets a fresh host-local dir and labels continuing above the last one.
LoRA (adapter dirs):
    push_adapter(src_dir, label)
      hard-links src_dir into <adapter_dir>/<model>@<label>/ (+ version.json), /load_lora_adapter on every lent engine
      (atomic per engine), then current.json; older versions beyond `keep` are unloaded (the forwarder only names
      current.json's adapter, so an older one only serves calls already running on it).

Every push is one line of versions.jsonl. Raises PushError when an engine fails; the record names which.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .agent_channel import AgentChannel, ChannelError
from .records import Records, read_json, write_json


class PushError(RuntimeError):
    pass


def stream_id(delta_dir: str | Path) -> str:
    """The delta dir's device + inode: miles recreates it for every new stream (as DeltaExporter.stream_id)."""
    st = os.stat(delta_dir)
    return f"{st.st_dev}-{st.st_ino}"


def _host(url: str) -> str:
    return url.split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0]


@dataclass
class LentEngines:
    """What the pusher needs from <trainer run>/rollout.json (written by msl_lend.lend)."""
    urls: list[str]
    engine_local_dir: str
    hf_checkpoint: str
    admin_key_file: str | None = None
    lora: bool = False
    adapter_dir: str | None = None
    lora_keep: int = 3
    pool_dir: str | None = None          # <state_root>/<pool_id>: the node agents' weights channel
    nodes: list[int] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_rollout_json(cls, path: str | Path) -> "LentEngines":
        r = json.loads(Path(path).read_text())
        if r.get("status") != "lent":
            raise PushError(f"{path}: status {r.get('status')!r}, not lent")
        return cls(urls=[u.rstrip("/") for u in r["engine_urls"]], engine_local_dir=r["engine_local_dir"],
                   hf_checkpoint=r["hf_checkpoint"], admin_key_file=r.get("admin_api_key_file"),
                   lora=bool(r.get("lora")), adapter_dir=r.get("adapter_dir"), lora_keep=int(r.get("lora_keep") or 3),
                   pool_dir=(str(Path(r["state_root"]) / r["pool_id"]) if r.get("state_root") and r.get("pool_id")
                             else None),
                   nodes=[int(n) for n in r.get("nodes") or []], raw=r)

    @property
    def host_root(self) -> str:
        """The run's host-local dir on every lent host (engine_local_dir's parent; adapters/ and the streams live
        under it)."""
        return os.path.dirname(self.engine_local_dir.rstrip("/"))

    def hosts(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for u in self.urls:
            out.setdefault(_host(u), []).append(u)
        return out


class EngineClient:
    """Keyed JSON calls to one engine (admin key: every route the pusher uses is an SGLang admin route). The key is
    read from its file, never logged."""

    def __init__(self, url: str, key: str | None, timeout: float = 900.0):
        self.url, self._key, self.timeout = url.rstrip("/"), key, timeout

    def call(self, method: str, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"content-type": "application/json",
                                              **({"Authorization": f"Bearer {self._key}"} if self._key else {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            raise PushError(f"{self.url}{path}: HTTP {e.code} {e.read()[:300]!r}") from None
        except OSError as e:
            raise PushError(f"{self.url}{path}: {type(e).__name__}: {e}") from None
        try:
            out = json.loads(raw or b"{}")
        except ValueError:
            out = {"raw": raw[:200].decode("utf-8", "replace")}
        if isinstance(out, dict) and out.get("success") is False:
            raise PushError(f"{self.url}{path}: {out.get('message') or out.get('error_message') or out}")
        return out if isinstance(out, dict) else {"value": out}


class WeightPusher:
    def __init__(self, lent: LentEngines, record_dir: str | Path, *, label_shift: int = 0,
                 pause_mode: str = "retract", model_id: str = "msl", workers: int = 32,
                 client: Callable[[str, str | None], EngineClient] | None = None,
                 log: Callable[[str], None] = lambda s: print(s, flush=True)):
        self.lent, self.rec = lent, Records(record_dir)
        self.label_shift, self.pause_mode, self.model_id, self.workers = int(label_shift), pause_mode, model_id, workers
        key = Path(lent.admin_key_file).read_text().strip() if lent.admin_key_file else None
        self._client = client or (lambda url, k=key: EngineClient(url, k))
        self.log = log
        # host-local work through the pool's node agents (stock SGLang only; adapters loaded from local disk) when every
        # lent node's agent offers it; else the engines' own /pull_weights and adapters read from /groups
        self.channel = (AgentChannel(lent.pool_dir, lent.nodes)
                        if lent.pool_dir and AgentChannel.supported(lent.pool_dir, lent.nodes) else None)
        if self.channel is not None:
            self.log(f"[pusher] host-local work through the node agents of nodes {lent.nodes}")

    # ------------------------------------------------------------------ helpers
    def _each(self, urls: list[str], fn: Callable[[str], Any]) -> dict[str, str]:
        """fn on every url in parallel; {url: "ok" | error}."""
        def one(u):
            try:
                fn(u)
                return u, "ok"
            except Exception as e:  # noqa: BLE001
                return u, f"{type(e).__name__}: {e}"[:500]
        with cf.ThreadPoolExecutor(max_workers=max(1, min(self.workers, len(urls)))) as ex:
            return dict(ex.map(one, urls))

    def current(self) -> dict | None:
        vs = self.rec.versions()
        ok = [v for v in vs if all(r == "ok" for r in (v.get("engines") or {}).values())]
        return ok[-1] if ok else None

    # ------------------------------------------------------------------ full weights
    def label_for(self, sid: str, file_version: int) -> tuple[int, dict]:
        st = self.rec.state()
        if st.get("stream_id") != sid:
            last = st.get("last_label")
            # a new stream: labels continue above the last one (the first new publish gets last + 1)
            offset = 0 if last is None else int(last) + 1 - (file_version - self.label_shift)
            st = {"stream_id": sid, "offset": offset, "last_label": last,
                  "local_dir": f"{self.lent.engine_local_dir.rstrip('/')}/{sid}"}
        return int(st["offset"]) + file_version - self.label_shift, st

    def _save_stream(self, st: dict, **extra) -> None:
        keep = {k: st[k] for k in ("stream_id", "offset", "local_dir") if k in st}
        self.rec.save_state(**keep, mode="full", **{k: v for k, v in extra.items() if v is not None})

    def seed(self, source_dir: str | Path) -> dict[str, str]:
        """pull_weights(0) on one engine per host: materialize the host-local base for this stream (miles' warmup)."""
        sid = stream_id(source_dir)
        _, st = self.label_for(sid, self.label_shift)
        res = self._pull(source_dir, 0, st["local_dir"], sid)
        if any(r != "ok" for r in res.values()):
            raise PushError(f"seed failed: {res}")
        self._save_stream(st, last_label=st.get("last_label"))
        return res

    def _pull(self, source_dir: str | Path, version: int, local: str, sid: str) -> dict[str, str]:
        """Bring every lent host's local copy to `version`: by the node agents (host_apply, stock SGLang), else by
        SGLang's /pull_weights on one engine per host. {host or url: "ok" | error}."""
        if self.channel is not None:
            try:
                out = self.channel.run("delta", local_dir=local, base_dir=self.lent.hf_checkpoint,
                                       source_dir=str(source_dir), target_version=int(version), stream_id=sid)
                return {f"node{n}": "ok" for n in out}
            except ChannelError as e:
                return {"agents": str(e)[:500]}
        return self._each([us[0] for us in self.lent.hosts().values()], lambda u: self._client(u).call(
            "POST", "/pull_weights", {"target_version": int(version), "local_checkpoint_dir": local,
                                      "source_dir": str(source_dir)}))

    def push_delta(self, source_dir: str | Path, file_version: int) -> dict:
        t0 = time.time()
        sid = stream_id(source_dir)
        label, st = self.label_for(sid, int(file_version))
        local = st["local_dir"]
        vdir = Path(source_dir) / f"weight_v{int(file_version):06d}"
        if not (vdir / "model.safetensors.index.json").exists():
            raise PushError(f"{vdir} is not published (no index)")
        pulls = self._pull(source_dir, int(file_version), local, sid)
        if any(r != "ok" for r in pulls.values()):
            self.rec.append({"label": label, "kind": "delta", "stream_id": sid, "file_version": int(file_version),
                             "path": str(vdir), "engines": pulls, "stage": "pull", "push_s": round(time.time() - t0, 3)})
            raise PushError(f"pull of v{file_version} failed: {pulls}")
        t_pull = time.time() - t0

        def reload(u: str) -> None:
            c = self._client(u)
            c.call("POST", "/pause_generation", {"mode": self.pause_mode})
            try:
                if self.pause_mode != "in_place":
                    c.call("POST", "/flush_cache", {})
                c.call("POST", "/update_weights_from_disk", {"model_path": local, "weight_version": str(label)})
            finally:
                c.call("POST", "/continue_generation", {})
        res = self._each(self.lent.urls, reload)
        rec = {"label": label, "kind": "delta", "stream_id": sid, "file_version": int(file_version), "path": str(vdir),
               "engines": res, "pull_s": round(t_pull, 3), "push_s": round(time.time() - t0, 3),
               "pull_via": "agents" if self.channel is not None else "pull_weights"}
        self.rec.append(rec)
        if any(r != "ok" for r in res.values()):
            raise PushError(f"reload of label {label} failed on {[u for u, r in res.items() if r != 'ok']}")
        self._save_stream(st, last_label=label, last_file_version=int(file_version))
        self.log(f"[pusher] v{file_version} -> label {label} on {len(res)} engines in {rec['push_s']:.1f}s "
                 f"(pull {t_pull:.1f}s)")
        return rec

    # ------------------------------------------------------------------ LoRA
    @property
    def adapter_dir(self) -> Path:
        if not self.lent.adapter_dir:
            raise PushError("rollout.json has no adapter_dir (not a LoRA lend)")
        return Path(self.lent.adapter_dir)

    def adapter_name(self, label: int) -> str:
        return f"{self.model_id}@{int(label)}"

    def stage_adapter(self, src_dir: str | Path, label: int) -> Path:
        """<adapter_dir>/<name>/ = hard links of the trainer's committed adapter files + version.json (the trainer may
        retire its own dir; engines and the exporter read ours)."""
        name = self.adapter_name(label)
        dest = self.adapter_dir / name
        if (dest / "version.json").exists():
            return dest
        tmp = self.adapter_dir / f".{name}.partial"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        src = Path(src_dir).resolve()
        n = 0
        for f in sorted(src.iterdir()):
            if f.is_file() and f.suffix in (".safetensors", ".json") and f.name != "tenant.json":
                try:
                    os.link(f, tmp / f.name)
                except OSError:
                    shutil.copy2(f, tmp / f.name)
                n += 1
        if not (tmp / "adapter_config.json").exists() or not any(tmp.glob("adapter_model*.safetensors")):
            shutil.rmtree(tmp, ignore_errors=True)
            raise PushError(f"{src} is not a PEFT adapter dir (adapter_config.json + adapter_model*.safetensors)")
        write_json(tmp / "version.json", {"version": int(label), "name": name, "source": str(src), "files": n})
        os.chmod(tmp, 0o755)
        os.replace(tmp, dest)
        return dest

    def local_adapter(self, name: str) -> str:
        return f"{self.lent.host_root}/adapters/{name}"

    def push_adapter(self, src_dir: str | Path, label: int) -> dict:
        t0 = time.time()
        path = self.stage_adapter(src_dir, label)
        name = self.adapter_name(label)
        t_stage = 0.0
        load_path = str(path)
        if self.channel is not None:
            # one copy per host to local disk, then the host's engines load it from there (not 8 reads of /groups)
            try:
                self.channel.run("adapter", src=str(path), dest=self.local_adapter(name), timeout=900)
                load_path = self.local_adapter(name)
            except ChannelError as e:
                self.log(f"[pusher] host-local staging of {name} failed, engines read {path}: {e}")
            t_stage = time.time() - t0

        def load(u: str) -> None:
            try:
                self._client(u).call("POST", "/load_lora_adapter", {"lora_name": name, "lora_path": load_path})
            except PushError as e:
                if "already loaded" not in str(e):
                    raise
        res = self._each(self.lent.urls, load)
        rec = {"label": int(label), "kind": "adapter", "name": name, "path": str(path), "source": str(src_dir),
               "load_path": load_path, "engines": res, "stage_s": round(t_stage, 3), "push_s": round(time.time() - t0, 3)}
        self.rec.append(rec)
        if any(r != "ok" for r in res.values()):
            raise PushError(f"adapter {name} failed on {[u for u, r in res.items() if r != 'ok']}")
        write_json(self.adapter_dir / "current.json", {"name": name, "version": int(label), "path": str(path),
                                                        "engines": list(self.lent.urls), "t": time.time()})
        self.rec.save_state(mode="lora", last_label=int(label), last_name=name)
        self.retire()
        self.log(f"[pusher] adapter {name} on {len(res)} engines in {rec['push_s']:.1f}s"
                 + (f" (host-local staging {t_stage:.1f}s)" if load_path != str(path) else ""))
        return rec

    def loaded_labels(self) -> list[int]:
        return sorted({int(v["label"]) for v in self.rec.versions()
                       if v.get("kind") == "adapter" and all(r == "ok" for r in v["engines"].values())
                       and not v.get("retired")})

    def retire(self) -> list[str]:
        """Unload adapters older than the newest `lora_keep` (their dirs stay: hf/step_N exports link them)."""
        retired = {int(v["label"]) for v in self.rec.versions() if v.get("kind") == "retire"}
        live = [lb for lb in self.loaded_labels() if lb not in retired]
        old = live[:-max(1, self.lent.lora_keep)]
        out = []
        for lb in old:
            name = self.adapter_name(lb)
            res = self._each(self.lent.urls, lambda u, n=name: self._client(u).call(
                "POST", "/unload_lora_adapter", {"lora_name": n}))
            self.rec.append({"label": lb, "kind": "retire", "name": name, "engines": res})
            out.append(name)
            if self.channel is not None:
                try:   # the host-local copy (the /groups dir stays for the exports)
                    self.channel.submit("remove", paths=[self.local_adapter(name)])
                except OSError:
                    pass
        return out

    # ------------------------------------------------------------------ mainline sampler dirs (watch mode)
    @staticmethod
    def committed_samplers(tinker_root: str | Path) -> list[tuple[int, str, Path]]:
        """mainline miles-tinker's committed sampler exports, oldest commit first: (commit time ns, name, resolved dir)
        for every <root>/<model_id>/sampler_weights/<name> link to a .<name>.<commit_id>/ PEFT dir. Names are the
        sampler version for unnamed saves (1 = the launch save) or the client's name (platoon's checkpoint saves)."""
        out = []
        for link in Path(tinker_root).glob("*/sampler_weights/*"):
            if link.name.startswith("."):
                continue
            try:
                target = link.resolve(strict=True)
                t = os.lstat(link).st_mtime_ns
            except (OSError, RuntimeError):
                continue
            if (target / "adapter_config.json").exists():
                out.append((t, link.name, target))
        return sorted(out)

    def follow_samplers(self, tinker_root: str | Path) -> list[dict]:
        """Push every newly committed sampler adapter, in commit order. Label = the previous label + 1 (one sampler
        save per step, named or not: launch = 1, after k steps = k + 1, SPOOL_VERSION_SHIFT -1); a commit is pushed
        once (keyed by its physical dir, so a re-save under a name is a new version)."""
        st = self.rec.state()
        seen = set(st.get("pushed_dirs") or [])
        last = st.get("last_label")
        done = []
        for _t, name, path in self.committed_samplers(tinker_root):
            if path.name in seen:
                continue
            label = 1 if last is None else int(last) + 1
            done.append(self.push_adapter(path, label))
            seen.add(path.name)
            last = label
            self.rec.save_state(pushed_dirs=sorted(seen), last_sampler_name=name)
        return done


def read_state(record_dir: str | Path) -> dict:
    return read_json(Path(record_dir) / "pusher.json", {}) or {}
