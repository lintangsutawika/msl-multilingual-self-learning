"""Thread -> asyncio bridge to a Harbor environment (docs/agents/EXTERNAL_LAB_AGENT.md §2 "Threads <-> asyncio").

OpenHands conversations (and their tool executors) run in host threads; Harbor's environment is asyncio. Every call
goes through Bridge.exec / upload / download, which submits the coroutine to Harbor's loop with
run_coroutine_threadsafe and waits for it with a timeout. Every bridged call is cancellable: Bridge.close() cancels
the pending ones and refuses new ones (BridgeClosed), so a tool call stuck in an exec always returns (the watchdog's
force-stop, Harbor's cancellation of run()). Never call it from the loop's own thread (it would deadlock).

Stats: per kind (tmux, read, fe, lab, ...) count and latency samples, for Stage 1's exec latency / throughput figures.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import math
import threading
import time
from pathlib import Path


class BridgeClosed(RuntimeError):
    """The bridge was closed (the trial is ending): no more sandbox calls."""


class ExecStats:
    MAX_SAMPLES = 200_000

    def __init__(self):
        self._lock = threading.Lock()
        self.t0 = time.time()
        self.lat: dict[str, list[float]] = {}
        self.errors: dict[str, int] = {}

    def add(self, kind: str, seconds: float, ok: bool = True) -> None:
        with self._lock:
            v = self.lat.setdefault(kind, [])
            if len(v) < self.MAX_SAMPLES:
                v.append(seconds)
            if not ok:
                self.errors[kind] = self.errors.get(kind, 0) + 1

    @staticmethod
    def _q(v: list[float], q: float) -> float | None:
        if not v:
            return None
        s = sorted(v)
        return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]

    def summary(self) -> dict:
        with self._lock:
            el = max(time.time() - self.t0, 1e-9)
            out = {"seconds": round(el, 1), "kinds": {}}
            alls: list[float] = []
            for k, v in sorted(self.lat.items()):
                alls += v
                out["kinds"][k] = {"n": len(v), "per_s": round(len(v) / el, 3),
                                   "mean_ms": round(1000 * sum(v) / len(v), 1) if v else None,
                                   "p50_ms": round(1000 * self._q(v, 0.5), 1) if v else None,
                                   "p99_ms": round(1000 * self._q(v, 0.99), 1) if v else None,
                                   "max_ms": round(1000 * max(v), 1) if v else None,
                                   "errors": self.errors.get(k, 0)}
            out["all"] = {"n": len(alls), "per_s": round(len(alls) / el, 3),
                          "p50_ms": round(1000 * self._q(alls, 0.5), 1) if alls else None,
                          "p99_ms": round(1000 * self._q(alls, 0.99), 1) if alls else None}
            return out


class Bridge:
    def __init__(self, environment, loop: asyncio.AbstractEventLoop, default_timeout: float = 600.0):
        self.env, self.loop, self.default_timeout = environment, loop, float(default_timeout)
        self.closed = False
        self._lock = threading.Lock()
        self._futs: set = set()
        self.stats = ExecStats()

    def _run(self, coro, timeout: float, kind: str):
        if self.closed:
            coro.close()
            raise BridgeClosed("the trial is ending")
        try:
            if asyncio.get_running_loop() is self.loop:
                coro.close()
                raise RuntimeError("Bridge called from the event loop's own thread")
        except RuntimeError as e:
            if "own thread" in str(e):
                raise
        fut = asyncio.run_coroutine_threadsafe(coro, self.loop)
        with self._lock:
            self._futs.add(fut)
        t0, ok = time.monotonic(), False
        try:
            r = fut.result(timeout)
            ok = True
            return r
        except concurrent.futures.TimeoutError:
            fut.cancel()
            raise TimeoutError(f"sandbox {kind} call did not return within {timeout:.0f}s") from None
        except concurrent.futures.CancelledError:
            raise BridgeClosed("sandbox call cancelled (the trial is ending)") from None
        finally:
            with self._lock:
                self._futs.discard(fut)
            self.stats.add(kind, time.monotonic() - t0, ok)

    def exec(self, command: str, *, user: str | int | None = "root", env: dict | None = None, cwd: str | None = None,
             timeout: float | None = None, kind: str = "exec"):
        """environment.exec(command) from a host thread. Returns Harbor's ExecResult (stdout, stderr, return_code)."""
        t = float(timeout or self.default_timeout)
        return self._run(self.env.exec(command=command, cwd=cwd, env=env, timeout_sec=max(1, int(math.ceil(t))),
                                       user=user), t + 30.0, kind)

    def upload_file(self, source: Path | str, target: str, timeout: float = 300.0):
        return self._run(self.env.upload_file(source_path=source, target_path=target), timeout, "upload")

    def upload_dir(self, source: Path | str, target: str, timeout: float = 1800.0):
        return self._run(self.env.upload_dir(source_dir=source, target_dir=target), timeout, "upload")

    def download_dir(self, source: str, target: Path | str, timeout: float = 1800.0):
        return self._run(self.env.download_dir(source_dir=source, target_dir=target), timeout, "download")

    def download_file(self, source: str, target: Path | str, timeout: float = 300.0):
        return self._run(self.env.download_file(source_path=source, target_path=target), timeout, "download")

    def cancel_pending(self) -> None:
        """Cancel every pending call (their callers get BridgeClosed); new calls still work (the trial's clean-up)."""
        with self._lock:
            futs = list(self._futs)
        for f in futs:
            f.cancel()

    def close(self) -> None:
        """Refuse new calls and cancel every pending one (their callers get BridgeClosed)."""
        self.closed = True
        with self._lock:
            futs = list(self._futs)
        for f in futs:
            f.cancel()
