"""The agent side of ingest: stream a conversation's captured calls to the experience service as they happen
(docs/agents/EXPERIENCE_AND_CREDIT.md §3.3). A CallSink listener queues each call record; a thread posts them in
small batches (idempotent by seq, retried); close() flushes and ends the experience with its step count. A service that
stays down never blocks the agent: the trial dir keeps the ATIF trajectory and the Harbor plugin backfills from it."""
from __future__ import annotations

import queue
import threading
import time

from .outcomes import step_from_call


class ExperienceStream:
    def __init__(self, client, exp: str, meta: dict, batch: int = 8, interval: float = 2.0):
        import uuid

        # one attempt id per stream: a rerun of the trial (Harbor job resume) replaces an ungraded attempt's steps
        meta = {**meta, "attempt": meta.get("attempt") or uuid.uuid4().hex}
        self.client, self.exp, self.meta = client, exp, meta
        self.batch, self.interval = batch, interval
        self.q: queue.Queue = queue.Queue()
        self.seq = 0
        self.sent = 0
        self.failed: str | None = None
        self._stop = threading.Event()
        self._opened = False
        self._lock = threading.Lock()
        self._t = threading.Thread(target=self._run, name=f"exp-stream-{exp}", daemon=True)
        self._t.start()

    def on_call(self, rec: dict) -> None:
        """CallSink listener: one accepted model call."""
        with self._lock:
            self.q.put(step_from_call(rec, self.seq))
            self.seq += 1

    def _flush(self, steps: list[dict]) -> None:
        if not self._opened:
            self.client.open(self.exp, **self.meta)
            self._opened = True
        for i in range(0, len(steps), self.batch):
            self.client.add_steps(self.exp, steps[i:i + self.batch])
            self.sent += len(steps[i:i + self.batch])

    def _drain(self) -> list[dict]:
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out

    def _run(self) -> None:
        pending: list[dict] = []
        while not (self._stop.is_set() and self.q.empty() and not pending):
            time.sleep(0 if self._stop.is_set() else self.interval)
            pending += self._drain()
            if not pending or self.failed:
                if self.failed:
                    pending = []
                continue
            try:
                self._flush(pending)
                pending = []
            except Exception as e:  # noqa: BLE001 - the plugin backfills from the trial dir
                self.failed = f"{type(e).__name__}: {e}"
                print(f"[experience] stream {self.exp}: {self.failed} (the Harbor plugin backfills)", flush=True)

    def close(self, ended_by: str | None = None, timeout: float = 120.0) -> dict:
        self._stop.set()
        self._t.join(timeout)
        if self.failed or self._t.is_alive():
            return {"sent": self.sent, "failed": self.failed or "flush timed out"}
        try:
            if not self._opened:
                self.client.open(self.exp, **self.meta)
            end = self.client.end(self.exp, self.seq, ended_by=ended_by)
            return {"sent": self.sent, "end": end}
        except Exception as e:  # noqa: BLE001
            return {"sent": self.sent, "failed": f"{type(e).__name__}: {e}"}
