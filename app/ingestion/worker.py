"""Async worker pool with retries. Raw messages are persisted *before* enqueueing, so a failure
never loses data; failed messages stay queryable via status and are re-queued on restart."""
from __future__ import annotations
import asyncio
import logging

log = logging.getLogger(__name__)


class IndexingWorker:
    def __init__(self, processor, sqlite, workers: int = 2, max_retries: int = 3, on_event=None, retry_failed_on_start: bool = False):
        self.p, self.sql, self.n, self.max_retries = processor, sqlite, workers, max_retries
        self.queue: asyncio.Queue = asyncio.Queue()
        self.tasks: list[asyncio.Task] = []
        self.waiters: dict[tuple[str, str], list[asyncio.Future]] = {}
        self.on_event = on_event          # callback(event_name, **fields) for metrics
        self.pending = 0
        self.retry_failed_on_start = retry_failed_on_start

    async def start(self) -> None:
        self.tasks = [asyncio.create_task(self._run(i)) for i in range(self.n)]
        for m in self.sql.unfinished(include_failed=self.retry_failed_on_start):   # resume work interrupted by a crash/restart
            self.enqueue(m["session_id"], m["message_id"])

    async def stop(self) -> None:
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    def enqueue(self, session_id: str, message_id: str) -> None:
        self.pending += 1
        self.queue.put_nowait((session_id, message_id, 0))

    def wait_for(self, session_id: str, message_id: str) -> asyncio.Future:
        fut = asyncio.get_running_loop().create_future()
        m = self.sql.get_message(session_id, message_id)
        if m and m["status"] in ("indexed", "failed", "deleted"):
            fut.set_result(m["status"])
        else:
            self.waiters.setdefault((session_id, message_id), []).append(fut)
        return fut

    def _resolve(self, key, status: str) -> None:
        for f in self.waiters.pop(key, []):
            if not f.done():
                f.set_result(status)

    async def _run(self, wid: int) -> None:
        while True:
            sid, mid, attempt = await self.queue.get()
            try:
                await self.p.process(sid, mid)
                m = self.sql.get_message(sid, mid)
                if self.on_event and m and m.get("indexed_at"):
                    self.on_event("index_lag_ms", (m["indexed_at"] - m["received_at"]) * 1000)
                self.pending -= 1
                self._resolve((sid, mid), "indexed")
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                log.warning("indexing %s/%s failed (attempt %d): %s", sid, mid, attempt + 1, e)
                if attempt + 1 < self.max_retries:
                    self.sql.set_status(sid, mid, "received", error=str(e))
                    # non-blocking backoff: the worker is free to take other messages meanwhile (v0.2 slept inside the worker)
                    asyncio.get_running_loop().call_later(0.05 * 2 ** attempt, self.queue.put_nowait, (sid, mid, attempt + 1))
                else:
                    self.sql.set_status(sid, mid, "failed", error=str(e))
                    self.pending -= 1
                    self._resolve((sid, mid), "failed")
            finally:
                self.queue.task_done()
