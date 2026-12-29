"""Overload control: bounded encoder service with admission control, work expiry and read-over-write priority.

Problem (v0.2, observed at 40 rps offered, bge on CPU): every query's encode went to asyncio's default thread pool with no
bound; threads piled up, throughput fell BELOW the simple capacity estimate and latency grew without limit. The ladder's
deadline clock also started at handler entry, so queueing before it was never counted, and a timed-out wait could not cancel the
thread that was already running (it only stopped waiting for it).

This module provides
  * Overloaded           - raised instead of queueing forever (API -> HTTP 503 + Retry-After; ladder degrades to lexical-only)
  * EncoderService       - at most `workers` encodes run. A new query encode is ADMITTED only if its expected queueing delay
                           (queued ahead x EWMA service time / workers) is <= max_wait_ms AND, when the request has a deadline,
                           expected wait + service still fits inside it. `queue_max` is a hard backstop.
                           (A count bound alone sheds harmlessly-cheap bursts; a delay bound adapts to the encoder's real speed.)
                           Work whose deadline passed while it waited is DROPPED before it starts (a running encode cannot be
                           killed; a queued one can be skipped).
  * PriorityGate         - queries always get the encoder before ingest embedding (the write lane must not slow the read lane).
                           Ingest is non-preemptive: at most one in-flight ingest batch delays a query.
  * request clock        - `t_arrival` stamped by ASGI middleware at request arrival, so queue time is charged to the deadline.
Policy OVERLOAD_POLICY=shed (default) | off (legacy unbounded behaviour; kept to reproduce and compare the collapse).
"""
from __future__ import annotations
import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional


class Overloaded(Exception):
    def __init__(self, reason: str, retry_after_s: float = 1.0):
        super().__init__(reason)
        self.reason, self.retry_after_s = reason, retry_after_s


class Expired(Exception):
    """Queued work whose deadline passed before a worker picked it up (skipped, never executed)."""


class PriorityGate:
    """`slots` concurrent holders. High priority (query) waits only for a free slot; low priority (ingest) additionally waits
    while any high-priority request is waiting."""
    def __init__(self, slots: int):
        self.slots, self.busy, self.hi_waiting = slots, 0, 0
        self._cv = threading.Condition()

    def acquire(self, high: bool) -> None:
        with self._cv:
            if high:
                self.hi_waiting += 1
                try:
                    while self.busy >= self.slots:
                        self._cv.wait()
                finally:
                    self.hi_waiting -= 1
            else:
                while self.busy >= self.slots or self.hi_waiting > 0:
                    self._cv.wait()
            self.busy += 1

    def release(self) -> None:
        with self._cv:
            self.busy -= 1
            self._cv.notify_all()


class EncoderService:
    def __init__(self, embedder, workers: int = 1, queue_max: int = 1024, policy: str = "shed", metrics=None, max_wait_ms: float = 200.0):
        self.emb, self.workers, self.queue_max, self.policy, self.metrics = embedder, max(1, workers), max(0, queue_max), policy, metrics
        self.max_wait_s = max_wait_ms / 1000.0
        self.ewma_s = 0.0                 # moving average of one encode call's service time (seconds)
        self.gate = PriorityGate(self.workers)
        # in "off" (legacy) mode the pool is effectively unbounded, reproducing v0.2's default-executor behaviour
        self.pool = ThreadPoolExecutor(self.workers if policy != "off" else 64, thread_name_prefix="enc-query")
        self._lock = threading.Lock()
        self.admitted = 0                 # running + queued query encodes
        self.shed = self.expired = self.served = 0

    @property
    def shedding(self) -> bool:
        return self.policy != "off"

    def _obs(self, name: str, v: float) -> None:
        if self.metrics:
            self.metrics.observe(name, v)

    # ---------------------------------------------------------------- query lane (async, bounded)
    async def run_query(self, fn: Callable, *args, deadline: Optional[float] = None):
        """Run `fn(*args)` (which calls the embedder) in the bounded pool. `deadline` = absolute perf_counter time after which
        the work is useless. Raises Overloaded (queue full) or Expired (waited past the deadline, not executed)."""
        if self.shedding:
            with self._lock:
                ahead = max(self.admitted - self.workers + 1, 0)           # requests this one would wait behind (incl. its own slot)
                est_wait = ahead * self.ewma_s / self.workers if self.admitted >= self.workers else 0.0
                over_cap = self.admitted >= self.workers + self.queue_max or est_wait > self.max_wait_s
                # deadline-aware: don't admit work that is expected to finish AFTER this request's own deadline (it would only
                # waste encoder time on an answer nobody will use - the abandoned-work collapse seen with the legacy policy)
                too_late = deadline is not None and time.perf_counter() + est_wait + self.ewma_s > deadline
                if over_cap or too_late:
                    self.shed += 1
                    raise Overloaded("encoder_saturated" if over_cap else "would_miss_deadline", retry_after_s=max(0.05, est_wait))
                self.admitted += 1
        t_submit = time.perf_counter()

        def job():
            started = time.perf_counter()
            self._obs("encoder_queue_wait_ms", (started - t_submit) * 1000)
            if self.shedding and deadline is not None and started > deadline:
                raise Expired("deadline passed while queued")
            self.gate.acquire(high=True)
            t_run = time.perf_counter()
            try:
                # re-check AFTER the gate: the job may have waited here behind an ingest encode, past its deadline
                if self.shedding and deadline is not None and t_run > deadline:
                    raise Expired("deadline passed while waiting for the encoder")
                return fn(*args)
            finally:
                self.gate.release()
                self._sample(time.perf_counter() - t_run)

        try:
            res = await asyncio.get_running_loop().run_in_executor(self.pool, job)
        except Expired:
            with self._lock:
                self.expired += 1
            raise
        else:
            with self._lock:
                self.served += 1
            return res
        finally:
            if self.shedding:
                with self._lock:
                    self.admitted -= 1

    async def encode_query_and_docs(self, query: str, docs: list[str], vec_cache=None, deadline: Optional[float] = None):
        """Atomic single-pass vector-cache get-or-encode path for queries + buffered docs.
        Each key is looked up ONCE; hits return the already-fetched vectors without touching the encoder or
        admission queue, and any miss always goes through run_query() (no check-then-use eviction gap)."""
        from app.ingestion.embedder import fill_missing_vectors, lookup_cached_vectors

        sig, qkey, qv, dvs, todo, missing_idx = lookup_cached_vectors(self.emb, query, docs, vec_cache)
        if not todo:
            return qv, dvs, 0, 0.0

        def _fill():
            t = time.perf_counter()
            out_q, out_d, n_enc = fill_missing_vectors(self.emb, sig, qkey, qv, docs, dvs, todo, missing_idx, vec_cache)
            return out_q, out_d, n_enc, (time.perf_counter() - t) * 1000

        return await self.run_query(_fill, deadline=deadline)

    def _sample(self, dt: float) -> None:
        """Feed the service-time estimate under lock (every encoder call counts, ingest included: it occupies the same encoder)."""
        with self._lock:
            self.ewma_s = dt if self.ewma_s == 0.0 else 0.8 * self.ewma_s + 0.2 * dt

    # ---------------------------------------------------------------- ingest lane (sync, low priority)
    def embed_ingest(self, texts: list[str]):
        """Used by the indexer thread. Yields the encoder to any waiting query."""
        if not self.shedding:                      # legacy: no priority, no gate
            return self.emb.embed(texts)
        self.gate.acquire(high=False)
        t = time.perf_counter()
        try:
            return self.emb.embed(texts)
        finally:
            self.gate.release()
            self._sample(time.perf_counter() - t)

    def stats(self) -> dict:
        with self._lock:
            return {"admitted": self.admitted, "shed": self.shed, "expired": self.expired, "served": self.served,
                    "workers": self.workers, "queue_max": self.queue_max, "policy": self.policy,
                    "ewma_encode_ms": round(self.ewma_s * 1000, 2), "max_wait_ms": self.max_wait_s * 1000}

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


class ArrivalClockMiddleware:
    """Pure-ASGI middleware: stamps scope['state']['t_arrival'] (perf_counter) the moment the app first sees the request, so
    anything that waits afterwards (event loop, thread pools, queues) is charged to the request's deadline."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            scope.setdefault("state", {})["t_arrival"] = time.perf_counter()
        await self.app(scope, receive, send)
