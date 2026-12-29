"""Retriever: dense | sparse | hybrid(RRF) | ladder (deadline-protected hybrid) | recent (sliding-window baseline).

Read-your-writes: messages that are persisted but not yet indexed (the *buffer*) are searched too, so a turn is findable
the moment it is stored:
  * dense side  - buffered turns are encoded together with the query (ONE encoder call) and scored by cosine, then merged into
                  the Qdrant candidates by cosine (same scoring function, so the merge is principled);
  * sparse side - buffered turns are matched by keyword overlap and enter RRF as a separate small ranking "buffer".
Validity: superseded messages are demoted/dropped per `validity` (explicit or detected labels).
Deadline ladder (method=ladder): T0 sparse+buffer-keyword -> T1 dense + RRF -> T2 conditional rerank -> T3 dedup/validity/pack.

v0.3 overload behaviour
  * the deadline is counted from request ARRIVAL (ASGI middleware stamp), not handler entry;
  * all encoder work goes through the bounded EncoderService: a full queue raises Overloaded (HTTP 503 for dense/hybrid) or, for
    the ladder, degrades to lexical-only (degraded=True, shed_reason set);
  * queued encodes whose deadline already passed are skipped, not executed;
  * query and buffered-document vectors are cached (a warm cache means the encoder is not called at all);
  * SQLite/Qdrant lookups run in a small dedicated pool, never on the event loop and never in the shared default executor.
"""
from __future__ import annotations
import asyncio
import re
import time
from typing import Optional

from app.core.overload import Expired, Overloaded
from app.ingestion.chunker import embed_text_with_context
from app.ingestion.embedder import STOP, _stem, cache_covers, encode_query_and_docs
from app.retrieval.filters import Filters, parse_filters, to_dt
from app.retrieval.fusion import rrf
from app.schemas.retrieval import LatencyBreakdown, RetrievalRequest, RetrievalResponse, RetrievedItem

_TOK = re.compile(r"[a-z0-9]+")


def _terms(text: str) -> set[str]:
    return {_stem(t) for t in _TOK.findall(text.lower()) if t not in STOP and len(t) > 1}


class Retriever:
    def __init__(self, settings, sqlite, qdrant, embedder, cache, contextualizer=None, reranker=None, metrics=None,
                 encoder=None, pool=None, vec_cache=None):
        self.s, self.sql, self.qd, self.emb = settings, sqlite, qdrant, embedder
        self.cache, self.ctx, self.reranker, self.metrics = cache, contextualizer, reranker, metrics
        self.encoder, self.pool, self.vec_cache = encoder, pool, vec_cache

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _item(cid, score, src, ch, in_buffer=False) -> RetrievedItem:
        return RetrievedItem(
    rank=0,
    message_id=ch["message_id"],
    chunk_id=cid,
    seq=ch["seq"],
    speaker=ch["speaker"],
    timestamp=to_dt(ch["ts"]),
    content=ch["content"],
    score=float(score),
    sources=src,
    covered_message_ids=ch.get("covered") or [ch["message_id"]],
    in_buffer=in_buffer,
    superseded=bool(ch.get("superseded_by")),
    superseded_by=ch.get("superseded_by"),
    contains_superseded=bool(ch.get("contains_superseded", False)),
)

    def _obs(self, method: str, ms: float, hit: bool, degraded: bool = False, shed: bool = False) -> None:
        if self.metrics:
            self.metrics.observe(f"retrieval.{method}", ms)
            self.metrics.inc("cache_hits" if hit else "cache_misses")
            self.metrics.inc("retrievals")
            if degraded:
                self.metrics.inc("degraded_retrievals")
            if shed:
                self.metrics.inc("shed_retrievals")

    @staticmethod
    def _apply_validity(items: list[RetrievedItem], mode: str) -> list[RetrievedItem]:
        if mode == "include":
            return items
        if mode == "current_only":
            return [i for i in items if not i.superseded and not i.contains_superseded]
        return [i for i in items if not i.superseded] + [i for i in items if i.superseded]   # prefer_current: stable demotion

    def _run(self, fn, *args):
        return asyncio.get_running_loop().run_in_executor(self.pool, fn, *args)

    def _state(self, sid: str, buffer_limit: int, want_pending: bool):
        """One thread hop for everything the request needs from SQLite before searching."""
        wm, head = self.sql.watermark(sid)
        pend, total = self.sql.pending_messages(sid, buffer_limit if want_pending else 0)
        n = self.s.embed_context
        if pend and n > 0:                                   # buffered turns are embedded with the SAME context rule as indexed ones
            lo = max(min(m["seq"] for m in pend) - n, 0)
            by_seq = {m["seq"]: m for m in self.sql.messages_between(sid, lo, max(m["seq"] for m in pend))}
            embed_texts = [embed_text_with_context(m, [by_seq[q] for q in range(m["seq"] - n, m["seq"]) if q in by_seq], n) for m in pend]
        else:
            embed_texts = [m["content"] for m in pend]
        return wm, head, pend, total, embed_texts

    def _encode_sync(self, query: str, docs: list[str]):
        t = time.perf_counter()
        qv, dv, n = encode_query_and_docs(self.emb, query, docs, self.vec_cache)
        return qv, dv, n, (time.perf_counter() - t) * 1000

    def _weights(self, req: RetrievalRequest) -> dict[str, float]:
        w = {"dense": self.s.rrf_weight_dense, "sparse": self.s.rrf_weight_sparse, "buffer": self.s.rrf_weight_buffer}
        w.update(req.rrf_weights or {})
        return w

    # ------------------------------------------------------------------ main
    async def retrieve(self, req: RetrievalRequest, t_arrival: Optional[float] = None) -> RetrievalResponse:
        t_all = time.perf_counter()
        t_arr = t_arrival if t_arrival is not None else t_all
        sid, method = req.session_id, req.method
        lat = LatencyBreakdown(total_ms=0)
        lat.queue_wait_ms = max((t_all - t_arr) * 1000, 0.0)
        flt: Filters = parse_filters(req.filters)             # ValueError -> HTTP 422
        shedding = self.encoder is not None and self.encoder.shedding
        late = shedding and lat.queue_wait_ms > self.s.max_queue_wait_ms
        if late and method != "ladder":
            raise Overloaded("queue_wait_exceeded", retry_after_s=1.0)

        eff = req.query
        if req.contextualize and self.ctx:
            t = time.perf_counter()
            eff = await self._run(self.ctx.contextualize, sid, req.query)
            lat.contextualize_ms = (time.perf_counter() - t) * 1000

        # the ladder's budget runs from ARRIVAL: time already spent waiting is not given back
        budget = (req.deadline_ms or self.s.deadline_ms) / 1000.0 if method == "ladder" else None
        remaining = (lambda: None) if budget is None else (lambda: max(budget - (time.perf_counter() - t_arr), 0.0))

        need_dense = method in ("dense", "hybrid", "ladder")
        need_sparse = method in ("sparse", "hybrid", "ladder")
        wm, head, pend, pend_total, embed_texts = await self._run(self._state, sid, self.s.buffer_max,
                                                                  bool(req.use_buffer and method != "recent"))
        key = (sid, method, eff, req.top_k, flt.key(), req.use_buffer, req.validity, req.deadline_ms,
               tuple(sorted(self._weights(req).items())), self.sql.version(sid))
        if req.use_cache and method != "ladder" and (hit := self.cache.get(key)) is not None:
            items, pend_n = hit
            lat.total_ms = (time.perf_counter() - t_all) * 1000
            self._obs(method, lat.total_ms, True)
            return RetrievalResponse(query_id=req.query_id, session_id=sid, assistant_id=req.assistant_id, method=method,
                                     effective_query=eff, cache_hit=True, latency=lat, watermark=wm, head_seq=head,
                                     pending_unindexed=pend_n, results=items)

        n = req.top_k * self.s.candidate_multiplier
        stages: list[str] = []
        degraded, shed_reason = False, None
        enc_task = None
        buf = {f"{m['message_id']}#buf": {"message_id": m["message_id"], "seq": m["seq"], "speaker": m["speaker"],
                                          "timestamp": m["timestamp"], "ts": m["ts"], "content": m["content"],
                                          "covered": [m["message_id"]], "superseded_by": m.get("superseded_by")}
               for m in pend if flt.ok(m["speaker"], m["ts"])}

        if method == "recent":
            rows = await self._run(self.sql.recent_messages, sid, req.top_k * 4 if not flt.empty else req.top_k)   # zero index lag
            rows = [r for r in rows if flt.ok(r["speaker"], r["ts"])][: req.top_k]
            items = [self._item(r["message_id"], 1.0 / (i + 1), ["recent"], {**r, "covered": [r["message_id"]]}) for i, r in enumerate(rows)]
            stages = ["recent"]
        else:
            dense_ok = need_dense
            if need_dense and late:
                dense_ok, degraded, shed_reason = False, True, "queue_wait_exceeded"
            if dense_ok:
                deadline_abs = None if budget is None else t_arr + budget
                if cache_covers(self.emb, eff, embed_texts, self.vec_cache):
                    # fully cached: no encoder work at all, so it neither queues behind real encodes nor can it be shed
                    fut = asyncio.get_running_loop().create_future(); fut.set_result(self._encode_sync(eff, embed_texts)); enc_task = fut
                elif self.encoder is not None:   # Overloaded / Expired are raised inside the task and handled where it is awaited (T1)
                    enc_task = asyncio.ensure_future(self.encoder.run_query(self._encode_sync, eff, embed_texts, deadline=deadline_abs))
                else:
                    enc_task = asyncio.ensure_future(self._run(self._encode_sync, eff, embed_texts))

            sparse_hits: list = []
            if need_sparse:                                                          # T0a (runs while the encoder works)
                t0 = time.perf_counter()
                sparse_hits = await self._run(self.sql.sparse_search, sid, eff, n, flt)
                lat.sparse_ms = (time.perf_counter() - t0) * 1000
                stages.append("T0")
            kw_ids: list[str] = []
            if buf and need_sparse:                                                  # T0b: buffer keyword match
                tb = time.perf_counter()
                q_terms = _terms(eff)
                scored = sorted(((len(q_terms & _terms(m["content"])), m["seq"], cid) for cid, m in buf.items()), reverse=True)
                kw_ids = [cid for ov, _, cid in scored if ov > 0][:3]
                lat.buffer_ms += (time.perf_counter() - tb) * 1000
            dense_scores: dict[str, float] = {}
            dense_ids: list[str] = []
            if dense_ok and enc_task is not None:                                    # T1
                try:
                    qv, dv, lat.encoded_texts, lat.embed_ms = await asyncio.wait_for(enc_task, timeout=remaining())
                    t1 = time.perf_counter()
                    hits = await asyncio.wait_for(self._run(self.qd.search, sid, qv, n, flt), timeout=remaining())
                    lat.dense_ms = (time.perf_counter() - t1) * 1000
                    cands = list(hits)
                    if buf:
                        tb = time.perf_counter()
                        for m, v in zip(pend, dv):
                            cid = f"{m['message_id']}#buf"
                            if cid in buf:
                                cands.append((cid, float(qv @ v)))
                        lat.buffer_ms += (time.perf_counter() - tb) * 1000
                    cands.sort(key=lambda x: -x[1])
                    dense_ids = [c for c, _ in cands[:n]]
                    dense_scores = dict(cands[:n])
                    stages.append("T1")
                except Overloaded as e:
                    degraded, shed_reason = True, e.reason
                except Expired:
                    degraded, shed_reason = True, "expired_in_queue"
                except asyncio.TimeoutError:
                    degraded = True
                    if not enc_task.done():
                        enc_task.cancel()        # stops waiting; a RUNNING encode cannot be killed, a QUEUED one is skipped via `deadline`
            if need_dense and not dense_ids and method != "ladder" and shed_reason:
                raise Overloaded(shed_reason, retry_after_s=1.0)

            tf = time.perf_counter()
            if method == "dense":
                fused = [(c, dense_scores[c], ["dense"] if "#buf" not in c else ["dense", "buffer"]) for c in dense_ids]
            elif method == "sparse" and not kw_ids:
                sc = dict(sparse_hits)
                fused = [(c, sc[c], ["sparse"]) for c, _ in sparse_hits]
            else:
                rankings: dict[str, list[str]] = {}
                if dense_ids:
                    rankings["dense"] = dense_ids
                if need_sparse:
                    rankings["sparse"] = [c for c, _ in sparse_hits]
                if kw_ids:
                    rankings["buffer"] = kw_ids
                fused = rrf(rankings, self.s.rrf_k, self._weights(req))
            lat.fusion_ms = (time.perf_counter() - tf) * 1000

            chunk_ids = [c for c, _, _ in fused if not c.endswith("#buf")]
            chunks = await self._run(self.sql.get_chunks, sid, chunk_ids)
            chunks.update(buf)
            seen: set[str] = set()
            items = []
            for cid, sc, src in fused:                      # dedup by anchor message, keep best chunk
                ch = chunks.get(cid)
                if ch is None or ch["message_id"] in seen or not flt.ok(ch["speaker"], ch["ts"]):
                    continue
                seen.add(ch["message_id"])
                items.append(self._item(cid, sc, src, ch, in_buffer=cid.endswith("#buf")))
            items = self._apply_validity(items, req.validity)               # T3 (cheap, always runs)

            if self.reranker and items:                                      # T2: ladder reranks only when "too close to call"
                do = True
                if method == "ladder" and len(items) > 1:
                    do = (items[0].score - items[1].score) < self.s.rerank_margin * max(items[0].score, 1e-9)
                rem = remaining()
                if do and (rem is None or rem > 0.02):
                    t = time.perf_counter()
                    try:
                        ranked = await asyncio.wait_for(self._run(self.reranker.rerank, eff, [i.model_dump() for i in items]), timeout=rem)
                        items = [RetrievedItem(**r) for r in ranked]
                        stages.append("T2")
                    except asyncio.TimeoutError:
                        degraded = True
                    lat.rerank_ms = (time.perf_counter() - t) * 1000
            stages.append("T3")
            items = items[: req.top_k]
            for i, it in enumerate(items, 1):
                it.rank = i

        if enc_task is not None and enc_task.done() and not enc_task.cancelled():
            enc_task.exception()                              # mark retrieved (avoid "exception never retrieved" noise)
        if req.use_cache and method != "ladder" and not degraded:
            self.cache.put(key, (items, pend_total))
        lat.total_ms = (time.perf_counter() - t_all) * 1000
        self._obs(method, lat.total_ms, False, degraded, bool(shed_reason))
        return RetrievalResponse(query_id=req.query_id, session_id=sid, assistant_id=req.assistant_id, method=method,
                                 effective_query=eff, cache_hit=False, latency=lat, watermark=wm, head_seq=head,
                                 pending_unindexed=pend_total, degraded=degraded, shed_reason=shed_reason, stages=stages, results=items)
