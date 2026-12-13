"""Retriever: dense | sparse | hybrid(RRF) | ladder (deadline-protected hybrid) | recent (sliding-window baseline).

Read-your-writes: messages that are persisted but not yet indexed (the *buffer*) are searched too, so a turn is findable
the moment it is stored:
  * dense side  - buffered turns are encoded in the SAME encoder call as the query and scored by cosine, then merged into
                  the Qdrant candidates by cosine (same scoring function, so the merge is principled);
  * sparse side - buffered turns are matched by keyword overlap and enter RRF as a separate small ranking "buffer".
Validity: superseded messages are demoted/dropped per `validity` (explicit labels; automatic detection is future work).
Deadline ladder (method=ladder): T0 sparse+buffer-keyword -> T1 dense + RRF -> T2 conditional rerank -> T3 dedup/validity/pack.
A stage that misses the remaining budget is abandoned and the previous stage's result is returned with degraded=true.
"""
from __future__ import annotations
import asyncio
import re
import time
from datetime import datetime
from typing import Optional

from app.ingestion.embedder import STOP, _stem, encode_query_and_docs
from app.retrieval.fusion import rrf
from app.retrieval.sparse import sparse_search
from app.schemas.retrieval import LatencyBreakdown, RetrievalRequest, RetrievalResponse, RetrievedItem

_TOK = re.compile(r"[a-z0-9]+")


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def _terms(text: str) -> set[str]:
    return {_stem(t) for t in _TOK.findall(text.lower()) if t not in STOP and len(t) > 1}


class Retriever:
    def __init__(self, settings, sqlite, qdrant, embedder, cache, contextualizer=None, reranker=None, metrics=None):
        self.s, self.sql, self.qd, self.emb = settings, sqlite, qdrant, embedder
        self.cache, self.ctx, self.reranker, self.metrics = cache, contextualizer, reranker, metrics

    # ------------------------------------------------------------------ helpers
    def _passes(self, row: dict, f: dict) -> bool:
        if "speaker" in f and row["speaker"] != f["speaker"]:
            return False
        t = _ts(row["timestamp"])
        if "before" in f and not t < datetime.fromisoformat(str(f["before"]).replace("Z", "+00:00")):
            return False
        if "after" in f and not t > datetime.fromisoformat(str(f["after"]).replace("Z", "+00:00")):
            return False
        return True

    @staticmethod
    def _item(cid, score, src, ch, in_buffer=False) -> RetrievedItem:
        return RetrievedItem(rank=0, message_id=ch["message_id"], chunk_id=cid, seq=ch["seq"], speaker=ch["speaker"],
                             timestamp=_ts(ch["timestamp"]), content=ch["content"], score=float(score), sources=src,
                             covered_message_ids=ch.get("covered") or [ch["message_id"]], in_buffer=in_buffer,
                             superseded=bool(ch.get("superseded_by")), superseded_by=ch.get("superseded_by"))

    def _encode(self, query: str, docs: list[str]):
        t = time.perf_counter()
        qv, dv = encode_query_and_docs(self.emb, query, docs)
        return qv, dv, (time.perf_counter() - t) * 1000

    def _qsearch(self, sid: str, qv, n: int):
        t = time.perf_counter()
        hits = self.qd.search(sid, qv, n)
        return hits, (time.perf_counter() - t) * 1000

    def _obs(self, method: str, ms: float, hit: bool, degraded: bool = False) -> None:
        if self.metrics:
            self.metrics.observe(f"retrieval.{method}", ms)
            self.metrics.inc("cache_hits" if hit else "cache_misses")
            self.metrics.inc("retrievals")
            if degraded:
                self.metrics.inc("degraded_retrievals")

    @staticmethod
    def _apply_validity(items: list[RetrievedItem], mode: str) -> list[RetrievedItem]:
        if mode == "include":
            return items
        if mode == "current_only":
            return [i for i in items if not i.superseded]
        return [i for i in items if not i.superseded] + [i for i in items if i.superseded]   # prefer_current: stable demotion

    # ------------------------------------------------------------------ main
    async def retrieve(self, req: RetrievalRequest) -> RetrievalResponse:
        t_all = time.perf_counter()
        sid, method = req.session_id, req.method
        lat = LatencyBreakdown(total_ms=0)
        eff = req.query
        if req.contextualize and self.ctx:
            t = time.perf_counter()
            eff = await asyncio.to_thread(self.ctx.contextualize, sid, req.query)
            lat.contextualize_ms = (time.perf_counter() - t) * 1000

        wm, head = self.sql.watermark(sid)
        key = (sid, method, eff, req.top_k, repr(sorted(req.filters.items())), req.use_buffer, req.validity,
               req.deadline_ms, self.sql.version(sid))
        if req.use_cache and method != "ladder" and (hit := self.cache.get(key)) is not None:
            items, pend_n = hit
            lat.total_ms = (time.perf_counter() - t_all) * 1000
            self._obs(method, lat.total_ms, True)
            return RetrievalResponse(query_id=req.query_id, session_id=sid, assistant_id=req.assistant_id, method=method,
                                     effective_query=eff, cache_hit=True, latency=lat, watermark=wm, head_seq=head,
                                     pending_unindexed=pend_n, results=hit[0])

        budget = (req.deadline_ms or self.s.deadline_ms) / 1000.0 if method == "ladder" else None
        remaining = (lambda: None) if budget is None else (lambda: max(budget - (time.perf_counter() - t_all), 0.0))
        n = req.top_k * self.s.candidate_multiplier
        stages: list[str] = []
        degraded = False
        pend, pend_total = ([], 0)
        if req.use_buffer and method != "recent":
            pend, pend_total = await asyncio.to_thread(self.sql.pending_messages, sid, self.s.buffer_max)
        else:
            pend_total = self.sql.pending_messages(sid, 0)[1] if method != "recent" else 0
        buf = {f"{m['message_id']}#buf": {"message_id": m["message_id"], "seq": m["seq"], "speaker": m["speaker"],
                                            "timestamp": m["timestamp"], "content": m["content"],
                                            "covered": [m["message_id"]], "superseded_by": m.get("superseded_by")}
               for m in pend}

        if method == "recent":
            rows = self.sql.recent_messages(sid, req.top_k * 4 if req.filters else req.top_k)      # no index needed: zero lag
            rows = [r for r in rows if self._passes(r, req.filters)][: req.top_k]
            items = [self._item(r["message_id"], 1.0 / (i + 1), ["recent"],
                                {**r, "covered": [r["message_id"]]}) for i, r in enumerate(rows)]
            stages = ["recent"]
        else:
            need_dense = method in ("dense", "hybrid", "ladder")
            need_sparse = method in ("sparse", "hybrid", "ladder")
            enc_task = asyncio.create_task(asyncio.to_thread(self._encode, eff, [m["content"] for m in pend])) if need_dense else None
            sparse_hits: list = []
            if need_sparse:                                                          # T0a (runs while the encoder works)
                sparse_hits, lat.sparse_ms = await sparse_search(self.sql, sid, eff, n)
                stages.append("T0")
            kw_ids: list[str] = []
            if pend and need_sparse:                                                 # T0b: buffer keyword match
                tb = time.perf_counter()
                q_terms = _terms(eff)
                scored = sorted(((len(q_terms & _terms(m["content"])), m["seq"], f"{m['message_id']}#buf") for m in pend), reverse=True)
                kw_ids = [cid for ov, _, cid in scored if ov > 0][:3]
                lat.buffer_ms += (time.perf_counter() - tb) * 1000
            dense_scores: dict[str, float] = {}
            dense_ids: list[str] = []
            if need_dense:                                                           # T1
                try:
                    qv, dv, lat.embed_ms = await asyncio.wait_for(enc_task, timeout=remaining())
                    hits, lat.dense_ms = await asyncio.wait_for(asyncio.to_thread(self._qsearch, sid, qv, n), timeout=remaining())
                    cands = list(hits)
                    if pend:
                        tb = time.perf_counter()
                        for m, v in zip(pend, dv):
                            cands.append((f"{m['message_id']}#buf", float(qv @ v)))
                        lat.buffer_ms += (time.perf_counter() - tb) * 1000
                    cands.sort(key=lambda x: -x[1])
                    dense_ids = [c for c, _ in cands[:n]]
                    dense_scores = dict(cands[:n])
                    stages.append("T1")
                except asyncio.TimeoutError:
                    degraded = True
                    if enc_task and not enc_task.done():
                        enc_task.cancel()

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
                fused = rrf(rankings, self.s.rrf_k)
            lat.fusion_ms = (time.perf_counter() - tf) * 1000

            chunk_ids = [c for c, _, _ in fused if not c.endswith("#buf")]
            chunks = await asyncio.to_thread(self.sql.get_chunks, sid, chunk_ids)
            chunks.update(buf)
            seen: set[str] = set()
            items = []
            for cid, sc, src in fused:                      # dedup by anchor message, keep best chunk
                ch = chunks.get(cid)
                if ch is None or ch["message_id"] in seen or not self._passes(ch, req.filters):
                    continue
                seen.add(ch["message_id"])
                items.append(self._item(cid, sc, src, ch, in_buffer=cid.endswith("#buf")))
            items = self._apply_validity(items, req.validity)               # T3 (cheap, always runs)

            if self.reranker and items:                                      # T2: ladder reranks only when the top is "too close to call"
                do = True
                if method == "ladder" and len(items) > 1:
                    do = (items[0].score - items[1].score) < self.s.rerank_margin * max(items[0].score, 1e-9)
                rem = remaining()
                if do and (rem is None or rem > 0.02):
                    t = time.perf_counter()
                    try:
                        ranked = await asyncio.wait_for(asyncio.to_thread(self.reranker.rerank, eff, [i.model_dump() for i in items]), timeout=rem)
                        items = [RetrievedItem(**r) for r in ranked]
                        stages.append("T2")
                    except asyncio.TimeoutError:
                        degraded = True
                    lat.rerank_ms = (time.perf_counter() - t) * 1000
            stages.append("T3")
            items = items[: req.top_k]
            for i, it in enumerate(items, 1):
                it.rank = i

        if req.use_cache and method != "ladder" and not degraded:
            self.cache.put(key, (items, pend_total))
        lat.total_ms = (time.perf_counter() - t_all) * 1000
        self._obs(method, lat.total_ms, False, degraded)
        return RetrievalResponse(query_id=req.query_id, session_id=sid, assistant_id=req.assistant_id, method=method,
                                 effective_query=eff, cache_hit=False, latency=lat, watermark=wm, head_seq=head,
                                 pending_unindexed=pend_total, degraded=degraded, stages=stages, results=items)
