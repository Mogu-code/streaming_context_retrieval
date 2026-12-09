"""Retriever: dense | sparse | hybrid(RRF) | recent (sliding-window baseline), with cache and filters."""
from __future__ import annotations
import asyncio
import time
from datetime import datetime

from app.retrieval.dense import dense_search
from app.retrieval.fusion import rrf
from app.retrieval.sparse import sparse_search
from app.schemas.retrieval import LatencyBreakdown, RetrievalRequest, RetrievalResponse, RetrievedItem


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


class Retriever:
    def __init__(self, settings, sqlite, qdrant, embedder, cache, contextualizer=None, reranker=None, metrics=None):
        self.s, self.sql, self.qd, self.emb = settings, sqlite, qdrant, embedder
        self.cache, self.ctx, self.reranker, self.metrics = cache, contextualizer, reranker, metrics

    def _passes(self, row: dict, f: dict) -> bool:
        if "speaker" in f and row["speaker"] != f["speaker"]:
            return False
        t = _ts(row["timestamp"])
        if "before" in f and not t < datetime.fromisoformat(str(f["before"]).replace("Z", "+00:00")):
            return False
        if "after" in f and not t > datetime.fromisoformat(str(f["after"]).replace("Z", "+00:00")):
            return False
        return True

    async def retrieve(self, req: RetrievalRequest) -> RetrievalResponse:
        t_all = time.perf_counter()
        lat = LatencyBreakdown(total_ms=0)
        eff = req.query
        if req.contextualize and self.ctx:
            t = time.perf_counter()
            eff = await asyncio.to_thread(self.ctx.contextualize, req.session_id, req.query)
            lat.contextualize_ms = (time.perf_counter() - t) * 1000

        key = (req.session_id, req.method, eff, req.top_k, repr(sorted(req.filters.items())),
               self.sql.indexed_version(req.session_id))
        if req.use_cache and (hit := self.cache.get(key)) is not None:
            lat.total_ms = (time.perf_counter() - t_all) * 1000
            self._obs(req.method, lat.total_ms, True)
            return RetrievalResponse(query_id=req.query_id, session_id=req.session_id, assistant_id=req.assistant_id,
                                     method=req.method, effective_query=eff, cache_hit=True, latency=lat, results=hit)

        n = req.top_k * self.s.candidate_multiplier
        sid = req.session_id
        rankings: dict[str, list[str]] = {}
        if req.method == "recent":
            rows = self.sql.recent_messages(sid, req.top_k * 4 if req.filters else req.top_k, only_indexed=True)
            rows = [r for r in rows if self._passes(r, req.filters)][: req.top_k]
            items = [RetrievedItem(rank=i + 1, message_id=r["message_id"], chunk_id=r["message_id"], seq=r["seq"],
                                   speaker=r["speaker"], timestamp=_ts(r["timestamp"]), content=r["content"],
                                   score=1.0 / (i + 1), sources=["recent"]) for i, r in enumerate(rows)]
        else:
            tasks = {}
            if req.method in ("dense", "hybrid"):
                tasks["dense"] = dense_search(self.emb, self.qd, sid, eff, n)
            if req.method in ("sparse", "hybrid"):
                tasks["sparse"] = sparse_search(self.sql, sid, eff, n)
            outs = dict(zip(tasks, await asyncio.gather(*tasks.values())))   # run concurrently
            scores: dict[str, float] = {}
            if "dense" in outs:
                hits, lat.embed_ms, lat.dense_ms = outs["dense"]
                rankings["dense"] = [c for c, _ in hits]
                scores.update({c: s for c, s in hits})
            if "sparse" in outs:
                hits, lat.sparse_ms = outs["sparse"]
                rankings["sparse"] = [c for c, _ in hits]
                if "dense" not in outs:
                    scores.update({c: s for c, s in hits})
            t = time.perf_counter()
            if req.method == "hybrid":
                fused = rrf(rankings, self.s.rrf_k)
            else:
                name = req.method
                fused = [(c, scores[c], [name]) for c in rankings[name]]
            lat.fusion_ms = (time.perf_counter() - t) * 1000

            chunks = await asyncio.to_thread(self.sql.get_chunks, sid, [c for c, _, _ in fused])
            seen: set[str] = set()
            items = []
            for cid, sc, src in fused:                        # dedup by source message, keep best chunk
                ch = chunks.get(cid)
                if ch is None or ch["message_id"] in seen or not self._passes(ch, req.filters):
                    continue
                seen.add(ch["message_id"])
                items.append(RetrievedItem(rank=0, message_id=ch["message_id"], chunk_id=cid, seq=ch["seq"],
                                           speaker=ch["speaker"], timestamp=_ts(ch["timestamp"]),
                                           content=ch["content"], score=float(sc), sources=src))
            if self.reranker and items:
                t = time.perf_counter()
                ranked = await asyncio.to_thread(self.reranker.rerank, eff, [i.model_dump() for i in items])
                items = [RetrievedItem(**r) for r in ranked]
                lat.rerank_ms = (time.perf_counter() - t) * 1000
            items = items[: req.top_k]
            for i, it in enumerate(items, 1):
                it.rank = i
        if req.use_cache:
            self.cache.put(key, items)
        lat.total_ms = (time.perf_counter() - t_all) * 1000
        self._obs(req.method, lat.total_ms, False)
        return RetrievalResponse(query_id=req.query_id, session_id=sid, assistant_id=req.assistant_id,
                                 method=req.method, effective_query=eff, cache_hit=False, latency=lat, results=items)

    def _obs(self, method: str, ms: float, hit: bool) -> None:
        if self.metrics:
            self.metrics.observe(f"retrieval.{method}", ms)
            self.metrics.inc("cache_hits" if hit else "cache_misses")
            self.metrics.inc("retrievals")
