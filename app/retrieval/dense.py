from __future__ import annotations
import asyncio
import time
from app.ingestion.embedder import embed_query


async def dense_search(embedder, qdrant, session_id: str, query: str, limit: int):
    t0 = time.perf_counter()
    vec = await asyncio.to_thread(embed_query, embedder, query)
    t1 = time.perf_counter()
    hits = await asyncio.to_thread(qdrant.search, session_id, vec, limit)
    t2 = time.perf_counter()
    return hits, (t1 - t0) * 1000, (t2 - t1) * 1000
