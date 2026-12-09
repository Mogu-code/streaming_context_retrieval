from __future__ import annotations
import asyncio
import time


async def sparse_search(sqlite, session_id: str, query: str, limit: int):
    t0 = time.perf_counter()
    hits = await asyncio.to_thread(sqlite.sparse_search, session_id, query, limit)
    return hits, (time.perf_counter() - t0) * 1000
