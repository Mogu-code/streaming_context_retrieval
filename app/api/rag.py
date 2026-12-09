import asyncio
import time

from fastapi import APIRouter, Depends

from app.core.container import Container, get_c
from app.schemas.retrieval import RagRequest, RagResponse

router = APIRouter(tags=["rag"])


@router.post("/rag/query", response_model=RagResponse)
async def rag_query(req: RagRequest, c: Container = Depends(get_c)):
    """retrieve -> aggregate -> generate. Each stage is timed separately; end-to-end is also reported."""
    c.sessions.require(req.session_id)
    t0 = time.perf_counter()
    r = await c.retriever.retrieve(req)
    t1 = time.perf_counter()
    ctx = await asyncio.to_thread(c.aggregator.aggregate, req.query, r.results)
    t2 = time.perf_counter()
    answer, provider, note = await c.generator.generate(req.query, ctx)
    t3 = time.perf_counter()
    c.metrics.observe("rag.generation", (t3 - t2) * 1000)
    c.metrics.observe("rag.end_to_end", (t3 - t0) * 1000)
    return RagResponse(query_id=req.query_id, session_id=req.session_id, assistant_id=req.assistant_id,
                       answer=answer, provider=provider, context=ctx, retrieval_latency_ms=r.latency.total_ms,
                       aggregation_ms=(t2 - t1) * 1000, generation_ms=(t3 - t2) * 1000,
                       end_to_end_ms=(t3 - t0) * 1000, note=note)
