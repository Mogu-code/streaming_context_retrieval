import asyncio
import time

from fastapi import APIRouter, Depends, HTTPException, Request

from app.core.container import Container, get_c
from app.rag.aggregator import est_tokens, full_chat_context
from app.schemas.retrieval import RagRequest, RagResponse

router = APIRouter(tags=["rag"])


@router.post("/rag/query", response_model=RagResponse)
async def rag_query(req: RagRequest, request: Request, c: Container = Depends(get_c)):
    """[router] -> retrieve -> aggregate -> generate. Each stage is timed separately; end-to-end is also reported.

    chat_mode=auto: if the whole live chat fits the prompt budget (model window - reserve, x router_threshold) it is sent
    whole (no search, nothing can be missed); otherwise retrieval runs. 'full' / 'retrieve' force a path."""
    c.sessions.require(req.session_id)
    s = c.settings
    t0 = time.perf_counter()
    avail = int((s.model_context_tokens - s.prompt_reserve_tokens) * s.router_threshold)
    msgs = await asyncio.to_thread(c.sql.all_messages, req.session_id)
    chat_tokens = sum(est_tokens(m["content"]) + 8 for m in msgs)
    wm, _ = await asyncio.to_thread(c.sql.watermark, req.session_id)
    pend = (await asyncio.to_thread(c.sql.pending_messages, req.session_id, 0))[1]
    use_full = req.chat_mode == "full" or (req.chat_mode == "auto" and chat_tokens <= avail)
    if use_full:
        retr_ms = 0.0
        t1 = time.perf_counter()
        ctx = full_chat_context(req.query, msgs, avail, wm, pend)
        route = "full_chat"
    else:
        try:
            r = await c.retriever.retrieve(req, request.scope.get("state", {}).get("t_arrival"))
        except ValueError as e:
            raise HTTPException(422, str(e))
        retr_ms = r.latency.total_ms
        t1 = time.perf_counter()
        ctx = await asyncio.to_thread(c.aggregator.aggregate, req.query, r.results, None, r.watermark, r.pending_unindexed)
        route = "retrieval"
    t2 = time.perf_counter()
    answer, provider, note = await c.generator.generate(req.query, ctx)
    t3 = time.perf_counter()
    c.metrics.observe("rag.generation", (t3 - t2) * 1000)
    c.metrics.observe("rag.end_to_end", (t3 - t0) * 1000)
    c.metrics.inc(f"rag.route.{route}")
    return RagResponse(query_id=req.query_id, session_id=req.session_id, assistant_id=req.assistant_id, answer=answer,
                       provider=provider, context=ctx, retrieval_latency_ms=retr_ms, aggregation_ms=(t2 - t1) * 1000,
                       generation_ms=(t3 - t2) * 1000, end_to_end_ms=(t3 - t0) * 1000, route=route, note=note)
