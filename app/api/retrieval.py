from fastapi import APIRouter, Depends, HTTPException, Request

from app.core.container import Container, get_c
from app.schemas.retrieval import RetrievalRequest, RetrievalResponse

router = APIRouter(tags=["retrieval"])


@router.post("/retrieve", response_model=RetrievalResponse)
async def retrieve(req: RetrievalRequest, request: Request, c: Container = Depends(get_c)):
    """Retrieval only (no LLM) so retrieval latency/quality can be measured in isolation.
    503 + Retry-After when the encoder is saturated (dense/hybrid); the ladder degrades instead (see `degraded`/`shed_reason`)."""
    c.sessions.require(req.session_id)
    try:
        return await c.retriever.retrieve(req, request.scope.get("state", {}).get("t_arrival"))
    except ValueError as e:                                    # bad filters
        raise HTTPException(422, str(e))
