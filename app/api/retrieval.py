from fastapi import APIRouter, Depends

from app.core.container import Container, get_c
from app.schemas.retrieval import RetrievalRequest, RetrievalResponse

router = APIRouter(tags=["retrieval"])


@router.post("/retrieve", response_model=RetrievalResponse)
async def retrieve(req: RetrievalRequest, c: Container = Depends(get_c)):
    """Retrieval only (no LLM) so retrieval latency/quality can be measured in isolation."""
    c.sessions.require(req.session_id)
    return await c.retriever.retrieve(req)
