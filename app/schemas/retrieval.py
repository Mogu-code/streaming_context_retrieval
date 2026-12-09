from __future__ import annotations
from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

Method = Literal["hybrid", "dense", "sparse", "recent"]


class RetrievalRequest(BaseModel):
    query_id: str = Field(..., min_length=1, max_length=128)
    session_id: str = Field(..., min_length=1, max_length=128)
    assistant_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(5, ge=1, le=50)
    method: Method = "hybrid"
    filters: dict[str, Any] = Field(default_factory=dict, description="Supported: speaker (str), before / after (ISO timestamp)")
    contextualize: bool = False
    use_cache: bool = True


class RetrievedItem(BaseModel):
    rank: int
    message_id: str
    chunk_id: str
    seq: int
    speaker: str
    timestamp: datetime
    content: str
    score: float
    sources: list[str] = []          # which retrievers surfaced it (dense/sparse/recent)


class LatencyBreakdown(BaseModel):
    total_ms: float
    contextualize_ms: float = 0.0
    embed_ms: float = 0.0
    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0


class RetrievalResponse(BaseModel):
    query_id: str
    session_id: str
    assistant_id: str
    method: Method
    effective_query: str
    cache_hit: bool
    latency: LatencyBreakdown
    results: list[RetrievedItem]


class ContextItem(BaseModel):
    message_id: str
    seq: int
    speaker: str
    timestamp: datetime
    content: str
    score: float


class ContextObject(BaseModel):
    query: str
    token_budget: int
    tokens_used: int
    dropped_duplicates: int
    dropped_over_budget: int
    items: list[ContextItem]          # chronological order
    source_message_ids: list[str]


class RagRequest(RetrievalRequest):
    pass


class RagResponse(BaseModel):
    query_id: str
    session_id: str
    assistant_id: str
    answer: str
    provider: str
    context: ContextObject
    retrieval_latency_ms: float
    aggregation_ms: float
    generation_ms: float
    end_to_end_ms: float
    note: Optional[str] = None
