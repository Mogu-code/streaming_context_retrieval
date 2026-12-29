from __future__ import annotations
from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

Method = Literal["hybrid", "dense", "sparse", "recent", "ladder"]
Validity = Literal["include", "prefer_current", "current_only"]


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
    use_buffer: bool = Field(True, description="Also search messages that are persisted but not yet indexed (read-your-writes).")
    validity: Validity = Field("prefer_current", description="include: ignore supersession; prefer_current: demote superseded; current_only: drop superseded.")
    deadline_ms: Optional[int] = Field(None, ge=1, le=60000, description="ladder only: total retrieval budget, counted from request ARRIVAL (default DEADLINE_MS).")
    rrf_weights: Optional[dict[str, float]] = Field(None, description="Per-request fusion weights, keys dense|sparse|buffer (default: settings; 1.0 = plain RRF).")


class RetrievedItem(BaseModel):
    rank: int
    message_id: str
    chunk_id: str
    seq: int
    speaker: str
    timestamp: datetime
    content: str
    score: float
    sources: list[str] = []          # which retrievers surfaced it (dense/sparse/buffer/recent)
    covered_message_ids: list[str] = []   # messages whose text is inside this chunk (merged chunking covers several)
    in_buffer: bool = False          # came from the not-yet-indexed buffer
    superseded: bool = False         # the anchor message has been replaced by a later one
    superseded_by: Optional[str] = None
    contains_superseded: bool = False


class LatencyBreakdown(BaseModel):
    total_ms: float
    contextualize_ms: float = 0.0
    embed_ms: float = 0.0
    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    buffer_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    queue_wait_ms: float = 0.0       # request arrival -> retrieval start (charged against the deadline)
    encoded_texts: int = 0           # texts actually sent to the encoder (0 = vector cache fully warm)


class RetrievalResponse(BaseModel):
    query_id: str
    session_id: str
    assistant_id: str
    method: Method
    effective_query: str
    cache_hit: bool
    latency: LatencyBreakdown
    watermark: int = 0               # every message with seq <= watermark is indexed
    head_seq: int = 0
    pending_unindexed: int = 0
    degraded: bool = False           # a stage missed the deadline or was shed; the best earlier result is returned
    shed_reason: Optional[str] = None  # encoder_saturated | queue_wait_exceeded | expired_in_queue
    stages: list[str] = []
    results: list[RetrievedItem]


class ContextItem(BaseModel):
    message_id: str
    superseded: bool = False
    superseded_by: Optional[str] = None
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
    watermark: int = 0
    pending_unindexed: int = 0


class RagRequest(RetrievalRequest):
    chat_mode: Literal["retrieve", "auto", "full"] = Field("retrieve", description="auto = router: send the whole live chat if it fits the prompt budget, else retrieve.")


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
    route: str = "retrieval"
    note: Optional[str] = None
