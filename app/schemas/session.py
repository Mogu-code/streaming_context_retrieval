from __future__ import annotations
from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field


class SessionCreate(BaseModel):
    session_id: Optional[str] = Field(None, min_length=1, max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionOut(BaseModel):
    session_id: str
    created_at: datetime
    metadata: dict[str, Any] = {}


class SessionStatus(BaseModel):
    session_id: str
    message_count: int
    received: int
    processing: int
    indexed: int
    failed: int
    deleted: int = 0
    watermark: int = 0          # highest seq such that every message <= it is indexed (or deleted)
    head_seq: int = 0
    pending_tasks: int
    last_index_lag_ms: Optional[float] = None
