from __future__ import annotations
from datetime import datetime, timezone
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator

MessageStatus = Literal["received", "processing", "indexed", "failed", "deleted"]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class MessageIn(BaseModel):
    message_id: Optional[str] = Field(None, min_length=1, max_length=128,
                                      description="Client-supplied stable ID. Retried requests with the same ID are idempotent.")
    speaker: str = Field(..., min_length=1, max_length=64)
    content: str = Field(..., min_length=1, max_length=20000)
    timestamp: datetime = Field(default_factory=_now)
    metadata: dict[str, Any] = Field(default_factory=dict)
    supersedes: list[str] = Field(default_factory=list, max_length=50,
                                  description="IDs of EARLIER messages in this session that this message replaces (explicit validity label).")

    @field_validator("timestamp")
    @classmethod
    def _utc(cls, v: datetime) -> datetime:
        return v.replace(tzinfo=timezone.utc) if v.tzinfo is None else v.astimezone(timezone.utc)

    @field_validator("content")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("content must not be blank")
        return v


class MessageOut(BaseModel):
    message_id: str
    session_id: str
    seq: int
    speaker: str
    content: str
    timestamp: datetime
    metadata: dict[str, Any] = {}
    status: MessageStatus
    duplicate: bool = False
    superseded_by: Optional[str] = None
