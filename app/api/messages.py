import uuid

from fastapi import APIRouter, Depends, HTTPException, Query

from app.core.container import Container, get_c
from app.schemas.message import MessageIn, MessageOut

router = APIRouter(tags=["messages"])


def ingest(c: Container, session_id: str, body: MessageIn) -> tuple[dict, bool]:
    """Shared by REST and WebSocket: validate session, persist raw message FIRST, then enqueue indexing."""
    c.sessions.require(session_id)
    mid = body.message_id or f"msg_{uuid.uuid4().hex[:12]}"
    try:
        row, created = c.sql.add_message(session_id, mid, body.speaker, body.content,
                                         body.timestamp.isoformat(), body.metadata)
    except ValueError as e:
        raise HTTPException(409, str(e))
    if created or row["status"] in ("received", "failed"):
        if row["status"] == "failed":
            c.sql.set_status(session_id, mid, "received")
            row["status"] = "received"
        c.worker.enqueue(session_id, mid)
    c.metrics.inc("messages_ingested" if created else "messages_duplicate")
    return row, not created


@router.post("/sessions/{session_id}/messages", response_model=MessageOut, status_code=202)
async def post_message(session_id: str, body: MessageIn, wait: bool = Query(False, description="Block until searchable"),
                       c: Container = Depends(get_c)):
    row, dup = ingest(c, session_id, body)
    if wait:
        await c.worker.wait_for(session_id, row["message_id"])
        row = c.sql.get_message(session_id, row["message_id"])
    return MessageOut(**{k: row[k] for k in ("message_id", "session_id", "seq", "speaker", "content", "timestamp", "metadata", "status")},
                      duplicate=dup)
