import asyncio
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
                                         body.timestamp.isoformat(), body.metadata, body.supersedes)
    except ValueError as e:
        raise HTTPException(422 if "supersede" in str(e) else 409, str(e))
    if created or row["status"] in ("received", "failed"):
        if row["status"] == "failed":
            c.sql.set_status(session_id, mid, "received")
            row["status"] = "received"
        c.worker.enqueue(session_id, mid)
    c.metrics.inc("messages_ingested" if created else "messages_duplicate")
    return row, not created


_FIELDS = ("message_id", "session_id", "seq", "speaker", "content", "timestamp", "metadata", "status", "superseded_by")


@router.post("/sessions/{session_id}/messages", response_model=MessageOut, status_code=202)
async def post_message(session_id: str, body: MessageIn, wait: bool = Query(False, description="Block until searchable"),
                       c: Container = Depends(get_c)):
    row, dup = await asyncio.to_thread(ingest, c, session_id, body)        # SQLite off the event loop
    if wait:
        await c.worker.wait_for(session_id, row["message_id"])
        row = c.sql.get_message(session_id, row["message_id"])
    return MessageOut(**{k: row[k] for k in _FIELDS}, duplicate=dup)


@router.delete("/sessions/{session_id}/messages/{message_id}", status_code=200)
async def delete_message(session_id: str, message_id: str, c: Container = Depends(get_c)):
    """Tombstone: the message and every chunk containing its text are removed from the dense index, the sparse index and
    the buffer. Merged chunks of neighbouring messages that contained it are rebuilt without it."""
    c.sessions.require(session_id)
    gone = await asyncio.to_thread(c.sql.delete_message, session_id, message_id)
    if gone is None:
        raise HTTPException(404, f"message '{message_id}' not found in session '{session_id}'")
    await asyncio.to_thread(c.qd.delete, session_id, gone)
    again = c.sql.requeue_candidates(session_id, gone, message_id)
    for mid in again:                                   # re-chunk neighbours that only lost text because they covered it
        c.sql.set_status(session_id, mid, "received")
        c.worker.enqueue(session_id, mid)
    c.metrics.inc("messages_deleted")
    return {"message_id": message_id, "status": "deleted", "chunks_removed": len(gone), "reindexed_neighbours": again}
