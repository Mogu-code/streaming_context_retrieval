from fastapi import APIRouter, Depends

from app.core.container import Container, get_c
from app.schemas.session import SessionCreate, SessionOut, SessionStatus

router = APIRouter(tags=["sessions"])


@router.post("/sessions", response_model=SessionOut, status_code=201)
async def create_session(body: SessionCreate | None = None, c: Container = Depends(get_c)):
    body = body or SessionCreate()
    s, _ = c.sessions.create(body.session_id, body.metadata)   # idempotent: existing ID returns existing session
    return s


@router.get("/sessions/{session_id}/status", response_model=SessionStatus)
async def session_status(session_id: str, c: Container = Depends(get_c)):
    c.sessions.require(session_id)
    n = c.sql.status_counts(session_id)
    return SessionStatus(session_id=session_id, message_count=n["received"] + n["processing"] + n["indexed"] + n["failed"],
                         deleted=n["deleted"], watermark=n["watermark"], head_seq=n["head_seq"],
                         received=n["received"], processing=n["processing"], indexed=n["indexed"], failed=n["failed"],
                         pending_tasks=n["received"] + n["processing"], last_index_lag_ms=n["lag_ms"])
