"""WS /ws/sessions/{session_id}: client sends MessageIn JSON; server streams status events
({"event":"received"|"indexed"|"failed"|"error", ...})."""
import asyncio
import json

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.api.messages import ingest
from app.schemas.message import MessageIn

router = APIRouter()


@router.websocket("/ws/sessions/{session_id}")
async def ws_ingest(ws: WebSocket, session_id: str):
    c = ws.app.state.c
    if c.sql.get_session(session_id) is None:
        await ws.close(code=4404, reason="unknown session")
        return
    await ws.accept()
    pending: set[asyncio.Task] = set()

    async def watch(mid: str):
        status = await c.worker.wait_for(session_id, mid)
        m = c.sql.get_message(session_id, mid)
        lag = (m["indexed_at"] - m["received_at"]) * 1000 if m and m.get("indexed_at") else None
        await ws.send_json({"event": status, "message_id": mid, "index_lag_ms": lag})

    try:
        while True:
            raw = await ws.receive_text()
            try:
                body = MessageIn.model_validate(json.loads(raw))
                row, dup = ingest(c, session_id, body)
            except (ValidationError, json.JSONDecodeError) as e:
                await ws.send_json({"event": "error", "detail": str(e)[:500]}); continue
            except HTTPException as e:
                await ws.send_json({"event": "error", "detail": e.detail}); continue
            await ws.send_json({"event": "received", "message_id": row["message_id"], "seq": row["seq"], "duplicate": dup})
            t = asyncio.create_task(watch(row["message_id"]))
            pending.add(t); t.add_done_callback(pending.discard)
    except WebSocketDisconnect:
        for t in pending:
            t.cancel()
