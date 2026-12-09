from __future__ import annotations
import uuid


class SessionNotFound(LookupError):
    pass


class SessionManager:
    def __init__(self, sqlite):
        self.sql = sqlite

    def create(self, session_id: str | None, metadata: dict) -> tuple[dict, bool]:
        sid = session_id or f"session_{uuid.uuid4().hex[:12]}"
        created = self.sql.create_session(sid, metadata)
        return self.sql.get_session(sid), created

    def require(self, session_id: str) -> dict:
        s = self.sql.get_session(session_id)
        if s is None:
            raise SessionNotFound(f"session '{session_id}' does not exist; create it with POST /sessions")
        return s
