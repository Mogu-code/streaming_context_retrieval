"""SQLite: sessions, raw messages, chunk metadata and FTS5 (BM25) sparse index.

A single connection guarded by a lock keeps the MVP simple and safe; calls are
short. Replace with a pool/WAL readers if profiling shows contention.
"""
from __future__ import annotations
import json
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
  session_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS messages(
  message_id TEXT NOT NULL, session_id TEXT NOT NULL, seq INTEGER NOT NULL,
  speaker TEXT NOT NULL, content TEXT NOT NULL, timestamp TEXT NOT NULL,
  metadata TEXT NOT NULL DEFAULT '{}', status TEXT NOT NULL DEFAULT 'received',
  attempts INTEGER NOT NULL DEFAULT 0, error TEXT,
  received_at REAL NOT NULL, indexed_at REAL,
  PRIMARY KEY (session_id, message_id));
CREATE UNIQUE INDEX IF NOT EXISTS ix_msg_seq ON messages(session_id, seq);
CREATE TABLE IF NOT EXISTS chunks(
  chunk_id TEXT NOT NULL, session_id TEXT NOT NULL, message_id TEXT NOT NULL,
  seq INTEGER NOT NULL, content TEXT NOT NULL, PRIMARY KEY (session_id, chunk_id));
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  content, chunk_id UNINDEXED, session_id UNINDEXED, tokenize='porter unicode61');
"""

_TOKEN = re.compile(r"[A-Za-z0-9]+")


def fts_query(text: str) -> str:
    """Sanitise free text into an FTS5 OR query (avoids syntax errors from punctuation)."""
    toks = [t for t in _TOKEN.findall(text.lower()) if len(t) > 1]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(toks))


class SQLiteStore:
    def __init__(self, path: str):
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)

    # ---- sessions
    def create_session(self, session_id: str, metadata: dict) -> bool:
        with self._lock:
            try:
                self._db.execute("INSERT INTO sessions VALUES (?,?,?)",
                                 (session_id, datetime.now(timezone.utc).isoformat(), json.dumps(metadata)))
                self._db.commit()
                return True
            except sqlite3.IntegrityError:
                return False

    def get_session(self, session_id: str) -> Optional[dict]:
        with self._lock:
            r = self._db.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        return None if r is None else {**dict(r), "metadata": json.loads(r["metadata"])}

    # ---- messages
    def add_message(self, session_id: str, message_id: str, speaker: str, content: str,
                    timestamp: str, metadata: dict) -> tuple[dict, bool]:
        """Idempotent insert. Returns (row, created). Raises ValueError on conflicting reuse of an ID."""
        with self._lock:
            ex = self._db.execute("SELECT * FROM messages WHERE session_id=? AND message_id=?",
                                  (session_id, message_id)).fetchone()
            if ex is not None:
                if ex["content"] != content or ex["speaker"] != speaker:
                    raise ValueError(f"message_id '{message_id}' already exists with different content")
                return self._row(ex), False
            seq = self._db.execute("SELECT COALESCE(MAX(seq),0)+1 FROM messages WHERE session_id=?",
                                   (session_id,)).fetchone()[0]
            self._db.execute(
                "INSERT INTO messages(message_id,session_id,seq,speaker,content,timestamp,metadata,status,received_at)"
                " VALUES (?,?,?,?,?,?,?, 'received', ?)",
                (message_id, session_id, seq, speaker, content, timestamp, json.dumps(metadata), time.time()))
            self._db.commit()
            row = self._db.execute("SELECT * FROM messages WHERE session_id=? AND message_id=?",
                                   (session_id, message_id)).fetchone()
            return self._row(row), True

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["metadata"] = json.loads(d["metadata"])
        return d

    def get_message(self, session_id: str, message_id: str) -> Optional[dict]:
        with self._lock:
            r = self._db.execute("SELECT * FROM messages WHERE session_id=? AND message_id=?",
                                 (session_id, message_id)).fetchone()
        return None if r is None else self._row(r)

    def recent_messages(self, session_id: str, limit: int, only_indexed: bool = False) -> list[dict]:
        q = "SELECT * FROM messages WHERE session_id=?" + (" AND status='indexed'" if only_indexed else "")
        with self._lock:
            rows = self._db.execute(q + " ORDER BY seq DESC LIMIT ?", (session_id, limit)).fetchall()
        return [self._row(r) for r in rows]

    def messages_before(self, session_id: str, seq: int, limit: int) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM messages WHERE session_id=? AND seq<? ORDER BY seq DESC LIMIT ?",
                (session_id, seq, limit)).fetchall()
        return [self._row(r) for r in reversed(rows)]

    def set_status(self, session_id: str, message_id: str, status: str,
                   error: Optional[str] = None, bump_attempt: bool = False) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE messages SET status=?, error=?, attempts=attempts+?, indexed_at=CASE WHEN ?='indexed' THEN ? ELSE indexed_at END"
                " WHERE session_id=? AND message_id=?",
                (status, error, 1 if bump_attempt else 0, status, time.time(), session_id, message_id))
            self._db.commit()

    def unfinished(self) -> list[dict]:
        """Messages persisted but not indexed (used to resume after a crash)."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM messages WHERE status IN ('received','processing','failed') ORDER BY session_id, seq").fetchall()
        return [self._row(r) for r in rows]

    def status_counts(self, session_id: str) -> dict:
        with self._lock:
            rows = self._db.execute("SELECT status, COUNT(*) c FROM messages WHERE session_id=? GROUP BY status",
                                    (session_id,)).fetchall()
            lag = self._db.execute(
                "SELECT (indexed_at-received_at)*1000 FROM messages WHERE session_id=? AND indexed_at IS NOT NULL ORDER BY seq DESC LIMIT 1",
                (session_id,)).fetchone()
        out = {"received": 0, "processing": 0, "indexed": 0, "failed": 0}
        for r in rows:
            out[r["status"]] = r["c"]
        out["lag_ms"] = lag[0] if lag else None
        return out

    def indexed_version(self, session_id: str) -> int:
        """Monotonic-ish version used to invalidate cached results when new data becomes searchable."""
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM messages WHERE session_id=? AND status='indexed'",
                                    (session_id,)).fetchone()[0]

    # ---- chunks / FTS
    def upsert_chunks(self, session_id: str, chunks: list[dict]) -> None:
        with self._lock:
            for c in chunks:
                self._db.execute("DELETE FROM chunks_fts WHERE session_id=? AND chunk_id=?", (session_id, c["chunk_id"]))
                self._db.execute("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?)",
                                 (c["chunk_id"], session_id, c["message_id"], c["seq"], c["content"]))
                self._db.execute("INSERT INTO chunks_fts(content,chunk_id,session_id) VALUES (?,?,?)",
                                 (c["content"], c["chunk_id"], session_id))
            self._db.commit()

    def sparse_search(self, session_id: str, query: str, limit: int) -> list[tuple[str, float]]:
        q = fts_query(query)
        if not q:
            return []
        with self._lock:
            rows = self._db.execute(
                "SELECT chunk_id, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ? AND session_id=? "
                "ORDER BY s LIMIT ?", (q, session_id, limit)).fetchall()
        return [(r["chunk_id"], -float(r["s"])) for r in rows]   # bm25() is lower-is-better; negate

    def get_chunks(self, session_id: str, chunk_ids: list[str]) -> dict[str, dict]:
        if not chunk_ids:
            return {}
        qs = ",".join("?" * len(chunk_ids))
        with self._lock:
            rows = self._db.execute(
                f"SELECT c.chunk_id, c.message_id, c.seq, c.content, m.speaker, m.timestamp FROM chunks c "
                f"JOIN messages m ON m.session_id=c.session_id AND m.message_id=c.message_id "
                f"WHERE c.session_id=? AND c.chunk_id IN ({qs})", [session_id, *chunk_ids]).fetchall()
        return {r["chunk_id"]: dict(r) for r in rows}
