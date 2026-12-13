"""SQLite: sessions, raw messages (the durable event log), chunk metadata and FTS5 (BM25) sparse index.

One connection guarded by a lock keeps the MVP simple; calls are short. Replace with a pool if profiling shows contention.
Message lifecycle: received -> processing -> indexed | failed ; any -> deleted (tombstone, never reverted).
"""
from __future__ import annotations
import json
import re
import sqlite3
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional

from app.ingestion.embedder import STOP

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
  session_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS messages(
  message_id TEXT NOT NULL, session_id TEXT NOT NULL, seq INTEGER NOT NULL,
  speaker TEXT NOT NULL, content TEXT NOT NULL, timestamp TEXT NOT NULL,
  metadata TEXT NOT NULL DEFAULT '{}', status TEXT NOT NULL DEFAULT 'received',
  attempts INTEGER NOT NULL DEFAULT 0, error TEXT,
  received_at REAL NOT NULL, indexed_at REAL,
  superseded_by TEXT, supersedes TEXT NOT NULL DEFAULT '[]',
  PRIMARY KEY (session_id, message_id));
CREATE UNIQUE INDEX IF NOT EXISTS ix_msg_seq ON messages(session_id, seq);
CREATE TABLE IF NOT EXISTS chunks(
  chunk_id TEXT NOT NULL, session_id TEXT NOT NULL, message_id TEXT NOT NULL,
  seq INTEGER NOT NULL, content TEXT NOT NULL, covered TEXT NOT NULL DEFAULT '[]',
  PRIMARY KEY (session_id, chunk_id));
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  content, chunk_id UNINDEXED, session_id UNINDEXED, tokenize='porter unicode61');
"""

_TOKEN = re.compile(r"[A-Za-z0-9]+")


def fts_query(text: str) -> str:
    """Sanitise free text into an FTS5 OR query: drop punctuation and stop-words (stop-words matched noise such as
    'did' -> 'Did anyone watch the match')."""
    toks = [t for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in STOP]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(toks))


class SQLiteStore:
    def __init__(self, path: str):
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._ver: dict[str, int] = defaultdict(int)

    # ---- versioning (cache invalidation): bumped on arrival, index completion, supersession and deletion
    def version(self, session_id: str) -> int:
        return self._ver[session_id]

    def _bump(self, session_id: str) -> None:
        self._ver[session_id] += 1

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
    def add_message(self, session_id: str, message_id: str, speaker: str, content: str, timestamp: str,
                    metadata: dict, supersedes: Optional[list[str]] = None) -> tuple[dict, bool]:
        """Idempotent insert. Returns (row, created). ValueError on conflicting ID reuse or unknown `supersedes` target."""
        supersedes = list(dict.fromkeys(supersedes or []))
        with self._lock:
            ex = self._db.execute("SELECT * FROM messages WHERE session_id=? AND message_id=?",
                                  (session_id, message_id)).fetchone()
            if ex is not None:
                if ex["content"] != content or ex["speaker"] != speaker:
                    raise ValueError(f"message_id '{message_id}' already exists with different content")
                return self._row(ex), False
            if message_id in supersedes:
                raise ValueError("a message cannot supersede itself")
            if supersedes:
                qs = ",".join("?" * len(supersedes))
                found = {r[0] for r in self._db.execute(
                    f"SELECT message_id FROM messages WHERE session_id=? AND message_id IN ({qs})", [session_id, *supersedes])}
                missing = [m for m in supersedes if m not in found]
                if missing:
                    raise ValueError(f"supersedes unknown message ids in this session: {missing}")
            seq = self._db.execute("SELECT COALESCE(MAX(seq),0)+1 FROM messages WHERE session_id=?", (session_id,)).fetchone()[0]
            self._db.execute(
                "INSERT INTO messages(message_id,session_id,seq,speaker,content,timestamp,metadata,status,received_at,supersedes)"
                " VALUES (?,?,?,?,?,?,?, 'received', ?, ?)",
                (message_id, session_id, seq, speaker, content, timestamp, json.dumps(metadata), time.time(), json.dumps(supersedes)))
            for t in supersedes:
                self._db.execute("UPDATE messages SET superseded_by=? WHERE session_id=? AND message_id=? AND superseded_by IS NULL",
                                 (message_id, session_id, t))
            self._db.commit()
            self._bump(session_id)
            row = self._db.execute("SELECT * FROM messages WHERE session_id=? AND message_id=?", (session_id, message_id)).fetchone()
            return self._row(row), True

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["metadata"] = json.loads(d["metadata"])
        d["supersedes"] = json.loads(d.get("supersedes") or "[]")
        return d

    def get_message(self, session_id: str, message_id: str) -> Optional[dict]:
        with self._lock:
            r = self._db.execute("SELECT * FROM messages WHERE session_id=? AND message_id=?", (session_id, message_id)).fetchone()
        return None if r is None else self._row(r)

    def all_messages(self, session_id: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM messages WHERE session_id=? AND status!='deleted' ORDER BY seq", (session_id,)).fetchall()
        return [self._row(r) for r in rows]

    def recent_messages(self, session_id: str, limit: int, only_indexed: bool = False) -> list[dict]:
        q = "SELECT * FROM messages WHERE session_id=? AND status!='deleted'" + (" AND status='indexed'" if only_indexed else "")
        with self._lock:
            rows = self._db.execute(q + " ORDER BY seq DESC LIMIT ?", (session_id, limit)).fetchall()
        return [self._row(r) for r in rows]

    def messages_before(self, session_id: str, seq: int, limit: int) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM messages WHERE session_id=? AND seq<? AND status!='deleted' ORDER BY seq DESC LIMIT ?",
                (session_id, seq, limit)).fetchall()
        return [self._row(r) for r in reversed(rows)]

    def pending_messages(self, session_id: str, limit: int) -> tuple[list[dict], int]:
        """Persisted-but-not-indexed messages (the recent-turn buffer): newest `limit` rows and the total count."""
        with self._lock:
            total = self._db.execute("SELECT COUNT(*) FROM messages WHERE session_id=? AND status IN ('received','processing')",
                                     (session_id,)).fetchone()[0]
            rows = self._db.execute(
                "SELECT * FROM messages WHERE session_id=? AND status IN ('received','processing') ORDER BY seq DESC LIMIT ?",
                (session_id, limit)).fetchall()
        return [self._row(r) for r in reversed(rows)], total

    def set_status(self, session_id: str, message_id: str, status: str, error: Optional[str] = None, bump_attempt: bool = False) -> None:
        with self._lock:
            cur = self._db.execute("SELECT status FROM messages WHERE session_id=? AND message_id=?", (session_id, message_id)).fetchone()
            if cur is None or cur["status"] == "deleted":
                return                                   # tombstones are final
            self._db.execute(
                "UPDATE messages SET status=?, error=?, attempts=attempts+?, indexed_at=CASE WHEN ?='indexed' THEN ? ELSE indexed_at END"
                " WHERE session_id=? AND message_id=?",
                (status, error, 1 if bump_attempt else 0, status, time.time(), session_id, message_id))
            self._db.commit()
            if status in ("indexed", "failed"):
                self._bump(session_id)

    def unfinished(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM messages WHERE status IN ('received','processing','failed') ORDER BY session_id, seq").fetchall()
        return [self._row(r) for r in rows]

    def status_counts(self, session_id: str) -> dict:
        with self._lock:
            rows = self._db.execute("SELECT status, COUNT(*) c FROM messages WHERE session_id=? GROUP BY status", (session_id,)).fetchall()
            lag = self._db.execute(
                "SELECT (indexed_at-received_at)*1000 FROM messages WHERE session_id=? AND indexed_at IS NOT NULL ORDER BY seq DESC LIMIT 1",
                (session_id,)).fetchone()
        out = {"received": 0, "processing": 0, "indexed": 0, "failed": 0, "deleted": 0}
        for r in rows:
            out[r["status"]] = r["c"]
        out["lag_ms"] = lag[0] if lag else None
        out["watermark"], out["head_seq"] = self.watermark(session_id)
        return out

    def watermark(self, session_id: str) -> tuple[int, int]:
        """(watermark, head_seq). watermark = largest w such that every message with seq<=w is indexed or deleted.
        Correct even when several workers finish out of order."""
        with self._lock:
            head = self._db.execute("SELECT COALESCE(MAX(seq),0) FROM messages WHERE session_id=?", (session_id,)).fetchone()[0]
            first_open = self._db.execute(
                "SELECT MIN(seq) FROM messages WHERE session_id=? AND status NOT IN ('indexed','deleted')", (session_id,)).fetchone()[0]
        return (head if first_open is None else first_open - 1), head

    # ---- deletion (tombstone)
    def delete_message(self, session_id: str, message_id: str) -> Optional[list[str]]:
        """Tombstone a message and drop every chunk whose text contains it. Returns the chunk_ids removed (None if unknown)."""
        with self._lock:
            if self.get_message(session_id, message_id) is None:
                return None
            self._db.execute("UPDATE messages SET status='deleted', content='' WHERE session_id=? AND message_id=?", (session_id, message_id))
            rows = self._db.execute("SELECT chunk_id, covered FROM chunks WHERE session_id=?", (session_id,)).fetchall()
            gone = [r["chunk_id"] for r in rows if message_id in json.loads(r["covered"] or "[]")]
            for cid in gone:
                self._db.execute("DELETE FROM chunks WHERE session_id=? AND chunk_id=?", (session_id, cid))
                self._db.execute("DELETE FROM chunks_fts WHERE session_id=? AND chunk_id=?", (session_id, cid))
            self._db.commit()
            self._bump(session_id)
            return gone

    def anchors_of_chunks(self, session_id: str, chunk_ids: list[str]) -> list[str]:
        return [c.split("#")[0] for c in chunk_ids]

    def requeue_candidates(self, session_id: str, removed_chunk_ids: list[str], deleted_id: str) -> list[str]:
        """Anchor messages whose merged chunk was dropped only because it covered the deleted message (they must be re-chunked)."""
        out = []
        for a in self.anchors_of_chunks(session_id, removed_chunk_ids):
            m = self.get_message(session_id, a)
            if m and a != deleted_id and m["status"] == "indexed":
                out.append(a)
        return out

    # ---- chunks / FTS
    def upsert_chunks(self, session_id: str, chunks: list[dict]) -> None:
        with self._lock:
            for c in chunks:
                self._db.execute("DELETE FROM chunks_fts WHERE session_id=? AND chunk_id=?", (session_id, c["chunk_id"]))
                self._db.execute("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?)",
                                 (c["chunk_id"], session_id, c["message_id"], c["seq"], c["content"],
                                  json.dumps(c.get("covered_message_ids") or [c["message_id"]])))
                self._db.execute("INSERT INTO chunks_fts(content,chunk_id,session_id) VALUES (?,?,?)", (c["content"], c["chunk_id"], session_id))
            self._db.commit()

    def sparse_search(self, session_id: str, query: str, limit: int) -> list[tuple[str, float]]:
        q = fts_query(query)
        if not q:
            return []
        with self._lock:
            rows = self._db.execute(
                "SELECT chunk_id, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ? AND session_id=? ORDER BY s LIMIT ?",
                (q, session_id, limit)).fetchall()
        return [(r["chunk_id"], -float(r["s"])) for r in rows]   # bm25() is lower-is-better; negate

    def get_chunks(self, session_id: str, chunk_ids: list[str]) -> dict[str, dict]:
        if not chunk_ids:
            return {}
        qs = ",".join("?" * len(chunk_ids))
        with self._lock:
            rows = self._db.execute(
                f"SELECT c.chunk_id, c.message_id, c.seq, c.content, c.covered, m.speaker, m.timestamp, m.superseded_by FROM chunks c "
                f"JOIN messages m ON m.session_id=c.session_id AND m.message_id=c.message_id "
                f"WHERE c.session_id=? AND m.status!='deleted' AND c.chunk_id IN ({qs})", [session_id, *chunk_ids]).fetchall()
        out = {}
        for r in rows:
            d = dict(r); d["covered"] = json.loads(d["covered"] or "[]"); out[d["chunk_id"]] = d
        return out
