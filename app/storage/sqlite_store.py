
"""SQLite: sessions, raw messages (the durable event log), chunk metadata and FTS5 (BM25) sparse index.

Message lifecycle: received -> processing -> indexed | failed ; any -> deleted (tombstone, never reverted).

v0.3 changes (all covered by tests)
* Writer connection + lock; READ queries use per-thread connections (WAL) so queries never wait for the writer lock.
  (":memory:" cannot be shared across connections: it falls back to the single locked connection.)
* FTS5 rows carry an indexed per-session key (`skey`) so MATCH is restricted to the session INSIDE the index. v0.2 used
  `session_id UNINDEXED`, a post-filter: every query scanned every session's postings (invisible with 2 sessions).
* Filters (speaker / before / after) are pushed into the sparse query instead of post-filtering the top-n.
* `ts` (UTC epoch) column: naive and aware timestamps never meet in a comparison.
* Index on (session_id, status): watermark / pending-count were full-session scans on every query.
* `meta` table: refuse to open an index built with a different embedder/model/dimension.
* Schema migration from v0.2 databases.
"""
from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Iterator, Optional

from app.ingestion.embedder import STOP
from app.retrieval.filters import Filters, parse_ts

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
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

FTS_DDL = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
    "content, skey, chunk_id UNINDEXED, session_id UNINDEXED, tokenize='porter unicode61')"
)

_TOKEN = re.compile(r"[A-Za-z0-9]+")


def fts_query(text: str) -> str:
    """Sanitise free text into an FTS5 OR query: drop punctuation and stop-words."""
    toks = [t for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in STOP]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(toks))


class SQLiteStore:
    def __init__(self, path: str):
        self.path, self._memory = path, path == ":memory:"
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row

        if not self._memory:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")

        self._db.execute("PRAGMA busy_timeout=5000")
        self._local = threading.local()
        self._skeys: dict[str, str] = {}
        self._ver: dict[str, int] = defaultdict(int)
        self._migrate()

    # ------------------------------------------------------------ connections

    @contextlib.contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        if self._memory:
            with self._lock:
                yield self._db
            return

        db = getattr(self._local, "db", None)

        if db is None:
            db = sqlite3.connect(self.path, check_same_thread=False)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=5000")
            self._local.db = db

        yield db

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _migrate(self) -> None:
        with self._lock:
            self._db.executescript(SCHEMA)

            have = {
                r["name"]
                for r in self._db.execute("PRAGMA table_info(messages)")
            }

            if "ts" not in have:
                self._db.execute("ALTER TABLE messages ADD COLUMN ts REAL")

            for r in self._db.execute(
                "SELECT message_id, session_id, timestamp FROM messages WHERE ts IS NULL"
            ).fetchall():
                try:
                    ts = parse_ts(r["timestamp"])
                except ValueError:
                    ts = 0.0

                self._db.execute(
                    "UPDATE messages SET ts=? WHERE session_id=? AND message_id=?",
                    (ts, r["session_id"], r["message_id"]),
                )

            self._db.execute(
                "CREATE INDEX IF NOT EXISTS ix_msg_status ON messages(session_id, status)"
            )

            cols = {
                r["name"]
                for r in self._db.execute("PRAGMA table_info(chunks_fts)")
            }

            if cols and "skey" not in cols:
                self._db.execute("DROP TABLE chunks_fts")
                cols = set()

            if not cols:
                self._db.execute(FTS_DDL)

                for r in self._db.execute(
                    "SELECT chunk_id, session_id, content FROM chunks"
                ).fetchall():
                    self._db.execute(
                        "INSERT INTO chunks_fts(content,skey,chunk_id,session_id) "
                        "VALUES (?,?,?,?)",
                        (
                            r["content"],
                            self._skey_locked(r["session_id"]),
                            r["chunk_id"],
                            r["session_id"],
                        ),
                    )

            self._db.commit()

    def _skey_locked(self, session_id: str) -> str:
        k = self._skeys.get(session_id)

        if k is None:
            r = self._db.execute(
                "SELECT rowid FROM sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()

            k = f"s{r[0] if r else 0}"

            if r:
                self._skeys[session_id] = k

        return k

    def skey(self, session_id: str) -> str:
        with self._lock:
            return self._skey_locked(session_id)

    # ------------------------------------------------------------ meta (embedder signature)

    def get_meta(self, key: str) -> Optional[str]:
        with self._read() as db:
            r = db.execute(
                "SELECT value FROM meta WHERE key=?",
                (key,),
            ).fetchone()

        return None if r is None else r["value"]

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO meta VALUES (?,?)",
                (key, value),
            )
            self._db.commit()

    # ------------------------------------------------------------ versioning (cache invalidation)

    def version(self, session_id: str) -> int:
        return self._ver[session_id]

    def _bump(self, session_id: str) -> None:
        self._ver[session_id] += 1

    # ------------------------------------------------------------ sessions

    def create_session(self, session_id: str, metadata: dict) -> bool:
        with self._lock:
            try:
                self._db.execute(
                    "INSERT INTO sessions VALUES (?,?,?)",
                    (
                        session_id,
                        datetime.now(timezone.utc).isoformat(),
                        json.dumps(metadata),
                    ),
                )
                self._db.commit()
                return True
            except sqlite3.IntegrityError:
                return False

    def get_session(self, session_id: str) -> Optional[dict]:
        with self._read() as db:
            r = db.execute(
                "SELECT * FROM sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()

        return None if r is None else {
            **dict(r),
            "metadata": json.loads(r["metadata"]),
        }

    # ------------------------------------------------------------ messages

    def add_message(
        self,
        session_id: str,
        message_id: str,
        speaker: str,
        content: str,
        timestamp: str,
        metadata: dict,
        supersedes: Optional[list[str]] = None,
    ) -> tuple[dict, bool]:
        """Idempotent insert. Returns (row, created). ValueError on conflicting ID reuse or unknown `supersedes` target."""
        supersedes = list(dict.fromkeys(supersedes or []))

        with self._lock:
            ex = self._db.execute(
                "SELECT * FROM messages WHERE session_id=? AND message_id=?",
                (session_id, message_id),
            ).fetchone()

            if ex is not None:
                if ex["status"] == "deleted":
                    raise ValueError(
                        f"message_id '{message_id}' was deleted and cannot be reused"
                    )

                if ex["content"] != content or ex["speaker"] != speaker:
                    raise ValueError(
                        f"message_id '{message_id}' already exists with different content"
                    )

                return self._row(ex), False

            if message_id in supersedes:
                raise ValueError("a message cannot supersede itself")

            if supersedes:
                qs = ",".join("?" * len(supersedes))
                found = {
                    r[0]
                    for r in self._db.execute(
                        f"SELECT message_id FROM messages "
                        f"WHERE session_id=? AND message_id IN ({qs})",
                        [session_id, *supersedes],
                    )
                }

                missing = [m for m in supersedes if m not in found]

                if missing:
                    raise ValueError(
                        f"supersedes unknown message ids in this session: {missing}"
                    )

            seq = self._db.execute(
                "SELECT COALESCE(MAX(seq),0)+1 FROM messages WHERE session_id=?",
                (session_id,),
            ).fetchone()[0]

            self._db.execute(
                "INSERT INTO messages(message_id,session_id,seq,speaker,content,timestamp,metadata,status,received_at,supersedes,ts)"
                " VALUES (?,?,?,?,?,?,?, 'received', ?, ?, ?)",
                (
                    message_id,
                    session_id,
                    seq,
                    speaker,
                    content,
                    timestamp,
                    json.dumps(metadata),
                    time.time(),
                    json.dumps(supersedes),
                    parse_ts(timestamp),
                ),
            )

            for t in supersedes:
                self._db.execute(
                    "UPDATE messages SET superseded_by=? "
                    "WHERE session_id=? AND message_id=? AND superseded_by IS NULL",
                    (message_id, session_id, t),
                )

            self._db.commit()
            self._bump(session_id)

            row = self._db.execute(
                "SELECT * FROM messages WHERE session_id=? AND message_id=?",
                (session_id, message_id),
            ).fetchone()

            return self._row(row), True

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["metadata"] = json.loads(d["metadata"])
        d["supersedes"] = json.loads(d.get("supersedes") or "[]")
        return d

    def get_message(self, session_id: str, message_id: str) -> Optional[dict]:
        with self._read() as db:
            r = db.execute(
                "SELECT * FROM messages WHERE session_id=? AND message_id=?",
                (session_id, message_id),
            ).fetchone()

        return None if r is None else self._row(r)

    def all_messages(self, session_id: str) -> list[dict]:
        with self._read() as db:
            rows = db.execute(
                "SELECT * FROM messages WHERE session_id=? AND status!='deleted' ORDER BY seq",
                (session_id,),
            ).fetchall()

        return [self._row(r) for r in rows]

    def recent_messages(
        self,
        session_id: str,
        limit: int,
        only_indexed: bool = False,
    ) -> list[dict]:
        q = (
            "SELECT * FROM messages WHERE session_id=? AND status!='deleted'"
            + (" AND status='indexed'" if only_indexed else "")
        )

        with self._read() as db:
            rows = db.execute(
                q + " ORDER BY seq DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()

        return [self._row(r) for r in rows]

    def messages_before(self, session_id: str, seq: int, limit: int) -> list[dict]:
        with self._read() as db:
            rows = db.execute(
                "SELECT * FROM messages WHERE session_id=? AND seq<? "
                "AND status!='deleted' ORDER BY seq DESC LIMIT ?",
                (session_id, seq, limit),
            ).fetchall()

        return [self._row(r) for r in reversed(rows)]

    def messages_between(
        self,
        session_id: str,
        lo_seq: int,
        hi_seq: int,
    ) -> list[dict]:
        with self._read() as db:
            rows = db.execute(
                "SELECT * FROM messages WHERE session_id=? AND seq>=? AND seq<=? "
                "AND status!='deleted' ORDER BY seq",
                (session_id, lo_seq, hi_seq),
            ).fetchall()

        return [self._row(r) for r in rows]

    def pending_messages(
        self,
        session_id: str,
        limit: int,
    ) -> tuple[list[dict], int]:
        """Persisted-but-not-indexed messages (the recent-turn buffer): newest `limit` rows and the total count."""
        with self._read() as db:
            total = db.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id=? "
                "AND status IN ('received','processing')",
                (session_id,),
            ).fetchone()[0]

            rows = (
                db.execute(
                    "SELECT * FROM messages WHERE session_id=? "
                    "AND status IN ('received','processing') ORDER BY seq DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
                if limit
                else []
            )

        return [self._row(r) for r in reversed(rows)], total

    def set_status(
        self,
        session_id: str,
        message_id: str,
        status: str,
        error: Optional[str] = None,
        bump_attempt: bool = False,
    ) -> None:
        with self._lock:
            cur = self._db.execute(
                "SELECT status FROM messages WHERE session_id=? AND message_id=?",
                (session_id, message_id),
            ).fetchone()

            if cur is None or cur["status"] == "deleted":
                return

            self._db.execute(
                "UPDATE messages SET status=?, error=?, attempts=attempts+?, "
                "indexed_at=CASE WHEN ?='indexed' THEN ? ELSE indexed_at END "
                "WHERE session_id=? AND message_id=?",
                (
                    status,
                    error,
                    1 if bump_attempt else 0,
                    status,
                    time.time(),
                    session_id,
                    message_id,
                ),
            )

            self._db.commit()

            if status in ("indexed", "failed"):
                self._bump(session_id)

    def unfinished(self, include_failed: bool = True) -> list[dict]:
        st = (
            "('received','processing','failed')"
            if include_failed
            else "('received','processing')"
        )

        with self._read() as db:
            rows = db.execute(
                f"SELECT * FROM messages WHERE status IN {st} ORDER BY session_id, seq"
            ).fetchall()

        return [self._row(r) for r in rows]

    def status_counts(self, session_id: str) -> dict:
        with self._read() as db:
            rows = db.execute(
                "SELECT status, COUNT(*) c FROM messages "
                "WHERE session_id=? GROUP BY status",
                (session_id,),
            ).fetchall()

            lag = db.execute(
                "SELECT (indexed_at-received_at)*1000 FROM messages "
                "WHERE session_id=? AND indexed_at IS NOT NULL "
                "ORDER BY seq DESC LIMIT 1",
                (session_id,),
            ).fetchone()

        out = {
            "received": 0,
            "processing": 0,
            "indexed": 0,
            "failed": 0,
            "deleted": 0,
        }

        for r in rows:
            out[r["status"]] = r["c"]

        out["lag_ms"] = lag[0] if lag else None
        out["watermark"], out["head_seq"] = self.watermark(session_id)

        return out

    def watermark(self, session_id: str) -> tuple[int, int]:
        """(watermark, head_seq). watermark = largest w such that every message with seq<=w is indexed or deleted."""
        with self._read() as db:
            head = db.execute(
                "SELECT COALESCE(MAX(seq),0) FROM messages WHERE session_id=?",
                (session_id,),
            ).fetchone()[0]

            first_open = db.execute(
                "SELECT MIN(seq) FROM messages WHERE session_id=? "
                "AND status NOT IN ('indexed','deleted')",
                (session_id,),
            ).fetchone()[0]

        return (head if first_open is None else first_open - 1), head

    # ------------------------------------------------------------ deletion (tombstone)

    def delete_message(
        self,
        session_id: str,
        message_id: str,
    ) -> Optional[list[str]]:
        """Tombstone a message and drop every chunk whose text contains it. Returns chunk_ids removed (None if unknown)."""
        with self._lock:
            exists = self._db.execute(
                "SELECT 1 FROM messages WHERE session_id=? AND message_id=?",
                (session_id, message_id),
            ).fetchone()

            if exists is None:
                return None

            self._db.execute(
                "UPDATE messages SET status='deleted', content='' "
                "WHERE session_id=? AND message_id=?",
                (session_id, message_id),
            )

            needle = json.dumps(message_id)
            gone = [
                r["chunk_id"]
                for r in self._db.execute(
                    "SELECT chunk_id FROM chunks WHERE session_id=? AND instr(covered, ?)>0",
                    (session_id, needle),
                ).fetchall()
            ]

            for cid in gone:
                self._db.execute(
                    "DELETE FROM chunks WHERE session_id=? AND chunk_id=?",
                    (session_id, cid),
                )
                self._db.execute(
                    "DELETE FROM chunks_fts WHERE session_id=? AND chunk_id=?",
                    (session_id, cid),
                )

            self._db.commit()
            self._bump(session_id)

            return gone

    def anchors_of_chunks(self, session_id: str, chunk_ids: list[str]) -> list[str]:
        return [c.split("#")[0] for c in chunk_ids]

    def requeue_candidates(
        self,
        session_id: str,
        removed_chunk_ids: list[str],
        deleted_id: str,
    ) -> list[str]:
        out = []

        for a in self.anchors_of_chunks(session_id, removed_chunk_ids):
            m = self.get_message(session_id, a)

            if m and a != deleted_id and m["status"] == "indexed":
                out.append(a)

        return out

    # ------------------------------------------------------------ chunks / FTS

    def upsert_chunks(self, session_id: str, chunks: list[dict]) -> None:
        with self._lock:
            sk = self._skey_locked(session_id)

            for c in chunks:
                self._db.execute(
                    "DELETE FROM chunks_fts WHERE session_id=? AND chunk_id=?",
                    (session_id, c["chunk_id"]),
                )

                self._db.execute(
                    "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?)",
                    (
                        c["chunk_id"],
                        session_id,
                        c["message_id"],
                        c["seq"],
                        c["content"],
                        json.dumps(c.get("covered_message_ids") or [c["message_id"]]),
                    ),
                )

                self._db.execute(
                    "INSERT INTO chunks_fts(content,skey,chunk_id,session_id) VALUES (?,?,?,?)",
                    (c["content"], sk, c["chunk_id"], session_id),
                )

            self._db.commit()

    def sparse_search(
        self,
        session_id: str,
        query: str,
        limit: int,
        flt: Optional[Filters] = None,
    ) -> list[tuple[str, float]]:
        q = fts_query(query)

        if not q:
            return []

        sql = (
            "SELECT chunks_fts.chunk_id AS chunk_id, "
            "bm25(chunks_fts, 1.0, 0.0, 0.0, 0.0) AS s "
            "FROM chunks_fts"
        )

        args: list[Any] = []
        filt = flt is not None and not flt.empty

        if filt:
            sql += (
                " JOIN chunks c ON c.session_id=? AND c.chunk_id=chunks_fts.chunk_id"
                " JOIN messages m ON m.session_id=c.session_id AND m.message_id=c.message_id"
            )
            args.append(session_id)

        sql += " WHERE chunks_fts MATCH ?"
        args.append(f"skey:{self.skey(session_id)} AND content:({q})")

        if filt:
            if flt.speaker is not None:
                sql += " AND m.speaker=?"
                args.append(flt.speaker)

            if flt.before is not None:
                sql += " AND m.ts<?"
                args.append(flt.before)

            if flt.after is not None:
                sql += " AND m.ts>?"
                args.append(flt.after)

        sql += " ORDER BY s LIMIT ?"
        args.append(limit)

        with self._read() as db:
            rows = db.execute(sql, args).fetchall()

        return [(r["chunk_id"], -float(r["s"])) for r in rows]

    def get_chunks(
        self,
        session_id: str,
        chunk_ids: list[str],
    ) -> dict[str, dict]:
        """Fetch chunks and flag any chunk whose covered messages include superseded content."""
        if not chunk_ids:
            return {}

        qs = ",".join("?" * len(chunk_ids))

        with self._read() as db:
            rows = db.execute(
                f"SELECT c.chunk_id, c.message_id, c.seq, c.content, c.covered, "
                f"m.speaker, m.timestamp, m.ts, m.superseded_by "
                f"FROM chunks c JOIN messages m "
                f"ON m.session_id=c.session_id AND m.message_id=c.message_id "
                f"WHERE c.session_id=? AND m.status!='deleted' "
                f"AND c.chunk_id IN ({qs})",
                [session_id, *chunk_ids],
            ).fetchall()

            out = {}
            all_covered_ids = set()

            for r in rows:
                d = dict(r)
                d["covered"] = json.loads(d["covered"] or "[]")

                if not d["covered"]:
                    d["covered"] = [d["message_id"]]

                all_covered_ids.update(d["covered"])
                out[d["chunk_id"]] = d

            if all_covered_ids:
                covered_qs = ",".join("?" * len(all_covered_ids))

                status_rows = db.execute(
                    f"SELECT message_id, superseded_by FROM messages "
                    f"WHERE session_id=? AND message_id IN ({covered_qs}) "
                    f"AND status!='deleted'",
                    [session_id, *all_covered_ids],
                ).fetchall()

                superseded_ids = {
                    r["message_id"]
                    for r in status_rows
                    if r["superseded_by"]
                }

                for d in out.values():
                    d["contains_superseded"] = bool(
                        set(d["covered"]) & superseded_ids
                    )

        return out
