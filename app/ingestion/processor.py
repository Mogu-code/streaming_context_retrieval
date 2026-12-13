"""Idempotent processing of one message: chunk -> embed -> Qdrant -> FTS -> mark indexed."""
from __future__ import annotations
import asyncio
import logging

from app.ingestion.chunker import chunk_message

log = logging.getLogger(__name__)


class MessageProcessor:
    def __init__(self, settings, sqlite, qdrant, embedder):
        self.s, self.sql, self.qd, self.emb = settings, sqlite, qdrant, embedder

    def process_sync(self, session_id: str, message_id: str) -> bool:
        msg = self.sql.get_message(session_id, message_id)
        if msg is None:
            raise LookupError(f"message {message_id} not found")
        if msg["status"] in ("indexed", "deleted"):
            return False                                  # retry of finished work / tombstoned: do nothing
        self.sql.set_status(session_id, message_id, "processing", bump_attempt=True)
        prev = self.sql.messages_before(session_id, msg["seq"], max(self.s.chunk_merge_window - 1, 0))
        chunks = chunk_message(msg, prev, self.s.chunk_strategy, self.s.chunk_max_chars, self.s.chunk_merge_window)
        vecs = self.emb.embed([c["content"] for c in chunks])
        self.qd.upsert(session_id, chunks, vecs)          # deterministic IDs -> overwrite, never duplicate
        self.sql.upsert_chunks(session_id, chunks)        # delete+insert -> no duplicate FTS rows
        after = self.sql.get_message(session_id, message_id)
        if after and after["status"] == "deleted":        # deleted while we were indexing: undo (tombstone wins)
            cids = [c["chunk_id"] for c in chunks]
            self.qd.delete(session_id, cids)
            self.sql.delete_message(session_id, message_id)
            return False
        self.sql.set_status(session_id, message_id, "indexed")
        return True

    async def process(self, session_id: str, message_id: str) -> bool:
        return await asyncio.to_thread(self.process_sync, session_id, message_id)
