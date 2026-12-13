"""Qdrant vector store (local persistent mode, no server required)."""
from __future__ import annotations
import threading
import uuid
from qdrant_client import QdrantClient, models

COLLECTION = "chunks"
_NS = uuid.UUID("6f1c2f0e-8f55-4d5a-9a53-0d1f6f7a1e11")


def point_id(session_id: str, chunk_id: str) -> str:
    """Deterministic point ID -> re-upserting the same chunk overwrites (no duplicates on retry)."""
    return str(uuid.uuid5(_NS, f"{session_id}\x1f{chunk_id}"))


class QdrantStore:
    def __init__(self, path: str, dim: int):
        self._lock = threading.RLock()   # embedded local mode is not guaranteed thread-safe
        self.client = QdrantClient(":memory:") if path == ":memory:" else QdrantClient(path=path)
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
            if path != ":memory:" and False:   # payload indexes are no-ops in local mode; enable when moving to a Qdrant server
                self.client.create_payload_index(COLLECTION, "session_id", models.PayloadSchemaType.KEYWORD)

    def upsert(self, session_id: str, chunks: list[dict], vectors) -> None:
        pts = [models.PointStruct(id=point_id(session_id, c["chunk_id"]), vector=[float(x) for x in v],
                                  payload={"session_id": session_id, "chunk_id": c["chunk_id"],
                                           "message_id": c["message_id"], "seq": c["seq"]})
               for c, v in zip(chunks, vectors)]
        with self._lock:
            self.client.upsert(COLLECTION, points=pts, wait=True)

    def delete(self, session_id: str, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        with self._lock:
            self.client.delete(COLLECTION, points_selector=models.PointIdsList(points=[point_id(session_id, c) for c in chunk_ids]), wait=True)

    def search(self, session_id: str, vector, limit: int) -> list[tuple[str, float]]:
        flt = models.Filter(must=[models.FieldCondition(key="session_id", match=models.MatchValue(value=session_id))])
        with self._lock:
            res = self.client.query_points(COLLECTION, query=[float(x) for x in vector], query_filter=flt,
                                           limit=limit, with_payload=True).points
        return [(p.payload["chunk_id"], float(p.score)) for p in res]

    def count(self, session_id: str) -> int:
        flt = models.Filter(must=[models.FieldCondition(key="session_id", match=models.MatchValue(value=session_id))])
        with self._lock:
            return self.client.count(COLLECTION, count_filter=flt, exact=True).count
