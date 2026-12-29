from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Any

from fastapi import Request

from concurrent.futures import ThreadPoolExecutor

from app.core.config import Settings
from app.core.overload import EncoderService
from app.ingestion.embedder import embedder_signature, make_embedder
from app.ingestion.processor import MessageProcessor
from app.ingestion.worker import IndexingWorker
from app.rag.aggregator import ContextAggregator
from app.rag.contextualizer import Contextualizer
from app.rag.generator import Generator
from app.retrieval.hybrid import Retriever
from app.retrieval.reranker import make_reranker
from app.services.cache import LRUCache
from app.services.metrics import Metrics
from app.services.session_manager import SessionManager
from app.storage.qdrant_store import QdrantStore
from app.storage.sqlite_store import SQLiteStore


@dataclass
class Container:
    settings: Settings
    sql: SQLiteStore
    qd: QdrantStore
    embedder: Any
    metrics: Metrics
    cache: LRUCache
    sessions: SessionManager
    worker: IndexingWorker
    retriever: Retriever
    aggregator: ContextAggregator
    generator: Generator
    encoder: EncoderService = None
    query_pool: ThreadPoolExecutor = None
    ingest_pool: ThreadPoolExecutor = None
    vec_cache: LRUCache = None

    def close(self) -> None:
        for fn in (self.encoder.shutdown, lambda: self.query_pool.shutdown(wait=False, cancel_futures=True),
                   lambda: self.ingest_pool.shutdown(wait=False, cancel_futures=True), self.qd.close, self.sql.close):
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass


def _check_embedder(sql: SQLiteStore, emb) -> None:
    """Refuse to open an index built with a different embedder/model/dimension (silent garbage or late crashes otherwise)."""
    sig, old = embedder_signature(emb), sql.get_meta("embedder")
    if old is None:
        sql.set_meta("embedder", sig)
    elif old != sig:
        raise RuntimeError(f"index was built with embedder '{old}' but the current configuration is '{sig}'. "
                           f"Use a fresh DATA_DIR or re-index; mixing embedders corrupts retrieval.")


def build_container(s: Settings) -> Container:
    if s.sqlite_path != ":memory:":
        os.makedirs(os.path.dirname(os.path.abspath(s.sqlite_path)), exist_ok=True)
    if s.qdrant_path != ":memory:" and not s.qdrant_url:
        os.makedirs(s.qdrant_path, exist_ok=True)
    sql = SQLiteStore(s.sqlite_path)
    emb = make_embedder(s.embedder, s.embedding_dim, s.embedder_model, s.embedder_query_prefix, s.torch_num_threads,
                        s.sim_encode_ms, s.sim_cores)
    _check_embedder(sql, emb)
    qd = QdrantStore(s.qdrant_path, emb.dim, s.qdrant_url)
    metrics, cache = Metrics(), LRUCache(s.cache_size)
    vec_cache = LRUCache(s.query_embed_cache) if s.query_embed_cache > 0 else None
    encoder = EncoderService(emb, s.encoder_workers, s.encoder_queue_max, s.overload_policy, metrics, s.encoder_max_wait_ms)
    query_pool = ThreadPoolExecutor(s.query_threads, thread_name_prefix="scr-query")     # sqlite / qdrant lookups (fast, bounded)
    ingest_pool = ThreadPoolExecutor(s.ingest_threads, thread_name_prefix="scr-ingest")
    worker = IndexingWorker(MessageProcessor(s, sql, qd, emb, encoder, ingest_pool), sql, s.worker_count, s.max_retries,
                            on_event=lambda n, v: metrics.observe(n, v), retry_failed_on_start=s.retry_failed_on_start)
    retr = Retriever(s, sql, qd, emb, cache, Contextualizer(sql), make_reranker(s.reranker), metrics, encoder, query_pool, vec_cache)
    return Container(s, sql, qd, emb, metrics, cache, SessionManager(sql), worker, retr,
                     ContextAggregator(s.context_token_budget), Generator(s), encoder, query_pool, ingest_pool, vec_cache)


def get_c(request: Request) -> Container:
    return request.app.state.c
