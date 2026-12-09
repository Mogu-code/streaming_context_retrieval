from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Any

from fastapi import Request

from app.core.config import Settings
from app.ingestion.embedder import make_embedder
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


def build_container(s: Settings) -> Container:
    if s.sqlite_path != ":memory:":
        os.makedirs(os.path.dirname(os.path.abspath(s.sqlite_path)), exist_ok=True)
    if s.qdrant_path != ":memory:":
        os.makedirs(s.qdrant_path, exist_ok=True)
    sql = SQLiteStore(s.sqlite_path)
    emb = make_embedder(s.embedder, s.embedding_dim)
    qd = QdrantStore(s.qdrant_path, emb.dim)
    metrics, cache = Metrics(), LRUCache(s.cache_size)
    worker = IndexingWorker(MessageProcessor(s, sql, qd, emb), sql, s.worker_count, s.max_retries,
                            on_event=lambda n, v: metrics.observe(n, v))
    retr = Retriever(s, sql, qd, emb, cache, Contextualizer(sql), make_reranker(s.reranker), metrics)
    return Container(s, sql, qd, emb, metrics, cache, SessionManager(sql), worker, retr,
                     ContextAggregator(s.context_token_budget), Generator(s))


def get_c(request: Request) -> Container:
    return request.app.state.c
