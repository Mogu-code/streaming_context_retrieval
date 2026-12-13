"""Environment-driven settings. No secrets are hardcoded."""
from __future__ import annotations
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()   # .env is honoured; real environment variables take precedence


def _e(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    data_dir: str = field(default_factory=lambda: _e("DATA_DIR", "./data"))
    qdrant_path: str = field(default_factory=lambda: _e("QDRANT_PATH", "./data/qdrant"))
    sqlite_path: str = field(default_factory=lambda: _e("SQLITE_PATH", "./data/scr.sqlite3"))
    embedder: str = field(default_factory=lambda: _e("EMBEDDER", "hash"))
    embedding_dim: int = field(default_factory=lambda: int(_e("EMBEDDING_DIM", "384")))
    chunk_strategy: str = field(default_factory=lambda: _e("CHUNK_STRATEGY", "message"))
    chunk_merge_window: int = field(default_factory=lambda: int(_e("CHUNK_MERGE_WINDOW", "3")))
    chunk_max_chars: int = field(default_factory=lambda: int(_e("CHUNK_MAX_CHARS", "800")))
    rrf_k: int = field(default_factory=lambda: int(_e("RRF_K", "60")))
    candidate_multiplier: int = field(default_factory=lambda: int(_e("CANDIDATE_MULTIPLIER", "4")))
    cache_size: int = field(default_factory=lambda: int(_e("CACHE_SIZE", "512")))
    reranker: str = field(default_factory=lambda: _e("RERANKER", "none"))
    worker_count: int = field(default_factory=lambda: int(_e("WORKER_COUNT", "2")))
    max_retries: int = field(default_factory=lambda: int(_e("MAX_RETRIES", "3")))
    context_token_budget: int = field(default_factory=lambda: int(_e("CONTEXT_TOKEN_BUDGET", "600")))
    deadline_ms: int = field(default_factory=lambda: int(_e("DEADLINE_MS", "250")))
    buffer_max: int = field(default_factory=lambda: int(_e("BUFFER_MAX", "16")))
    rerank_margin: float = field(default_factory=lambda: float(_e("RERANK_MARGIN", "0.15")))
    model_context_tokens: int = field(default_factory=lambda: int(_e("MODEL_CONTEXT_TOKENS", "8000")))
    prompt_reserve_tokens: int = field(default_factory=lambda: int(_e("PROMPT_RESERVE_TOKENS", "2500")))
    router_threshold: float = field(default_factory=lambda: float(_e("ROUTER_THRESHOLD", "0.8")))
    llm_provider: str = field(default_factory=lambda: _e("LLM_PROVIDER", "extractive"))
    llm_model: str = field(default_factory=lambda: _e("LLM_MODEL", ""))
    llm_api_key: str = field(default_factory=lambda: _e("LLM_API_KEY", ""))
    llm_base_url: str = field(default_factory=lambda: _e("LLM_BASE_URL", ""))
