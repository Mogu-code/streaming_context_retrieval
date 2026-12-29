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
    # --- v0.3: embedder configuration
    embedder_model: str = field(default_factory=lambda: _e("EMBEDDER_MODEL", ""))                 # "" = BAAI/bge-small-en-v1.5
    embedder_query_prefix: str | None = field(default_factory=lambda: os.environ.get("EMBEDDER_QUERY_PREFIX"))   # None = model default
    torch_num_threads: int = field(default_factory=lambda: int(_e("TORCH_NUM_THREADS", "0")))     # 0 = torch default
    sim_encode_ms: float = field(default_factory=lambda: float(_e("SIM_ENCODE_MS", "25")))        # EMBEDDER=sim capacity model
    sim_cores: int = field(default_factory=lambda: int(_e("SIM_CORES", "1")))
    embed_context: int = field(default_factory=lambda: int(_e("EMBED_CONTEXT", "0")))             # context-window embedding: previous N msgs
    # --- v0.3: dense/sparse fusion weights (1.0 = plain RRF)
    rrf_weight_dense: float = field(default_factory=lambda: float(_e("RRF_WEIGHT_DENSE", "1.0")))
    rrf_weight_sparse: float = field(default_factory=lambda: float(_e("RRF_WEIGHT_SPARSE", "1.0")))
    rrf_weight_buffer: float = field(default_factory=lambda: float(_e("RRF_WEIGHT_BUFFER", "1.0")))
    # --- v0.3: overload control
    overload_policy: str = field(default_factory=lambda: _e("OVERLOAD_POLICY", "shed"))          # shed | off (legacy, unbounded)
    encoder_workers: int = field(default_factory=lambda: int(_e("ENCODER_WORKERS", "1")))        # concurrent encodes (query + ingest share)
    encoder_queue_max: int = field(default_factory=lambda: int(_e("ENCODER_QUEUE_MAX", "1024")))   # hard memory backstop on waiting query encodes
    encoder_max_wait_ms: float = field(default_factory=lambda: float(_e("ENCODER_MAX_WAIT_MS", "200")))  # shed when expected queueing delay exceeds this
    max_queue_wait_ms: int = field(default_factory=lambda: int(_e("MAX_QUEUE_WAIT_MS", "1000"))) # shed requests already this old at the handler
    query_threads: int = field(default_factory=lambda: int(_e("QUERY_THREADS", "4")))            # sqlite/qdrant lookups
    ingest_threads: int = field(default_factory=lambda: int(_e("INGEST_THREADS", "2")))
    query_embed_cache: int = field(default_factory=lambda: int(_e("QUERY_EMBED_CACHE", "2048"))) # query + buffered-doc vector cache (0 = off)
    retry_failed_on_start: bool = field(default_factory=lambda: _e("RETRY_FAILED_ON_START", "0").lower() in ("1", "true", "yes"))
    ws_max_message_bytes: int = field(default_factory=lambda: int(_e("WS_MAX_MESSAGE_BYTES", "65536")))
    qdrant_url: str = field(default_factory=lambda: _e("QDRANT_URL", ""))
    llm_provider: str = field(default_factory=lambda: _e("LLM_PROVIDER", "extractive"))
    llm_model: str = field(default_factory=lambda: _e("LLM_MODEL", ""))
    llm_api_key: str = field(default_factory=lambda: _e("LLM_API_KEY", ""))
    llm_base_url: str = field(default_factory=lambda: _e("LLM_BASE_URL", ""))
