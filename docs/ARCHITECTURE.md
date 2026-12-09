# Architecture

Modular monolith (one FastAPI process, `asyncio`, a small worker pool). No Redis/Kafka/K8s: nothing measured yet requires them.

```mermaid
flowchart LR
  subgraph Ingestion
    C1[Client REST / WebSocket] --> V[Validate session + message]
    V --> P[(SQLite: raw message<br/>status=received)]
    P --> Q[[asyncio queue]]
    Q --> W[Worker x N<br/>retry + backoff]
    W --> CH[Incremental chunker]
    CH --> EM[Embedder<br/>thread pool]
    EM --> QD[(Qdrant local)]
    CH --> FTS[(SQLite FTS5 / BM25)]
    QD --> DONE[status=indexed]
    FTS --> DONE
  end
  subgraph Retrieval
    R[POST /retrieve or /rag/query<br/>session_id, query_id, assistant_id] --> CTX[Contextualizer<br/>optional]
    CTX --> CA{LRU cache<br/>key incl. index version}
    CA -- miss --> D[Dense search]
    CA -- miss --> S[Sparse search]
    D --> F[RRF fusion]
    S --> F
    F --> DD[Dedup by message]
    DD --> RR[Reranker optional]
    RR --> OUT[Ranked evidence]
    OUT --> AG[Context aggregator<br/>dedup, budget, chronological]
    AG --> LLM[Generator provider<br/>extractive / OpenAI / Anthropic]
  end
  QD -.-> D
  FTS -.-> S
```

## Key properties
* **Incremental:** only the new message is chunked/embedded. `merged` chunking looks back at the previous *window-1* stored messages, never re-embeds them.
* **Idempotent:** `(session_id, message_id)` is unique; same ID + same content = duplicate (no re-index); same ID + different content = HTTP 409. Qdrant point IDs are `uuid5(session, chunk_id)` and FTS rows are delete+insert, so retries cannot duplicate.
* **Durable first:** raw message is committed to SQLite *before* queueing. Worker retries with backoff; after `MAX_RETRIES` status=`failed` (message kept, queryable). On startup unfinished messages are re-queued.
* **Status machine:** `received → processing → indexed | failed`. `indexed_at − received_at` is the **index freshness lag** (`/metrics` → `index_lag_ms`).
* **Isolation:** every Qdrant search carries a `session_id` filter; every FTS query filters `session_id`; chunk lookup is session-scoped. Tested (`test_concurrency.py`).
* **Parallel assistants:** retrieval is read-only over shared indexes; each request carries `query_id`/`assistant_id` echoed in the response. No assistant-to-assistant communication (unconfirmed requirement; see OPEN_QUESTIONS).
* **Sequential queries:** `contextualize=true` expands short/referential queries ("these two", "it") with the most recent turns (rule-based baseline). The aggregator then dedups, enforces a token budget, orders chronologically and keeps source IDs/timestamps.
* **Cache:** key = (session, method, effective query, top_k, filters, *indexed-message count*), so new indexed data invalidates stale entries.
* **Latency accounting** is returned per request: contextualize, embed, dense, sparse, fusion, rerank, total (retrieval only). `/rag/query` adds aggregation, generation, end-to-end.

## Replaceable seams
`Embedder` protocol (hash / bge), `QdrantStore` (local → server), `Generator` providers, `Reranker`, chunking strategy (env).

## Known architectural limits
Single process; SQLite single connection under a lock; embedded Qdrant is not multi-process; filters are applied after retrieval (post-filter); no auth; no retention/anonymisation policy.
