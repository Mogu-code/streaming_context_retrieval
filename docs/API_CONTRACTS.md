# API contracts (v0.1) — interactive docs at `/docs` when running

| Method | Path | Notes |
|---|---|---|
| POST | `/sessions` | body optional `{session_id?, metadata?}` → 201. Existing ID returns the existing session. |
| POST | `/sessions/{id}/messages?wait=false` | 202 `MessageOut`. `wait=true` blocks until indexed/failed. 404 unknown session, 409 ID reuse with different content, 422 invalid. |
| WS | `/ws/sessions/{id}` | Send `MessageIn` JSON. Receive `{"event":"received"}` then `{"event":"indexed"|"failed","index_lag_ms"}` or `{"event":"error","detail"}`. Close 4404 on unknown session. |
| POST | `/retrieve` | Retrieval only. |
| POST | `/rag/query` | Retrieve → aggregate → generate. |
| GET | `/sessions/{id}/status` | counts per status, `pending_tasks`, `last_index_lag_ms`. |
| GET | `/health`, `/metrics` | `/metrics`: counters, p50/p95/p99 per series, cache hits/misses, queue depth. |

## MessageIn
`{"message_id"?: str, "speaker": str, "content": str, "timestamp"?: ISO8601 (default now), "metadata"?: {}}` — `session_id` comes from the URL (not the body) to prevent mismatches.

## /retrieve request
`{"query_id","session_id","assistant_id","query","top_k"=5 (1–50),"method"="hybrid"|"dense"|"sparse"|"recent","filters"={speaker?,before?,after?},"contextualize"=false,"use_cache"=true}`

## /retrieve response
`{query_id, session_id, assistant_id, method, effective_query, cache_hit, latency:{total_ms, contextualize_ms, embed_ms, dense_ms, sparse_ms, fusion_ms, rerank_ms}, results:[{rank, message_id, chunk_id, seq, speaker, timestamp, content, score, sources[]}]}`

`score` is method-specific (cosine / negated BM25 / RRF) and **not comparable across methods**.

## /rag/query response
`{answer, provider, context:{items[], source_message_ids[], tokens_used, token_budget, dropped_duplicates, dropped_over_budget}, retrieval_latency_ms, aggregation_ms, generation_ms, end_to_end_ms, note}`
`provider` is `extractive` (no key; returns evidence, no synthesis) unless `LLM_PROVIDER` + `LLM_API_KEY` are set. Unreachable LLM → falls back to extractive with a `note`.

---
## v0.2 additions (see CHANGELOG)
* `MessageIn.supersedes: [message_id]` (earlier messages in the same session; unknown id -> 422). `MessageOut.superseded_by`.
* `DELETE /sessions/{id}/messages/{message_id}` -> `{status:"deleted", chunks_removed, reindexed_neighbours}`; 404 if unknown.
* `/retrieve` request: `method` also `ladder`; `use_buffer` (default true); `validity` (default `prefer_current`); `deadline_ms` (ladder).
* `/retrieve` response: `watermark`, `head_seq`, `pending_unindexed`, `degraded`, `stages`, `latency.buffer_ms`; items: `covered_message_ids`, `in_buffer`, `superseded`, `superseded_by`.
* `/rag/query`: `chat_mode` retrieve|auto|full; response `route` = retrieval|full_chat; context has `watermark`, `pending_unindexed`, per-item `superseded`.
* `/sessions/{id}/status`: `watermark`, `head_seq`, `deleted`.
