# Decision log
| ID | Decision | Why | Revisit when |
|---|---|---|---|
| D1 | Modular monolith | Simplicity; no measured need for distribution | Throughput tests show saturation |
| D2 | SQLite for raw messages + FTS5/BM25 | Zero-ops, transactional, `bm25()` built in | Write contention or multi-node |
| D3 | Qdrant embedded/local mode | No server for demos; same client API as server | Multi-process/scale-out (move to Qdrant server; also enables payload indexes) |
| D4 | Default embedder `hash` (offline lexical hashing) | Sandbox cannot download models; keeps demo/tests offline. `EMBEDDER=bge` selects BAAI/bge-small-en-v1.5 (code written, **untested here**) | First action on a networked machine: run tests/eval with `bge` |
| D5 | RRF k=60, candidates = 4×top_k | Common default; no calibration needed | Ablation |
| D6 | Dedup results by source message | Callers expect evidence per message | If multi-chunk evidence matters |
| D7 | `session_id` only in URL for message ingest | Prevents body/URL mismatch leaking across sessions | — |
| D8 | Cache key includes indexed-message count | Correct invalidation without TTL | Large sessions (count is O(1) per session query today; fine) |
| D9 | Default LLM provider `extractive` | Demo must not need a key | — |
| D10 | Providers via raw `httpx`, not SDKs | Fewer dependencies; **OpenAI/Anthropic paths untested** (no key/network) | Before relying on them |
