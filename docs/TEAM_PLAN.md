# Team plan (5 members, 6 months)

| Member | Owns | Code areas |
|---|---|---|
| 1 Research & Evaluation | Literature review, datasets, metrics, baselines, experiment reports | `evaluation/`, `docs/RESEARCH_NOTES.md`, `docs/EXPERIMENTS.md` |
| 2 Streaming Ingestion | WebSocket ingestion, processing, chunking, incremental indexing | `app/ingestion/`, `app/api/websocket.py`, `app/api/messages.py` |
| 3 Retrieval Engine | Embeddings, Qdrant, sparse, hybrid, RRF, reranking | `app/retrieval/`, `app/storage/qdrant_store.py` |
| 4 Backend & Scalability | FastAPI, sessions, async, caching, concurrency, load tests | `app/main.py`, `app/services/`, `app/core/`, `app/storage/sqlite_store.py` |
| 5 RAG & Integration | Contextualisation, aggregation, LLM providers, demo/UI, integration, docs | `app/rag/`, `demo/`, `frontend/`, `README.md` |

## Roadmap
M1 literature, requirements, datasets, architecture · M2 ingestion, chunking, embeddings, Qdrant, storage · M3 dense/sparse, freshness, first benchmarks · M4 hybrid/RRF, aggregation, WS integration, cache/monitoring · M5 sequential RAG, parallel assistants, concurrency/scalability tests, ablations · M6 optimisation, final eval, live demo, paper, docs, open-source release.
**Reality check:** the MVP already covers parts of M2–M4 at toy scale. The effort left is mostly *measurement on real data, ablations, scalability work and scientific rigour*, not plumbing.

## Before parallel work (agree in week 1)
* **Contracts:** `app/schemas/*` and `docs/API_CONTRACTS.md` are the source of truth; change via PR + DECISIONS entry.
* **DB conventions:** `(session_id, message_id)` unique; `seq` per session; status values fixed; all queries session-scoped.
* **Git:** `main` protected and always runnable (`pytest` green); branches `feat/<area>-<topic>`; small PRs, one reviewer from a different area; Conventional Commit messages; CI runs `pytest`.
* **Definition of done:** tests + docs + HANDOFF update.
