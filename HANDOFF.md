# HANDOFF (for the next AI/human coding session)

_Last updated: 2026-12-09._

## Status
Working MVP (Python 3.12, FastAPI, embedded Qdrant, SQLite FTS5). **Verified by actually running:** `python -m pytest -q` → 18 passed; `python demo/demo.py` completed end to end; `evaluation/scripts/run_eval.py` ran for `message` and `merged` chunking (results in `evaluation/results/`, smoke only).

| Area | State |
|---|---|
| Sessions, REST + WS ingestion, status | Works, tested |
| Idempotent incremental indexing, retries, crash-resume | Works, tested (retry/failed path, duplicate, 409) |
| Chunking `message` / `merged` | Works, tested |
| Dense (Qdrant local), sparse (FTS5 BM25), hybrid RRF, recent baseline | Works, tested |
| Filters (speaker/before/after) | Post-filter; speaker tested, before/after untested |
| Cache (LRU, invalidated by index version) | Works, tested |
| /metrics (p50/p95/p99, cache, queue) | Works, basic test |
| Contextualizer (rule-based), aggregator, extractive RAG | Works, tested |
| OpenAI / Anthropic providers | Written, **never executed** |
| `EMBEDDER=bge`, cross-encoder reranker | Written, **never executed** (no HF access in sandbox) |
| Frontend | Not built (CLI demo + /docs) |
| Load testing (Locust/k6), ranx integration | Not started |
| Real datasets / 3 domains / ablations / paper | Not started |

## Run
See README. Key env vars in `.env.example`. Tests use `:memory:` stores; the demo uses a temp dir.

## Observations / bugs / limitations
* Default embedder is lexical hashing → "dense" results are not semantic; do not report them as such.
* Sequential demo query: rule-based contextualisation pulled in generic recent text; context for "connect vector DB and backend" contained m06/m09 but also m01/m04/m08/m14 and missed m05/m10. Multi-hop retrieval quality needs work (e.g. query decomposition, per-entity retrieval, supersession handling: later decisions should outrank earlier ones — currently chronological order is only presentational).
* "Decision later changed" is not modelled; both old and new decision may appear.
* Filters applied after retrieval (may return < top_k). Embedded Qdrant ignores payload indexes and is single-process. Single SQLite connection + lock. No auth/rate limiting/retention policy.
* `SessionStatus.message_count` etc. are computed per call (fine at this scale).
* Starlette warns that TestClient with `httpx` is deprecated (harmless).
* Reproducibility: `evaluation/datasets/synthetic_smoke.json` is a copy of `demo/sample_conversation.json`.

## Decisions
See `docs/DECISIONS.md`. Unconfirmed requirements: `docs/OPEN_QUESTIONS.md` (do not invent answers).

## Next tasks (priority order)
1. On a networked machine: `pip install sentence-transformers`, run tests + eval with `EMBEDDER=bge`; fix whatever breaks; record real numbers.
2. Get mentor answers to OPEN_QUESTIONS (latency scope, 20% metric, datasets, 500 vs 1000 queries).
3. Choose 3 domains/datasets (evaluate LongMemEval); build eval sets with human-verified labels; adopt ranx/ir-measures.
4. Latency/freshness/throughput benchmarks (Locust/k6) at 10³–10⁵ messages; profile before optimising.
5. Ablations (chunking window, RRF k, candidates, contextualisation, reranker).
6. Better sequential retrieval (query decomposition, recency/supersession-aware ranking); optional LLM contextualiser.
7. Test OpenAI/Anthropic providers; build minimal frontend; CI (pytest); Dockerfile.
8. Systematic literature review; verify ⚠️ items in RESEARCH_NOTES.
