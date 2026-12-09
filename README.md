# Streaming Context Retrieval for Real-Time User Interactions

Session-aware, incrementally indexed conversational retrieval (dense + sparse + RRF) behind a FastAPI/WebSocket API, with a retrieval-only endpoint for benchmarking and a sequential RAG endpoint. Six-month undergraduate research project; **this repo is an MVP foundation, not a finished system** — see [HANDOFF.md](HANDOFF.md) for status.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # optional; defaults work with no key and no network
python -m pytest -q             # 18 tests
python demo/demo.py             # spawns server, ingests 46 messages, compares retrievers, RAG, parallel assistants
uvicorn app.main:app --reload   # then open http://localhost:8000/docs
python evaluation/scripts/run_eval.py --k 3    # harness smoke test (NOT research evidence)
```
Python 3.10+ (developed on 3.12). Config is read from the process environment (export vars or use `set -a; source .env; set +a`).

## Embeddings: important
Default `EMBEDDER=hash` is an offline feature-hashing embedder (lexical overlap, not semantic) so everything runs without downloads. For real dense retrieval: `pip install sentence-transformers` and `EMBEDDER=bge` (BAAI/bge-small-en-v1.5). The bge path is implemented but was **not run** during setup (no HuggingFace access).

## LLM generation
`LLM_PROVIDER=extractive` (default) returns the aggregated evidence with source IDs, no API key. To generate: `LLM_PROVIDER=openai|anthropic`, `LLM_API_KEY=...`, optional `LLM_MODEL`, `LLM_BASE_URL`. Those code paths are untested here.

## Layout
`app/` API · ingestion · retrieval · rag · storage · services · schemas | `demo/` | `evaluation/` | `tests/` | `docs/` (brief, architecture, API, research notes, experiments, decisions, open questions, team plan).

## Docs
[Architecture](docs/ARCHITECTURE.md) · [API](docs/API_CONTRACTS.md) · [Research notes](docs/RESEARCH_NOTES.md) · [Experiments](docs/EXPERIMENTS.md) · [Open questions](docs/OPEN_QUESTIONS.md) · [Decisions](docs/DECISIONS.md) · [Team plan](docs/TEAM_PLAN.md)

## Not claimed
No latency target, quality improvement, scalability, or novelty has been demonstrated. Those are targets to be measured on real datasets.
