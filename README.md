# Streaming Context Retrieval for Real-Time User Interactions  (v0.2)

Session-aware, incrementally indexed conversational memory: dense + sparse + RRF retrieval, read-your-writes buffer, per-session watermark,
explicit supersession labels, tombstone deletes, deadline-protected retrieval ("ladder") and an optional router, behind a FastAPI/WebSocket API with
a retrieval-only endpoint for benchmarking. Six-month undergraduate research project. **A working baseline plus an evaluation toolkit — not a
finished system, and no performance or novelty claim has been demonstrated.** Start with [HANDOFF.md](HANDOFF.md).

## Quick start (Windows PowerShell; on Linux/macOS use `source .venv/bin/activate`)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1                 # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements-dev.txt        # run inside the activated venv
copy .env.example .env                     # optional: .env is loaded automatically; real env vars override it
python -m pytest -q                        # 25 tests (hash embedder, offline)
python demo/demo.py                        # server + 46-message conversation + methods compared + RAG + supersession + parallel assistants
uvicorn app.main:app                       # http://127.0.0.1:8000/docs  (GET / is intentionally 404)
```
Real embeddings (recommended before measuring anything): `pip install sentence-transformers`, then `$env:EMBEDDER="bge"` (or `EMBEDDER=bge` in `.env`).
First use downloads BAAI/bge-small-en-v1.5; optional `$env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"`, and `HF_HUB_OFFLINE=1` afterwards.
The default `EMBEDDER=hash` is an offline lexical stand-in, **not** semantic.

## Experiments
```powershell
# datasets (LoCoMo is downloaded separately; check its licence)
curl.exe -L -o locomo10.json https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
python evaluation/scripts/make_real_datasets.py --locomo locomo10.json --convs 3 --sequential
python evaluation/scripts/run_eval.py --dataset evaluation/datasets/locomo_conv0.json --k 5 --reps 1
python evaluation/scripts/run_eval.py --dataset evaluation/datasets/sequential_filler40.json --k 3 --reps 1 --validity include   # ablation
python evaluation/scripts/freshness_test.py --trials 30 --encode-delay-ms 150      # read-your-writes
python evaluation/scripts/load_test.py --rps 50 --seconds 10 --write-rps 5 --method ladder
```

## Key API fields
`POST /retrieve` — `method` (hybrid|dense|sparse|ladder|recent), `use_buffer`, `validity` (include|prefer_current|current_only), `deadline_ms`, `contextualize`, `filters`.
`POST /sessions/{id}/messages` — `supersedes: [earlier ids]`. `DELETE /sessions/{id}/messages/{mid}` — tombstone. `POST /rag/query` — `chat_mode` (retrieve|auto|full).
Responses carry `watermark`, `pending_unindexed`, `degraded`, `stages`, per-stage latency. Details: [docs/API_CONTRACTS.md](docs/API_CONTRACTS.md) (v0.1 baseline; see CHANGELOG for additions).

## Docs
[Architecture v0.2](docs/ARCHITECTURE.md) · [v7 gap analysis](docs/V7_GAP_ANALYSIS.md) · [Novelty checklist](docs/NOVELTY_CHECKLIST.md) · [Experiments](docs/EXPERIMENTS.md) · [Research notes](docs/RESEARCH_NOTES.md) · [Decisions](docs/DECISIONS.md) · [Open questions](docs/OPEN_QUESTIONS.md) · [Team plan](docs/TEAM_PLAN.md) · [Changelog](docs/CHANGELOG.md)

## Layout
`app/` (api · ingestion · retrieval · rag · storage · services · schemas) · `demo/` · `evaluation/` (datasets, scripts, results) · `tests/` · `docs/`
