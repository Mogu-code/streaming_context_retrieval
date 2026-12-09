# Frontend

Intentionally **not built** in the MVP so the backend could be verified first. Use:
* `python demo/demo.py` — CLI walkthrough with method comparison, RAG and parallel assistants.
* `http://localhost:8000/docs` — Swagger UI to ingest and query interactively.

Planned UI (Member 5): session selector, message ingestion (REST + WS), query box with method switch, ranked evidence with source IDs, per-stage latency, generated answer when `LLM_PROVIDER` is set. A static page calling the REST API is enough; no framework required.
