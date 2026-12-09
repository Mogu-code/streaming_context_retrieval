from __future__ import annotations
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import messages, rag, retrieval, sessions, websocket
from app.core.config import Settings
from app.core.container import build_container
from app.core.logging import setup_logging
from app.services.session_manager import SessionNotFound


def create_app(settings: Settings | None = None) -> FastAPI:
    setup_logging()
    s = settings or Settings()
    c = build_container(s)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await c.worker.start()
        logging.getLogger(__name__).info("started: embedder=%s chunking=%s", c.embedder.name, s.chunk_strategy)
        yield
        await c.worker.stop()

    app = FastAPI(title="Streaming Context Retrieval", version="0.1.0", lifespan=lifespan)
    app.state.c = c

    @app.exception_handler(SessionNotFound)
    async def _nf(_: Request, e: SessionNotFound):
        return JSONResponse({"detail": str(e)}, status_code=404)

    for r in (sessions.router, messages.router, retrieval.router, rag.router, websocket.router):
        app.include_router(r)

    @app.get("/health", tags=["ops"])
    async def health():
        return {"status": "ok", "embedder": c.embedder.name, "chunk_strategy": s.chunk_strategy,
                "llm_provider": c.generator.provider}

    @app.get("/metrics", tags=["ops"])
    async def metrics():
        m = c.metrics.snapshot()
        m["cache"] = {"hits": c.cache.hits, "misses": c.cache.misses}
        m["queue_pending"] = c.worker.pending
        return m

    return app


app = create_app()
