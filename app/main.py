from __future__ import annotations
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import messages, rag, retrieval, sessions, websocket
from app.core.config import Settings
from app.core.container import build_container
from app.core.overload import ArrivalClockMiddleware, Overloaded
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
        await c.generator.aclose()
        c.close()

    app = FastAPI(title="Streaming Context Retrieval", version="0.3.0", lifespan=lifespan)
    app.state.c = c
    app.add_middleware(ArrivalClockMiddleware)          # stamps request arrival: queueing counts against the deadline

    @app.exception_handler(Overloaded)
    async def _ov(_: Request, e: Overloaded):
        c.metrics.inc("http_503_overloaded")
        return JSONResponse({"detail": "overloaded", "reason": e.reason}, status_code=503,
                            headers={"Retry-After": str(max(1, round(e.retry_after_s)))})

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
        m["encoder"] = c.encoder.stats()
        if c.vec_cache is not None:
            m["vector_cache"] = {"hits": c.vec_cache.hits, "misses": c.vec_cache.misses}
        return m

    return app


_app: FastAPI | None = None


def __getattr__(name: str):
    """Lazy `app` so `uvicorn app.main:app` works WITHOUT importing this module creating ./data, opening SQLite and locking
    embedded Qdrant (v0.2 did all of that at import time, including from tests)."""
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(name)
