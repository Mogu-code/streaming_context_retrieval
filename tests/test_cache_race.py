"""Regression tests for Task 3:
1. Check-then-use eviction race between cache_covers() and encode_query_and_docs()
   must NOT call embedder.embed() directly on the event loop / bypassing EncoderService.
2. Vector cache hits must be counted once per lookup, not twice.
"""
from __future__ import annotations
import threading
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import make_settings


def _mk_and_seed(tmp_path, **kw):
    kw = {"embedder": "sim", "sim_encode_ms": 20.0, "encoder_max_wait_ms": 50.0, **kw}
    c = TestClient(create_app(make_settings(tmp_path, **kw)))
    return c


def _seed(c, sid="s"):
    c.post("/sessions", json={"session_id": sid})
    c.post(f"/sessions/{sid}/messages?wait=true",
           json={"message_id": "m0", "speaker": "u", "content": "We use FastAPI for the backend."})


def test_vec_cache_hits_not_double_counted(tmp_path):
    with _mk_and_seed(tmp_path) as c:
        _seed(c)
        app = c.app.state.c
        q = {"query_id": "q1", "session_id": "s", "assistant_id": "a",
             "query": "which backend do we use", "method": "hybrid", "use_cache": False}
        assert c.post("/retrieve", json=q).status_code == 200  # warm vec_cache
        hits_before = app.vec_cache.hits
        r = c.post("/retrieve", json=q)
        assert r.status_code == 200
        assert app.vec_cache.hits - hits_before == 1, (
            f"expected 1 vec_cache hit for 1 query lookup, got {app.vec_cache.hits - hits_before}"
        )


def test_eviction_between_check_and_use_cannot_bypass_encoder(tmp_path):
    """Simulate LRU eviction happening right after cache_covers() returns True.
    With a check-then-use gap, _encode_sync runs inline on the event loop and calls
    embedder.embed() directly even though EncoderService is completely saturated."""
    with _mk_and_seed(tmp_path) as c:
        _seed(c)
        app = c.app.state.c
        q = {"query_id": "q1", "session_id": "s", "assistant_id": "a",
             "query": "which backend do we use", "method": "hybrid", "use_cache": False}
        assert c.post("/retrieve", json=q).status_code == 200  # warm vec_cache
        calls_before = app.embedder.calls
        embed_threads: list[int] = []
        orig_embed = app.embedder.embed

        def tracked_embed(texts):
            embed_threads.append(threading.get_ident())
            return orig_embed(texts)

        # Simulate eviction right after the first vec_cache.get() returns a hit
        orig_get = app.vec_cache.get
        evicted = {"done": False}

        def evict_after_first_hit(key):
            val = orig_get(key)
            if val is not None and not evicted["done"]:
                evicted["done"] = True
                app.vec_cache._d.clear()
            return val

        app.embedder.embed = tracked_embed
        app.vec_cache.get = evict_after_first_hit
        # Completely saturate EncoderService so any real encode MUST be shed (503), never run directly
        app.encoder.admitted = 10_000
        try:
            r = c.post("/retrieve", json=q)
        finally:
            app.encoder.admitted = 0
            app.vec_cache.get = orig_get
            app.embedder.embed = orig_embed

        assert app.embedder.calls == calls_before, (
            f"embedder.embed() ran directly (bypassing saturated EncoderService)! "
            f"calls {calls_before} -> {app.embedder.calls}"
        )
        # Single atomic lookup already retrieved the cached vector before eviction, so it returns 200 without re-encoding.
        assert r.status_code == 200
        assert r.json()["latency"]["encoded_texts"] == 0


def test_evicted_key_before_lookup_is_shed_not_run_directly(tmp_path):
    with _mk_and_seed(tmp_path) as c:
        _seed(c)
        app = c.app.state.c
        q = {"query_id": "q1", "session_id": "s", "assistant_id": "a",
             "query": "never cached query text", "method": "hybrid", "use_cache": False}
        calls_before = app.embedder.calls
        app.encoder.admitted = 10_000
        try:
            r = c.post("/retrieve", json=q)
        finally:
            app.encoder.admitted = 0
        assert r.status_code == 503
        assert app.embedder.calls == calls_before
