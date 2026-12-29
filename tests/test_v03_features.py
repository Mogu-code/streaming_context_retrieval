"""Tests for v0.3 features not covered by test_v03_overload.py:
- parse_filters naive vs aware timestamps + 422 on bad filters
- SQLiteStore._migrate from v0.2 schema (no messages.ts, no chunks_fts.skey)
- EMBED_CONTEXT (per-message content/coverage preserved, embed_text carries context, buffer parity)
- RRF weights (global settings and per-request rrf_weights override)
- vector cache (hits/misses, disabled when QUERY_EMBED_CACHE=0)
- WS_MAX_MESSAGE_BYTES
- RETRY_FAILED_ON_START (False vs True)
"""
from __future__ import annotations
import json
import sqlite3
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.ingestion.chunker import chunk_message
from app.main import create_app
from app.retrieval.filters import Filters, parse_filters, parse_ts
from app.retrieval.fusion import rrf
from app.storage.sqlite_store import SQLiteStore
from tests.conftest import make_settings


# ---------------------------------------------------------------- parse_filters (naive vs aware)
def test_parse_filters_naive_and_aware_timestamps_match_as_utc():
    f_naive = parse_filters({"after": "2026-01-01T10:00:00", "before": "2026-01-01T12:00:00", "speaker": "alice"})
    f_aware = parse_filters({"after": "2026-01-01T10:00:00Z", "before": "2026-01-01T12:00:00+00:00", "speaker": "alice"})
    f_offset = parse_filters({"after": "2026-01-01T15:30:00+05:30", "before": "2026-01-01T17:30:00+05:30", "speaker": "alice"})
    assert f_naive == f_aware == f_offset
    assert f_naive.ok("alice", parse_ts("2026-01-01T11:00:00"))
    assert f_naive.ok("alice", parse_ts("2026-01-01T11:00:00+00:00"))
    assert not f_naive.ok("alice", parse_ts(datetime(2026, 1, 1, 9, 59, tzinfo=timezone.utc)))
    assert not f_naive.ok("bob", parse_ts("2026-01-01T11:00:00Z"))


def test_parse_filters_rejects_unknown_keys_and_bad_timestamps():
    with pytest.raises(ValueError, match="unsupported filter"):
        parse_filters({"topic": "rag"})
    with pytest.raises(ValueError, match="bad filter timestamp"):
        parse_filters({"before": "not-a-timestamp"})


def test_retrieve_endpoint_returns_422_on_bad_filter_and_handles_naive_filter(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        c.post("/sessions", json={"session_id": "s"})
        c.post("/sessions/s/messages?wait=true",
               json={"message_id": "m1", "speaker": "alice", "content": "FastAPI is our backend",
                     "timestamp": "2026-01-01T10:00:00"})  # naive timestamp
        c.post("/sessions/s/messages?wait=true",
               json={"message_id": "m2", "speaker": "bob", "content": "FastAPI runs fast",
                     "timestamp": "2026-01-01T14:00:00Z"})  # aware timestamp
        r = c.post("/retrieve", json={
            "query_id": "q", "session_id": "s", "assistant_id": "a", "query": "FastAPI backend",
            "filters": {"before": "2026-01-01T12:00:00Z"}, "use_cache": False,
        })
        assert r.status_code == 200
        assert [x["message_id"] for x in r.json()["results"]] == ["m1"]
        bad = c.post("/retrieve", json={
            "query_id": "q2", "session_id": "s", "assistant_id": "a", "query": "FastAPI",
            "filters": {"bogus": 1},
        })
        assert bad.status_code == 422


# ---------------------------------------------------------------- SQLiteStore._migrate from v0.2
def test_sqlite_migrate_from_v02_schema(tmp_path):
    db_path = tmp_path / "v02.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE sessions(session_id TEXT PRIMARY KEY, created_at REAL, metadata TEXT);
        CREATE TABLE messages(
          message_id TEXT NOT NULL, session_id TEXT NOT NULL, seq INTEGER NOT NULL,
          speaker TEXT NOT NULL, content TEXT NOT NULL, timestamp TEXT NOT NULL,
          metadata TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
          last_error TEXT, received_at REAL, indexed_at REAL,
          supersedes TEXT NOT NULL DEFAULT '[]', superseded_by TEXT,
          PRIMARY KEY (session_id, message_id));
        CREATE TABLE chunks(
          chunk_id TEXT NOT NULL, session_id TEXT NOT NULL, message_id TEXT NOT NULL,
          seq INTEGER NOT NULL, content TEXT NOT NULL, covered TEXT NOT NULL DEFAULT '[]',
          PRIMARY KEY (session_id, chunk_id));
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
          content, chunk_id UNINDEXED, session_id UNINDEXED, tokenize='porter unicode61');
    """)
    conn.execute("INSERT INTO sessions VALUES ('s1', 1.0, '{}')")
    conn.execute("INSERT INTO sessions VALUES ('s2', 2.0, '{}')")
    conn.execute("INSERT INTO messages VALUES ('m1','s1',1,'alice','Qdrant vector database','2026-01-01T10:00:00','{}','indexed',1,NULL,1.0,1.1,'[]',NULL)")
    conn.execute("INSERT INTO messages VALUES ('m2','s2',1,'bob','Qdrant secret other session','2026-01-01T11:00:00Z','{}','indexed',1,NULL,2.0,2.1,'[]',NULL)")
    conn.execute("INSERT INTO chunks VALUES ('m1#0','s1','m1',1,'Qdrant vector database','[\"m1\"]')")
    conn.execute("INSERT INTO chunks VALUES ('m2#0','s2','m2',1,'Qdrant secret other session','[\"m2\"]')")
    conn.execute("INSERT INTO chunks_fts(content,chunk_id,session_id) VALUES ('Qdrant vector database','m1#0','s1')")
    conn.execute("INSERT INTO chunks_fts(content,chunk_id,session_id) VALUES ('Qdrant secret other session','m2#0','s2')")
    conn.commit()
    conn.close()

    store = SQLiteStore(str(db_path))
    try:
        m1 = store.get_message("s1", "m1")
        assert m1 is not None and m1["ts"] == parse_ts("2026-01-01T10:00:00")
        hits_s1 = store.sparse_search("s1", "Qdrant", 5)
        assert [cid for cid, _ in hits_s1] == ["m1#0"]
        hits_s1_f = store.sparse_search("s1", "Qdrant", 5, Filters(speaker="alice", before=parse_ts("2026-01-01T10:30:00Z")))
        assert [cid for cid, _ in hits_s1_f] == ["m1#0"]
        hits_s1_empty = store.sparse_search("s1", "Qdrant", 5, Filters(speaker="bob"))
        assert hits_s1_empty == []
    finally:
        store.close()


# ---------------------------------------------------------------- EMBED_CONTEXT
def test_embed_context_keeps_content_and_coverage_per_message(tmp_path):
    prev = [{"message_id": "m0", "seq": 1, "speaker": "alice", "content": "We are discussing the backend."}]
    msg = {"message_id": "m1", "seq": 2, "speaker": "bob", "content": "Let us pick FastAPI."}
    chunks = chunk_message(msg, prev, strategy="message", max_chars=800, window=3, embed_context=2)
    assert len(chunks) == 1
    assert chunks[0]["content"] == "Let us pick FastAPI."
    assert chunks[0]["covered_message_ids"] == ["m1"]
    assert "backend" in chunks[0]["embed_text"] and "FastAPI" in chunks[0]["embed_text"]

    # End-to-end: retriever._state builds buffered embed_texts with the same context rule
    with TestClient(create_app(make_settings(tmp_path, chunk_strategy="message", embed_context=1))) as c:
        c.post("/sessions", json={"session_id": "s"})
        c.post("/sessions/s/messages?wait=true",
               json={"message_id": "m0", "speaker": "alice", "content": "Regarding deployment server config"})
        c.post("/sessions/s/messages",  # leave pending if worker hasn't finished, or check _state directly
               json={"message_id": "m1", "speaker": "bob", "content": "Use gunicorn workers"})
        app = c.app.state.c
        app.sql.set_status("s", "m1", "received")
        _, _, pend, _, embed_texts = app.retriever._state("s", 16, True)
        assert [m["message_id"] for m in pend] == ["m1"]
        assert "deployment" in embed_texts[0] and "gunicorn" in embed_texts[0]


# ---------------------------------------------------------------- RRF weights
def test_rrf_weights_function_and_request_override(tmp_path):
    base = rrf({"dense": ["a", "b"], "sparse": ["b", "a"]}, k=60)
    assert base[0][1] == pytest.approx(base[1][1])
    weighted = rrf({"dense": ["a", "b"], "sparse": ["b", "a"]}, k=60, weights={"dense": 3.0, "sparse": 0.5})
    assert weighted[0][0] == "a" and weighted[0][1] > weighted[1][1]

    with TestClient(create_app(make_settings(tmp_path, rrf_weight_dense=2.0, rrf_weight_sparse=0.5))) as c:
        c.post("/sessions", json={"session_id": "s"})
        c.post("/sessions/s/messages?wait=true", json={"message_id": "m1", "speaker": "u", "content": "FastAPI backend"})
        c.post("/sessions/s/messages?wait=true", json={"message_id": "m2", "speaker": "u", "content": "PostgreSQL storage"})
        r_def = c.post("/retrieve", json={"query_id": "q1", "session_id": "s", "assistant_id": "a",
                                          "query": "FastAPI backend", "method": "hybrid", "use_cache": False}).json()
        r_ovr = c.post("/retrieve", json={"query_id": "q2", "session_id": "s", "assistant_id": "a",
                                          "query": "FastAPI backend", "method": "hybrid", "use_cache": False,
                                          "rrf_weights": {"dense": 0.1, "sparse": 5.0}}).json()
        # Score reflects the heavier sparse weight override on the same top item
        assert r_ovr["results"][0]["message_id"] == "m1"
        assert r_ovr["results"][0]["score"] > r_def["results"][0]["score"]


# ---------------------------------------------------------------- vector cache disabled
def test_vector_cache_can_be_disabled(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, query_embed_cache=0))) as c:
        app = c.app.state.c
        assert app.vec_cache is None
        c.post("/sessions", json={"session_id": "s"})
        c.post("/sessions/s/messages?wait=true", json={"message_id": "m0", "speaker": "u", "content": "FastAPI backend"})
        q = {"query_id": "q", "session_id": "s", "assistant_id": "a", "query": "FastAPI", "method": "hybrid", "use_cache": False}
        r1 = c.post("/retrieve", json=q).json()
        r2 = c.post("/retrieve", json=q).json()
        assert r1["latency"]["encoded_texts"] == 1
        assert r2["latency"]["encoded_texts"] == 1


# ---------------------------------------------------------------- WS_MAX_MESSAGE_BYTES
def test_websocket_rejects_oversized_message(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, ws_max_message_bytes=128))) as c:
        c.post("/sessions", json={"session_id": "s"})
        with c.websocket_connect("/ws/sessions/s") as ws:
            huge = json.dumps({"message_id": "big", "speaker": "u", "content": "x" * 300})
            ws.send_text(huge)
            err = ws.receive_json()
            assert err["event"] == "error" and err["detail"] == "message too large"
            ok_msg = json.dumps({"message_id": "ok", "speaker": "u", "content": "hi"})
            ws.send_text(ok_msg)
            ack = ws.receive_json()
            assert ack["event"] == "received" and ack["message_id"] == "ok"


# ---------------------------------------------------------------- RETRY_FAILED_ON_START
def test_retry_failed_on_start_flag(tmp_path):
    db_path = str(tmp_path / "retry.sqlite3")
    sql = SQLiteStore(db_path)
    sql.create_session("s", {})
    sql.add_message("s", "f1", "u", "failed turn to retry", "2026-01-01T10:00:00Z", {})
    sql.set_status("s", "f1", "failed", error="boom")
    sql.close()

    # Default (False): failed message stays failed on restart
    s_false = make_settings(tmp_path, retry_failed_on_start=False)
    s_false.sqlite_path = db_path
    with TestClient(create_app(s_false)) as c:
        m = c.app.state.c.sql.get_message("s", "f1")
        assert m["status"] == "failed"

    # True: failed message is re-enqueued and indexed on restart
    s_true = make_settings(tmp_path, retry_failed_on_start=True)
    s_true.sqlite_path = db_path
    with TestClient(create_app(s_true)) as c:
        import time
        app = c.app.state.c
        for _ in range(100):
            m = app.sql.get_message("s", "f1")
            if m["status"] == "indexed":
                break
            time.sleep(0.02)
        assert m["status"] == "indexed"
