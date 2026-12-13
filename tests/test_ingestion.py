from tests.conftest import make_settings
from app.main import create_app
from fastapi.testclient import TestClient


def test_session_and_idempotent_ingest(client):
    client.post("/sessions", json={"session_id": "s1"})
    body = {"message_id": "a", "speaker": "u", "content": "We use FastAPI."}
    r1 = client.post("/sessions/s1/messages?wait=true", json=body).json()
    r2 = client.post("/sessions/s1/messages?wait=true", json=body).json()
    assert r1["status"] == "indexed" and r1["duplicate"] is False and r2["duplicate"] is True
    assert client.app.state.c.qd.count("s1") == 1               # no duplicate vectors on retry
    st = client.get("/sessions/s1/status").json()
    assert st["message_count"] == 1 and st["indexed"] == 1 and st["pending_tasks"] == 0


def test_conflicting_message_id_rejected(client):
    client.post("/sessions", json={"session_id": "s1"})
    client.post("/sessions/s1/messages", json={"message_id": "a", "speaker": "u", "content": "one"})
    r = client.post("/sessions/s1/messages", json={"message_id": "a", "speaker": "u", "content": "two"})
    assert r.status_code == 409


def test_validation_and_unknown_session(client):
    assert client.post("/sessions/nope/messages", json={"speaker": "u", "content": "x"}).status_code == 404
    client.post("/sessions", json={"session_id": "s1"})
    assert client.post("/sessions/s1/messages", json={"speaker": "u", "content": "   "}).status_code == 422
    assert client.get("/sessions/nope/status").status_code == 404


def test_websocket_ingestion_streams_status(client):
    client.post("/sessions", json={"session_id": "ws1"})
    with client.websocket_connect("/ws/sessions/ws1") as ws:
        ws.send_json({"message_id": "w1", "speaker": "u", "content": "Qdrant stores vectors."})
        events = {ws.receive_json()["event"], ws.receive_json()["event"]}
        assert events == {"received", "indexed"}
        ws.send_json({"speaker": "u", "content": ""})
        assert ws.receive_json()["event"] == "error"


def test_merged_chunking_and_long_message_split(tmp_path):
    s = make_settings(tmp_path, chunk_strategy="merged", chunk_merge_window=3)
    with TestClient(create_app(s)) as c:
        c.post("/sessions", json={"session_id": "s"})
        for i, t in enumerate(["alpha topic", "beta topic", "what about that?"]):
            c.post("/sessions/s/messages?wait=true", json={"message_id": f"m{i}", "speaker": "u", "content": t})
        ch = c.app.state.c.sql.get_chunks("s", ["m2#m3"])["m2#m3"]
        assert "alpha topic" in ch["content"] and "what about that?" in ch["content"]
    from app.ingestion.chunker import chunk_message
    long = {"message_id": "x", "seq": 1, "speaker": "u", "content": ("Sentence one is here. " * 100)}
    assert len(chunk_message(long, [], "message", 200, 3)) > 1


def test_failed_indexing_keeps_message_and_retries(tmp_path):
    s = make_settings(tmp_path, max_retries=2)
    app = create_app(s)
    emb = app.state.c.worker.p.emb          # embedders are process-wide singletons: always restore
    orig = emb.embed
    try:
        with TestClient(app) as c:
            calls = {"n": 0}
            def flaky(texts):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("boom")
                return orig(texts)
            emb.embed = flaky
            c.post("/sessions", json={"session_id": "s"})
            r = c.post("/sessions/s/messages?wait=true", json={"message_id": "a", "speaker": "u", "content": "hello retry"})
            assert r.json()["status"] == "indexed" and calls["n"] == 2
            emb.embed = lambda t: (_ for _ in ()).throw(RuntimeError("always"))
            r = c.post("/sessions/s/messages?wait=true", json={"message_id": "b", "speaker": "u", "content": "will fail"})
            assert r.json()["status"] == "failed"
            assert app.state.c.sql.get_message("s", "b")["content"] == "will fail"   # raw message never lost
    finally:
        emb.embed = orig
