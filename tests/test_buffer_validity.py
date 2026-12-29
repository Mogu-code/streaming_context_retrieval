"""v0.2 features: read-your-writes buffer, watermark, supersession, tombstones, ladder, router."""
import time
from fastapi.testclient import TestClient
from app.main import create_app
from tests.conftest import make_settings


def R(sid, q, method="hybrid", k=5, **kw):
    return {"query_id": "q", "session_id": sid, "assistant_id": "A", "query": q, "top_k": k, "method": method, "use_cache": False, **kw}


def seed(c, sid="s"):
    c.post("/sessions", json={"session_id": sid})
    for i, t in enumerate(["We use FastAPI for the backend.", "Qdrant stores the vectors.", "Lunch is at noon."]):
        assert c.post(f"/sessions/{sid}/messages?wait=true", json={"message_id": f"m{i}", "speaker": "u", "content": t}).json()["status"] == "indexed"


def add_pending(c, sid, mid, text, **kw):
    """Persist WITHOUT enqueueing: deterministic 'stored but not yet indexed' state."""
    return c.app.state.c.sql.add_message(sid, mid, "u", text, "2026-01-01T00:00:00+00:00", {}, **kw)


def test_buffer_makes_just_written_turn_findable(client):
    seed(client)
    add_pending(client, "s", "new", "The deployment password rotates every Tuesday.")
    for m in ("sparse", "dense", "hybrid", "ladder"):
        on = client.post("/retrieve", json=R("s", "When does the deployment password rotate?", m, use_buffer=True)).json()
        off = client.post("/retrieve", json=R("s", "When does the deployment password rotate?", m, use_buffer=False)).json()
        assert "new" in [x["message_id"] for x in on["results"]], m
        assert next(x for x in on["results"] if x["message_id"] == "new")["in_buffer"] is True
        assert "new" not in [x["message_id"] for x in off["results"]], m
        assert on["pending_unindexed"] == 1


def test_watermark_handles_out_of_order_completion(client):
    client.post("/sessions", json={"session_id": "w"})
    for i in (1, 2, 3):
        add_pending(client, "w", f"x{i}", f"msg {i}")
    sql = client.app.state.c.sql
    sql.set_status("w", "x1", "indexed"); sql.set_status("w", "x3", "indexed")      # 3 finished before 2
    assert sql.watermark("w") == (1, 3)
    sql.set_status("w", "x2", "indexed")
    assert sql.watermark("w") == (3, 3)
    st = client.get("/sessions/w/status").json()
    assert st["watermark"] == 3 and st["head_seq"] == 3


def test_supersession_modes_and_validation(client):
    client.post("/sessions", json={"session_id": "f"})
    client.post("/sessions/f/messages?wait=true", json={"message_id": "a", "speaker": "u", "content": "My flight is on Monday morning."})
    r = client.post("/sessions/f/messages?wait=true", json={"message_id": "b", "speaker": "u", "supersedes": ["a"],
                                                            "content": "The airline moved my flight to Wednesday."}).json()
    assert client.post("/sessions/f/messages", json={"speaker": "u", "content": "x", "supersedes": ["nope"]}).status_code == 422
    q = "When is my flight?"
    inc = [x["message_id"] for x in client.post("/retrieve", json=R("f", q, validity="include")).json()["results"]]
    pref = client.post("/retrieve", json=R("f", q, validity="prefer_current")).json()["results"]
    cur = [x["message_id"] for x in client.post("/retrieve", json=R("f", q, validity="current_only")).json()["results"]]
    assert set(inc) == {"a", "b"} and cur == ["b"]
    assert [x["message_id"] for x in pref] == ["b", "a"] and pref[1]["superseded"] and pref[1]["superseded_by"] == "b"


def test_delete_removes_from_every_index_and_buffer(client):
    seed(client)
    add_pending(client, "s", "pend", "Secret token is zebra42.")
    qd = client.app.state.c.qd
    before = qd.count("s")
    assert client.delete("/sessions/s/messages/m1").json()["status"] == "deleted"
    assert qd.count("s") == before - 1
    for m in ("sparse", "dense", "hybrid", "recent"):
        ids = [x["message_id"] for x in client.post("/retrieve", json=R("s", "Qdrant stores the vectors", m)).json()["results"]]
        assert "m1" not in ids, m
    assert client.delete("/sessions/s/messages/pend").status_code == 200
    ids = [x["message_id"] for x in client.post("/retrieve", json=R("s", "secret token zebra42", "hybrid")).json()["results"]]
    assert "pend" not in ids
    assert client.delete("/sessions/s/messages/ghost").status_code == 404
    assert client.get("/sessions/s/status").json()["deleted"] == 2


def test_delete_cleans_merged_chunks_that_contained_the_text(tmp_path):
    s = make_settings(tmp_path, chunk_strategy="merged", chunk_merge_window=3)
    with TestClient(create_app(s)) as c:
        c.post("/sessions", json={"session_id": "s"})
        for i, t in enumerate(["alpha PRIVATE-DATA here", "beta topic", "gamma topic", "delta topic"]):
            c.post("/sessions/s/messages?wait=true", json={"message_id": f"m{i}", "speaker": "u", "content": t})
        d = c.delete("/sessions/s/messages/m0").json()
        assert d["chunks_removed"] >= 2                       # m0's own chunk + the merged chunks of m1/m2 that contained it
        for _ in range(100):
            if c.get("/sessions/s/status").json()["pending_tasks"] == 0:
                break
            time.sleep(0.02)
        sql = c.app.state.c.sql
        assert not any("PRIVATE-DATA" in ch["content"] for ch in sql.get_chunks("s", ["m1#m3", "m2#m3", "m3#m3"]).values())
        assert "m1#m3" in sql.get_chunks("s", ["m1#m3"])      # neighbour re-chunked without the deleted text


def test_ladder_degrades_to_sparse_when_encoder_misses_deadline(client):
    seed(client)
    emb = client.app.state.c.embedder
    orig = emb.embed
    try:
        full = client.post("/retrieve", json=R("s", "Which backend do we use?", "ladder", deadline_ms=5000)).json()
        assert full["degraded"] is False and "T1" in full["stages"]
        hyb = client.post("/retrieve", json=R("s", "Which backend do we use?", "hybrid")).json()
        assert [x["message_id"] for x in full["results"]] == [x["message_id"] for x in hyb["results"]]
        emb.embed = lambda t: (time.sleep(0.4), orig(t))[1]
        # a query NOT seen before: the vector cache would (correctly) skip the slow encoder for a repeated one
        slow = client.post("/retrieve", json=R("s", "Remind me which backend we picked", "ladder", deadline_ms=60)).json()
        assert slow["degraded"] is True and "T1" not in slow["stages"] and slow["results"]
        assert slow["latency"]["total_ms"] < 300                # returned long before the 400 ms encoder finished
    finally:
        emb.embed = orig


def test_router_full_chat_vs_retrieval(tmp_path):
    body = lambda sid: {"query_id": "r", "session_id": sid, "assistant_id": "A", "query": "Which backend?", "chat_mode": "auto"}
    with TestClient(create_app(make_settings(tmp_path))) as c:
        seed(c)
        r = c.post("/rag/query", json=body("s")).json()
        assert r["route"] == "full_chat" and len(r["context"]["items"]) == 3 and r["retrieval_latency_ms"] == 0
    s = make_settings(tmp_path, model_context_tokens=2510, prompt_reserve_tokens=2500)     # ~8-token budget -> must retrieve
    with TestClient(create_app(s)) as c:
        seed(c)
        assert c.post("/rag/query", json=body("s")).json()["route"] == "retrieval"

def test_current_only_excludes_merged_chunk_containing_superseded_message(tmp_path):
    s = make_settings(
        tmp_path,
        chunk_strategy="merged",
        chunk_merge_window=3,
    )

    with TestClient(create_app(s)) as c:
        c.post("/sessions", json={"session_id": "flight"})

        c.post(
            "/sessions/flight/messages?wait=true",
            json={
                "message_id": "flight_old",
                "speaker": "u",
                "content": "My flight is on Monday morning.",
            },
        )

        c.post(
            "/sessions/flight/messages?wait=true",
            json={
                "message_id": "flight_new",
                "speaker": "u",
                "supersedes": ["flight_old"],
                "content": "Actually, my flight was moved to Wednesday.",
            },
        )

        # The newer message anchors a merged chunk containing both messages.
        sql = c.app.state.c.sql
        chunk = sql.get_chunks("flight", ["flight_new#m3"])

        assert "flight_new#m3" in chunk
        assert chunk["flight_new#m3"]["message_id"] == "flight_new"
        assert chunk["flight_new#m3"]["contains_superseded"] is True

        # The older message's own chunk is superseded too.
        assert chunk["flight_new#m3"]["superseded_by"] is None

        # current_only must exclude the merged chunk despite its current anchor.
        response = c.post(
            "/retrieve",
            json=R(
                "flight",
                "When is my flight?",
                validity="current_only",
                use_cache=False,
            ),
        )

        assert response.status_code == 200

        results = response.json()["results"]

        assert all(
            item["message_id"] != "flight_new"
            for item in results
        )
