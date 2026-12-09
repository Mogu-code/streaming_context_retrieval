def req(sid, q, method="hybrid", k=5, **kw):
    return {"query_id": "q", "session_id": sid, "assistant_id": "A", "query": q, "top_k": k, "method": method, **kw}


def test_all_methods_return_sources(loaded):
    c, s = loaded
    for m in ("dense", "sparse", "hybrid", "recent"):
        r = c.post("/retrieve", json=req(s["session_id"], "Which backend framework did we choose?", m)).json()
        assert r["method"] == m and r["results"], m
        assert all(x["message_id"].startswith("m") for x in r["results"])
    r = c.post("/retrieve", json=req(s["session_id"], "Which backend framework did we choose?", "hybrid", 3)).json()
    ids = [x["message_id"] for x in r["results"]]
    assert "m06" in ids or "m05" in ids


def test_recent_baseline_misses_early_info_but_hybrid_finds_it(loaded):
    c, s = loaded
    q = "Which backend framework did we choose?"
    recent = {x["message_id"] for x in c.post("/retrieve", json=req(s["session_id"], q, "recent", 5)).json()["results"]}
    hybrid = {x["message_id"] for x in c.post("/retrieve", json=req(s["session_id"], q, "hybrid", 5)).json()["results"]}
    assert not recent & {"m05", "m06"}
    assert hybrid & {"m05", "m06"}


def test_filters_unknown_session_and_validation(loaded):
    c, s = loaded
    r = c.post("/retrieve", json=req(s["session_id"], "framework", "hybrid", 10, filters={"speaker": "bob"})).json()
    assert r["results"] and all(x["speaker"] == "bob" for x in r["results"])
    assert c.post("/retrieve", json=req("missing", "x")).status_code == 404
    assert c.post("/retrieve", json=req(s["session_id"], "x", "hybrid", 0)).status_code == 422
    assert c.post("/retrieve", json=req(s["session_id"], "punctuation !!! (\"quotes\") AND OR NOT *")).status_code == 200


def test_cache_hit_and_invalidation_on_new_message(loaded):
    c, s = loaded
    sid = s["session_id"]
    a = c.post("/retrieve", json=req(sid, "vector storage")).json()
    b = c.post("/retrieve", json=req(sid, "vector storage")).json()
    assert a["cache_hit"] is False and b["cache_hit"] is True
    c.post(f"/sessions/{sid}/messages?wait=true", json={"message_id": "new", "speaker": "u", "content": "vector storage is now Qdrant server"})
    d = c.post("/retrieve", json=req(sid, "vector storage")).json()
    assert d["cache_hit"] is False and "new" in {x["message_id"] for x in d["results"]}


def test_health_and_metrics(loaded):
    c, s = loaded
    c.post("/retrieve", json=req(s["session_id"], "framework"))
    assert c.get("/health").json()["status"] == "ok"
    m = c.get("/metrics").json()
    assert m["counters"]["retrievals"] >= 1 and "retrieval.hybrid" in m["latency_ms"] and "index_lag_ms" in m["latency_ms"]
