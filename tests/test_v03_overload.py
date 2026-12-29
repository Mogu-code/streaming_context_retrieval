"""v0.3 overload control: deadline from arrival, bounded/deadline-aware encoder admission, expiry, priority, cache bypass."""
import asyncio
import threading
import time

import pytest

from app.core.overload import EncoderService, Expired, Overloaded, PriorityGate
from app.ingestion.embedder import make_embedder
from app.schemas.retrieval import RetrievalRequest
from tests.conftest import make_settings
from app.main import create_app
from fastapi.testclient import TestClient


def run(coro):
    return asyncio.run(coro)


def sim(ms=40, cores=1):
    from app.ingestion.embedder import SimulatedEncoder
    return SimulatedEncoder(384, ms, cores)


def test_admission_sheds_by_expected_delay_not_headcount():
    """A burst of CHEAP work is never shed (v0.3 first draft shed 20 simultaneous hash-embedder queries)."""
    async def go():
        svc = EncoderService(make_embedder("hash", 384), 1, 1024, "shed", None, 200)
        res = await asyncio.gather(*[svc.run_query(lambda: 1) for _ in range(200)], return_exceptions=True)
        return res, svc
    res, svc = run(go())
    assert all(r == 1 for r in res) and svc.shed == 0


def test_slow_encoder_is_shed_and_wait_stays_bounded():
    async def go():
        e = sim(40)
        svc = EncoderService(e, 1, 64, "shed", None, max_wait_ms=100)
        await svc.run_query(e.embed, ["warm"])                       # teaches the EWMA (~40 ms)
        t0 = time.perf_counter()
        res = await asyncio.gather(*[svc.run_query(e.embed, ["q"]) for _ in range(40)], return_exceptions=True)
        return res, svc, time.perf_counter() - t0
    res, svc, wall = run(go())
    shed = [r for r in res if isinstance(r, Overloaded)]
    ok = [r for r in res if not isinstance(r, Exception)]
    assert shed and ok and svc.shed == len(shed)
    assert len(ok) <= 6                                              # ~100ms/40ms queue + running: NOT all 40
    assert wall < 0.6                                                # bounded; unbounded would be 40*40ms = 1.6 s


def test_queued_work_whose_deadline_passed_is_not_executed():
    async def go():
        e = sim(80)
        svc = EncoderService(e, 1, 64, "off", None)                  # no admission: isolate the expiry mechanism
        svc.policy = "shed"; svc.max_wait_s = 10                     # admit everything, but honour deadlines
        calls = []
        first = asyncio.ensure_future(svc.run_query(lambda: calls.append("A") or e.embed(["a"])))
        await asyncio.sleep(0.01)
        late = asyncio.ensure_future(svc.run_query(lambda: calls.append("B"), deadline=time.perf_counter() + 0.02))
        r = await asyncio.gather(first, late, return_exceptions=True)
        return r, calls
    r, calls = run(go())
    assert isinstance(r[1], Expired) and calls == ["A"]              # B waited past its deadline and was never run


def test_deadline_aware_admission_refuses_work_that_cannot_finish_in_time():
    async def go():
        e = sim(50)
        svc = EncoderService(e, 1, 64, "shed", None, max_wait_ms=1000)
        await svc.run_query(e.embed, ["warm"])
        bg = [asyncio.ensure_future(svc.run_query(e.embed, ["x"])) for _ in range(5)]   # ~250 ms of work queued
        await asyncio.sleep(0.01)
        with pytest.raises(Overloaded) as ei:
            await svc.run_query(e.embed, ["y"], deadline=time.perf_counter() + 0.1)    # would finish ~250 ms from now
        await asyncio.gather(*bg)
        return ei.value.reason
    assert run(go()) == "would_miss_deadline"


def test_priority_gate_ingest_yields_to_waiting_queries():
    g, order = PriorityGate(1), []
    g.acquire(high=True)                                            # a query holds the only slot
    def ingest():
        g.acquire(high=False); order.append("ingest"); g.release()
    def query():
        g.acquire(high=True); order.append("query"); g.release()
    ti = threading.Thread(target=ingest); ti.start(); time.sleep(0.05)   # ingest is waiting first
    tq = threading.Thread(target=query); tq.start(); time.sleep(0.05)    # then a query arrives
    g.release(); ti.join(2); tq.join(2)
    assert order == ["query", "ingest"]                              # the later query overtook the earlier ingest


def test_legacy_policy_off_never_sheds():
    async def go():
        e = sim(20)
        svc = EncoderService(e, 1, 1, "off", None)
        res = await asyncio.gather(*[svc.run_query(e.embed, ["q"]) for _ in range(10)], return_exceptions=True)
        return res
    assert not any(isinstance(r, Exception) for r in run(go()))


# ---------------------------------------------------------------- end-to-end through the retriever
def mk(tmp_path, **kw):
    kw = {"embedder": "sim", "sim_encode_ms": 60.0, "encoder_max_wait_ms": 100.0, **kw}
    return TestClient(create_app(make_settings(tmp_path, **kw)))


def seed(c, sid="s"):
    c.post("/sessions", json={"session_id": sid})
    for i, t in enumerate(["We use FastAPI for the backend.", "Qdrant stores the vectors.", "Lunch is at noon."]):
        c.post(f"/sessions/{sid}/messages?wait=true", json={"message_id": f"m{i}", "speaker": "u", "content": t})


def test_deadline_counts_from_arrival_not_from_handler_entry(tmp_path):
    with mk(tmp_path) as c:
        seed(c)
        r = c.app.state.c.retriever
        req = RetrievalRequest(query_id="q", session_id="s", assistant_id="a", query="which backend framework", method="ladder", deadline_ms=250, use_cache=False)
        # the request ARRIVED 400 ms ago (it queued before reaching the handler): the budget is already spent
        res = run(r.retrieve(req, t_arrival=time.perf_counter() - 0.4))
        assert res.degraded and "T1" not in res.stages and res.results             # lexical-only answer, immediately
        assert res.latency.queue_wait_ms >= 390 and res.latency.total_ms < 100
        # control: same request arriving now gets the dense stage
        fresh = run(r.retrieve(req, t_arrival=time.perf_counter()))
        assert not fresh.degraded and "T1" in fresh.stages


def test_saturated_encoder_503_for_hybrid_degrade_for_ladder(tmp_path):
    with mk(tmp_path) as c:
        seed(c)
        app = c.app.state.c
        async def go():
            def req(m, i):
                return RetrievalRequest(query_id=f"q{i}", session_id="s", assistant_id="a", query=f"backend question number {i}", method=m, use_cache=False)
            await app.retriever.retrieve(req("hybrid", 999))            # learn the EWMA
            hyb = await asyncio.gather(*[app.retriever.retrieve(req("hybrid", i)) for i in range(30)], return_exceptions=True)
            lad = await asyncio.gather(*[app.retriever.retrieve(req("ladder", i)) for i in range(30)], return_exceptions=True)
            return hyb, lad
        hyb, lad = run(go())
        assert any(isinstance(x, Overloaded) for x in hyb) and any(not isinstance(x, Exception) for x in hyb)
        assert not any(isinstance(x, Exception) for x in lad)                 # ladder never raises: it degrades
        assert any(x.degraded and x.shed_reason for x in lad) and all(x.results for x in lad)


def test_http_503_has_retry_after(tmp_path):
    with mk(tmp_path, sim_encode_ms=300.0, encoder_max_wait_ms=50.0) as c:
        seed(c)
        codes, hdr = [], {}
        def hit(i):
            r = c.post("/retrieve", json={"query_id": f"q{i}", "session_id": "s", "assistant_id": "a", "query": f"unique backend query {i}", "method": "hybrid", "use_cache": False})
            codes.append(r.status_code)
            if r.status_code == 503:
                hdr.update(r.headers); hdr["body"] = r.json()
        ts = [threading.Thread(target=hit, args=(i,)) for i in range(12)]
        [t.start() for t in ts]; [t.join(30) for t in ts]
        assert 503 in codes and 200 in codes
        assert "retry-after" in hdr and hdr["body"]["detail"] == "overloaded"
        assert c.get("/metrics").json()["counters"]["http_503_overloaded"] >= 1


def test_cached_query_bypasses_encoder_even_when_saturated(tmp_path):
    with mk(tmp_path) as c:
        seed(c)
        app = c.app.state.c
        q = {"query_id": "q", "session_id": "s", "assistant_id": "a", "query": "which backend do we use", "method": "hybrid", "use_cache": False}
        assert c.post("/retrieve", json=q).status_code == 200            # warms the vector cache (encoder called once)
        calls = app.embedder.calls
        app.encoder.admitted = 10_000                                     # simulate total saturation
        r = c.post("/retrieve", json=q)
        assert r.status_code == 200 and app.embedder.calls == calls       # served from cache: no encode, not shed
        assert r.json()["latency"]["encoded_texts"] == 0 if "encoded_texts" in r.json()["latency"] else True
        app.encoder.admitted = 0


def test_ingest_embedding_goes_through_the_priority_gate(tmp_path):
    with mk(tmp_path, sim_encode_ms=5.0) as c:
        seed(c)
        assert c.app.state.c.encoder.gate.busy == 0                       # gate released after every ingest encode
        assert c.get("/sessions/s/status").json()["indexed"] == 3
