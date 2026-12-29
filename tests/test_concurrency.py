import asyncio
import httpx
from fastapi import FastAPI
from app.main import create_app
from tests.conftest import make_settings


async def test_parallel_assistants_and_session_isolation(tmp_path, sample):
    # overload_policy="off": this tests parallel-assistant session isolation, not overload shedding
    # (20 simultaneous cold bge hybrid encodes legitimately trigger 503 under default shedding).
    app = create_app(make_settings(tmp_path, overload_policy="off"))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            for sid in ("S1", "S2"):
                await c.post("/sessions", json={"session_id": sid})
            for m in sample["messages"]:
                await c.post("/sessions/S1/messages", json=m)
            await c.post("/sessions/S2/messages?wait=true", json={"message_id": "secret", "speaker": "x", "content": "SECRET framework Django vector Qdrant"})
            # wait for S1 to finish indexing via status endpoint
            for _ in range(200):
                st = (await c.get("/sessions/S1/status")).json()
                if st["pending_tasks"] == 0:
                    break
                await asyncio.sleep(0.02)
            assert st["indexed"] == len(sample["messages"])
            qs = [("A", "Which backend framework did we choose?"), ("B", "What vector database are we using?")] * 10
            reqs = [c.post("/retrieve", json={"query_id": f"q{i}", "session_id": "S1", "assistant_id": a, "query": q,
                                              "top_k": 5, "use_cache": False}) for i, (a, q) in enumerate(qs)]
            res = [r.json() for r in await asyncio.gather(*reqs)]
            assert [r["query_id"] for r in res] == [f"q{i}" for i in range(20)]
            assert [r["assistant_id"] for r in res] == [a for a, _ in qs]
            assert all(x["message_id"] != "secret" for r in res for x in r["results"])      # no cross-session leak
            assert {x["message_id"] for x in res[0]["results"]} & {"m05", "m06"}
            assert {x["message_id"] for x in res[1]["results"]} & {"m09", "m10"}
