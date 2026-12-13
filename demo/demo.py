"""End-to-end demo against a live FastAPI server.

  python demo/demo.py            # spawns its own server on a temp data dir, runs the demo, shuts it down
  python demo/demo.py --url http://localhost:8000   # use an already running server
"""
from __future__ import annotations
import argparse, asyncio, json, os, pathlib, subprocess, sys, tempfile, time

import httpx

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "demo" / "sample_conversation.json").read_text())
METHODS = ["recent", "sparse", "dense", "hybrid"]


def rq(sid, q, method="hybrid", k=3, assistant="demo", qid="q", **kw):
    return {"query_id": qid, "session_id": sid, "assistant_id": assistant, "query": q, "top_k": k, "method": method, "use_cache": False, **kw}


async def main(base: str):
    sid = DATA["session_id"] + f"_{int(time.time())}"
    async with httpx.AsyncClient(base_url=base, timeout=60) as c:
        print("== health:", (await c.get("/health")).json())
        await c.post("/sessions", json={"session_id": sid})
        print(f"== session {sid} created; ingesting {len(DATA['messages'])} messages incrementally")
        for m in DATA["messages"]:
            await c.post(f"/sessions/{sid}/messages", json=m)
        while (st := (await c.get(f"/sessions/{sid}/status")).json())["pending_tasks"]:
            await asyncio.sleep(0.02)
        print("== status:", st)

        print("\n== Q1/Q2: early information (top_k=3). Hit = a ground-truth message was returned\n")
        for q in DATA["queries"][:2]:
            print(f'Q: {q["query"]}   (truth: {q["relevant_message_ids"]})')
            for method in METHODS:
                r = (await c.post("/retrieve", json=rq(sid, q["query"], method))).json()
                ids = [x["message_id"] for x in r["results"]]
                hit = "HIT " if set(ids) & set(q["relevant_message_ids"]) else "miss"
                print(f'  {method:7s} {hit} {r["latency"]["total_ms"]:6.1f} ms  {ids}')
            r = (await c.post("/retrieve", json=rq(sid, q["query"]))).json()
            for x in r["results"][:2]:
                print(f'     -> [{x["message_id"]}] {x["speaker"]}: {x["content"]}')
            print()

        q6 = next(q for q in DATA["queries"] if q["query_id"] == "q06")
        print("== Sequential/multi-turn question depending on several earlier turns")
        body = rq(sid, q6["query"], k=6, contextualize=True)
        r = (await c.post("/rag/query", json=body)).json()
        print(f'Q: {q6["query"]}\nprovider={r["provider"]}  note={r["note"]}')
        print(f'context tokens {r["context"]["tokens_used"]}/{r["context"]["token_budget"]}, sources={r["context"]["source_message_ids"]}')
        print(f'retrieval {r["retrieval_latency_ms"]:.1f} ms | aggregation {r["aggregation_ms"]:.1f} ms | generation {r["generation_ms"]:.1f} ms | end-to-end {r["end_to_end_ms"]:.1f} ms')
        print(r["answer"])

        print("\n== Supersession (explicit labels): 'What is the default chunking strategy now?' (m38 replaced m17)")
        for v in ("include", "prefer_current", "current_only"):
            r = (await c.post("/retrieve", json=rq(sid, "What is the default chunking strategy now?", "hybrid", 3, validity=v))).json()
            print(f'  validity={v:14s} -> {[(x["message_id"] + ("*" if x["superseded"] else "")) for x in r["results"]]}   (* = superseded)')
        r = (await c.post("/rag/query", json={**rq(sid, "What is the default chunking strategy now?", k=3), "chat_mode": "auto"})).json()
        print(f'  router chat_mode=auto -> route={r["route"]} ({len(r["context"]["items"])} items, watermark={r["context"]["watermark"]})')

        print("\n== Parallel assistants on the same session (concurrent)")
        asks = [("assistant_A", "Which backend framework did we choose?"), ("assistant_B", "How do we combine dense and sparse results?"),
                ("assistant_C", "What is the default chunking strategy now?")]
        t0 = time.perf_counter()
        res = await asyncio.gather(*[c.post("/retrieve", json=rq(sid, q, k=2, assistant=a, qid=f"par_{i}")) for i, (a, q) in enumerate(asks)])
        wall = (time.perf_counter() - t0) * 1000
        for (a, q), rr in zip(asks, res):
            j = rr.json()
            print(f'  {j["assistant_id"]} {j["query_id"]} -> {[x["message_id"] for x in j["results"]]}  ({j["latency"]["total_ms"]:.1f} ms)  "{q}"')
        print(f"  wall time for all {len(asks)} concurrent requests: {wall:.1f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--url"); a = ap.parse_args()
    if a.url:
        asyncio.run(main(a.url)); sys.exit()
    tmp = tempfile.mkdtemp(prefix="scr_demo_")
    env = {**os.environ, "QDRANT_PATH": f"{tmp}/qdrant", "SQLITE_PATH": f"{tmp}/db.sqlite3", "DATA_DIR": tmp}
    port = 8765
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port), "--log-level", "warning"], cwd=ROOT, env=env)
    try:
        for _ in range(100):
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200: break
            except httpx.TransportError: time.sleep(0.2)
        asyncio.run(main(f"http://127.0.0.1:{port}"))
    finally:
        p.terminate(); p.wait()
