"""Open-loop load test (in-process ASGI; smoke / relative comparisons only).

Requests are scheduled on a fixed clock (rate = --rps) regardless of whether earlier ones finished, and latency is measured from
the SCHEDULED send time, so a slow server cannot hide delay (coordinated omission). Optional concurrent writer (--write-rps) adds
new turns to the same sessions while queries run, reporting index lag and read-your-writes. Several assistants x sessions.
For publishable numbers run k6/wrk2 against a real `uvicorn` process on the target machine: in-process load shares one CPU/event loop
with the server.

  python evaluation/scripts/load_test.py --rps 50 --seconds 10 --write-rps 5 --method ladder
"""
from __future__ import annotations
import argparse, asyncio, json, pathlib, sys, time

import httpx
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


async def main(a):
    s = Settings(); s.qdrant_path = s.sqlite_path = ":memory:"
    app = create_app(s)
    data = json.loads(pathlib.Path(a.dataset).read_text())
    qs = data["queries"]
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=60) as cl:
            sessions = [f"load{i}" for i in range(a.sessions)]
            for sid in sessions:
                await cl.post("/sessions", json={"session_id": sid})
                for m in data["messages"]:
                    await cl.post(f"/sessions/{sid}/messages", json={k: m[k] for k in ("message_id", "speaker", "content", "timestamp")})
            while sum([(await cl.get(f"/sessions/{sid}/status")).json()["pending_tasks"] for sid in sessions]):
                await asyncio.sleep(0.05)
            lat, errs, degraded, bad = [], 0, 0, 0
            n = int(a.rps * a.seconds); t0 = time.perf_counter()

            async def one(i, target):
                nonlocal errs, degraded, bad
                sid, q = sessions[i % len(sessions)], qs[i % len(qs)]
                try:
                    r = await cl.post("/retrieve", json={"query_id": f"l{i}", "session_id": sid, "assistant_id": f"A{i % a.assistants}",
                                                         "query": q["query"], "top_k": 5, "method": a.method, "use_cache": False})
                    j = r.json()
                    if r.status_code != 200 or j["session_id"] != sid or j["query_id"] != f"l{i}": bad += 1
                    degraded += bool(j.get("degraded"))
                except Exception:
                    errs += 1
                lat.append((time.perf_counter() - (t0 + target)) * 1000)      # from SCHEDULED time

            async def writer():
                for k in range(int(a.write_rps * a.seconds)):
                    await asyncio.sleep(max(0, t0 + k / a.write_rps - time.perf_counter()))
                    await cl.post(f"/sessions/{sessions[k % len(sessions)]}/messages",
                                  json={"message_id": f"w{k}", "speaker": "u", "content": f"Live note {k}: budget code zeta{k}."})

            tasks = []
            wt = asyncio.create_task(writer()) if a.write_rps else None
            for i in range(n):
                target = i / a.rps
                await asyncio.sleep(max(0, t0 + target - time.perf_counter()))
                tasks.append(asyncio.create_task(one(i, target)))
            await asyncio.gather(*tasks)
            if wt: await wt
            wall = time.perf_counter() - t0
            m = (await cl.get("/metrics")).json()
    L = np.array(lat)
    out = {"method": a.method, "rps_offered": a.rps, "seconds": a.seconds, "requests": n, "achieved_rps": n / wall, "sessions": a.sessions,
           "assistants": a.assistants, "write_rps": a.write_rps, "errors": errs, "mismatched_ids_or_sessions": bad, "degraded": degraded,
           "latency_ms": {"p50": float(np.percentile(L, 50)), "p95": float(np.percentile(L, 95)), "p99": float(np.percentile(L, 99)), "max": float(L.max())},
           "index_lag_ms": m["latency_ms"].get("index_lag_ms")}
    print(json.dumps(out, indent=1))
    if a.out: pathlib.Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default=str(ROOT / "evaluation/datasets/synthetic_smoke.json"))
    ap.add_argument("--rps", type=float, default=50); ap.add_argument("--seconds", type=float, default=10); ap.add_argument("--write-rps", type=float, default=0)
    ap.add_argument("--sessions", type=int, default=2); ap.add_argument("--assistants", type=int, default=4); ap.add_argument("--method", default="hybrid"); ap.add_argument("--out")
    asyncio.run(main(ap.parse_args()))
