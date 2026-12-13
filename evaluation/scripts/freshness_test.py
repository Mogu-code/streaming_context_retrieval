"""Read-your-writes experiment: is a turn findable the moment it is stored?

For each trial: store a new fact (persisted + queued), then IMMEDIATELY query for it with the buffer on and off, before indexing
can have finished. --encode-delay-ms emulates a slow/busy indexing path so the turn is guaranteed to be pending (use 0 to see the
natural window). --mode keyword: query shares words with the fact (buffer keyword path); --mode paraphrase: query shares none
(only the dense buffer path can find it; meaningless with EMBEDDER=hash, run with EMBEDDER=bge).

  python evaluation/scripts/freshness_test.py --trials 30 --encode-delay-ms 150
  EMBEDDER=bge python evaluation/scripts/freshness_test.py --mode paraphrase --encode-delay-ms 0
"""
from __future__ import annotations
import argparse, asyncio, json, pathlib, sys, time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.core.config import Settings  # noqa: E402
from app.core.container import build_container  # noqa: E402
from app.schemas.retrieval import RetrievalRequest  # noqa: E402

PARA = [("My flight leaves at 7am from gate 12.", "When does my plane depart?"),
        ("The password for the wifi is stored in the red notebook.", "Where can I find the network credentials?"),
        ("Dr Rao moved the appointment to next Thursday afternoon.", "When is the doctor visit now?"),
        ("We decided to ship the release on the last day of the month.", "What is the launch date?"),
        ("Please keep the dog away from chocolate, it makes him sick.", "Which food is dangerous for my pet?"),
        ("The invoice total came to four hundred euros.", "How much did the bill amount to?"),
        ("Aunt Meera is arriving by train on Saturday evening.", "How is my relative getting here and when?"),
        ("I switched my laptop to the new dark theme yesterday.", "What display setting did I change recently?")]
WORDS = ["amber", "birch", "cobalt", "dune", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kelp", "lagoon"]


async def main(a):
    s = Settings(); s.qdrant_path = s.sqlite_path = ":memory:"
    c = build_container(s)
    proc = c.worker.p
    orig = proc.process_sync
    if a.encode_delay_ms:                      # delay ONLY the indexing path (slow/busy encoder or queue); queries stay fast
        proc.process_sync = lambda sid, mid: (time.sleep(a.encode_delay_ms / 1000), orig(sid, mid))[1]
    await c.worker.start()
    sid = "fresh"; c.sql.create_session(sid, {})
    bg = json.loads((ROOT / "demo/sample_conversation.json").read_text())["messages"]
    for m in bg:
        c.sql.add_message(sid, m["message_id"], m["speaker"], m["content"], m["timestamp"], {}); c.worker.enqueue(sid, m["message_id"])
    await c.worker.queue.join()
    rows = {"buffer_on": [], "buffer_off": []}; pending_at_query = 0; lags = []
    for i in range(a.trials):
        if a.mode == "keyword":
            w = WORDS[i % len(WORDS)]; code = f"{w}{i}"
            fact, q = f"Remember that the vault code for room {w} number {i} is {code}.", f"What is the vault code for room {w} number {i}?"
        else:
            fact, q = PARA[i % len(PARA)]; fact = f"{fact} (note {i})"
        mid = f"t{i}"
        t_store = time.perf_counter()
        c.sql.add_message(sid, mid, "user", fact, "2026-01-01T00:00:00+00:00", {}); c.worker.enqueue(sid, mid)
        still_pending = c.sql.get_message(sid, mid)["status"] != "indexed"
        pending_at_query += still_pending
        for name, buf in (("buffer_on", True), ("buffer_off", False)):
            r = await c.retriever.retrieve(RetrievalRequest(query_id="f", session_id=sid, assistant_id="x", query=q, top_k=a.k,
                                                            method=a.method, use_cache=False, use_buffer=buf))
            rows[name].append(any(x.message_id == mid for x in r.results))
        await c.worker.queue.join()
        lags.append((c.sql.get_message(sid, mid)["indexed_at"] - c.sql.get_message(sid, mid)["received_at"]) * 1000)
    await c.worker.stop()
    out = {"embedder": c.embedder.name, "mode": a.mode, "method": a.method, "k": a.k, "trials": a.trials, "encode_delay_ms": a.encode_delay_ms,
           "pending_at_query_time": pending_at_query,
           "found_buffer_on": float(np.mean(rows["buffer_on"])), "found_buffer_off": float(np.mean(rows["buffer_off"])),
           "index_lag_ms": {"p50": float(np.percentile(lags, 50)), "p95": float(np.percentile(lags, 95)), "max": float(max(lags))}}
    print(json.dumps(out, indent=1))
    if a.out: pathlib.Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=30); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--mode", default="keyword", choices=["keyword", "paraphrase"]); ap.add_argument("--method", default="hybrid")
    ap.add_argument("--encode-delay-ms", type=int, default=150); ap.add_argument("--out")
    asyncio.run(main(ap.parse_args()))
