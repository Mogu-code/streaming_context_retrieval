"""Retrieval evaluation harness (in-process, no HTTP).

  python evaluation/scripts/run_eval.py --dataset evaluation/datasets/synthetic_smoke.json --k 3 --out evaluation/results/smoke.json

Dataset format: {"session_id", "messages":[{message_id,speaker,content,timestamp}], "queries":[{query_id,query,relevant_message_ids}]}
Metrics (binary relevance): Recall@K, Precision@K, MRR, NDCG@K; latency p50/p95/p99; ingest->searchable lag.
NOTE: metrics are implemented here for transparency; switch to ranx/ir-measures when real datasets arrive (see docs/EXPERIMENTS.md).
Results on the bundled synthetic file are a SMOKE TEST of the harness, not evidence for any research claim.
"""
from __future__ import annotations
import argparse, asyncio, json, math, pathlib, sys, time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.core.config import Settings  # noqa: E402
from app.core.container import build_container  # noqa: E402
from app.schemas.retrieval import RetrievalRequest  # noqa: E402

METHODS = ["recent", "sparse", "dense", "hybrid"]


def metrics(ranked: list[str], rel: set[str], k: int) -> dict:
    top = ranked[:k]
    hits = [1 if d in rel else 0 for d in top]
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    rr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
    return {"recall": sum(hits) / len(rel), "precision": sum(hits) / k, "mrr": rr, "ndcg": dcg / idcg if idcg else 0.0}


async def run(path: str, k: int, strategy: str, reps: int):
    ds = json.loads(pathlib.Path(path).read_text())
    s = Settings(); s.qdrant_path = s.sqlite_path = ":memory:"; s.chunk_strategy = strategy
    c = build_container(s)
    await c.worker.start()
    sid = ds.get("session_id", "eval")
    c.sql.create_session(sid, {})
    t_ing = time.perf_counter()
    for m in ds["messages"]:
        c.sql.add_message(sid, m["message_id"], m["speaker"], m["content"], m["timestamp"], m.get("metadata", {}))
        c.worker.enqueue(sid, m["message_id"])
    await c.worker.queue.join()
    ingest_s = time.perf_counter() - t_ing
    out = {"dataset": path, "k": k, "chunk_strategy": strategy, "embedder": c.embedder.name, "n_messages": len(ds["messages"]),
           "n_queries": len(ds["queries"]), "ingest_total_s": ingest_s, "index_lag_ms": c.metrics.snapshot()["latency_ms"].get("index_lag_ms"), "methods": {}}
    for method in METHODS:
        per, lats = [], []
        for _ in range(reps):
            for q in ds["queries"]:
                r = await c.retriever.retrieve(RetrievalRequest(query_id=q["query_id"], session_id=sid, assistant_id="eval",
                                                                query=q["query"], top_k=k, method=method, use_cache=False))
                lats.append(r.latency.total_ms)
                per.append(metrics([x.message_id for x in r.results], set(q["relevant_message_ids"]), k))
        agg = {m: float(np.mean([p[m] for p in per])) for m in ("recall", "precision", "mrr", "ndcg")}
        agg.update({f"latency_p{p}_ms": float(np.percentile(lats, p)) for p in (50, 95, 99)})
        out["methods"][method] = agg
    await c.worker.stop()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "evaluation/datasets/synthetic_smoke.json"))
    ap.add_argument("--k", type=int, default=3); ap.add_argument("--chunking", default="message"); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out"); a = ap.parse_args()
    res = asyncio.run(run(a.dataset, a.k, a.chunking, a.reps))
    print(f'{res["n_queries"]} queries, {res["n_messages"]} messages, embedder={res["embedder"]}, chunking={res["chunk_strategy"]}, k={a.k}')
    print(f'{"method":8s} {"R@k":>6s} {"P@k":>6s} {"MRR":>6s} {"NDCG":>6s} {"p50ms":>7s} {"p95ms":>7s} {"p99ms":>7s}')
    for m, v in res["methods"].items():
        print(f'{m:8s} {v["recall"]:6.2f} {v["precision"]:6.2f} {v["mrr"]:6.2f} {v["ndcg"]:6.2f} {v["latency_p50_ms"]:7.2f} {v["latency_p95_ms"]:7.2f} {v["latency_p99_ms"]:7.2f}')
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
