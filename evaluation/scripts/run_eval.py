"""Retrieval evaluation harness (in-process, no HTTP).

  python evaluation/scripts/run_eval.py --dataset evaluation/datasets/locomo_conv0.json --k 5 --reps 1 --methods recent,sparse,dense,hybrid,ladder

Dataset: {"session_id", "messages":[{message_id,speaker,content,timestamp,supersedes?}],
          "queries":[{query_id,query,relevant_message_ids,stale_message_ids?}]}
Scoring (--scoring covered, default): an item counts as evidence for message X if X is in its `covered_message_ids`, so merged
chunks are not penalised for being anchored on a neighbouring message. --scoring strict uses the anchor message only.
Metrics (binary, novelty-aware): Recall@K (share of gold messages covered by the top-K), Precision@K (share of the K items that
cover >=1 not-yet-covered gold message, so overlapping merged chunks are not double-counted), MRR, NDCG@K (<=1 by construction); stale@K = share of queries with stale_message_ids whose top-K covers a stale message
(retrieval-level staleness; NOT answer staleness); latency p50/p95/p99 (retrieval only); index lag.
Use ranx/ir-measures + confidence intervals for anything reported. Tiny/synthetic datasets are smoke tests, not evidence.
"""
from __future__ import annotations
import argparse, asyncio, json, math, pathlib, sys, time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.core.config import Settings  # noqa: E402
from app.core.container import build_container  # noqa: E402
from app.schemas.retrieval import RetrievalRequest  # noqa: E402


def score(items: list[set], gold: set, stale: set, k: int, strict_ids: list[str] | None = None) -> dict:
    top = items[:k]
    hit, seen = [], set()
    for s_ in top:                       # novelty-aware: an item is a hit only if it covers gold evidence NOT already covered
        new = (s_ & gold) - seen         # by a higher-ranked item (overlapping merged chunks must not be double-counted)
        hit.append(1 if new else 0)
        seen |= new
    covered = set().union(*top) if top else set()
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hit))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    out = {"recall": len(covered & gold) / len(gold), "precision": sum(hit) / k,
           "mrr": next((1 / (i + 1) for i, h in enumerate(hit) if h), 0.0), "ndcg": dcg / idcg if idcg else 0.0}
    if stale:
        out["stale"] = 1.0 if (covered & stale) else 0.0
        out["stale_top1"] = 1.0 if (top and (top[0] & stale)) else 0.0
    return out


async def run(a):
    ds = json.loads(pathlib.Path(a.dataset).read_text())
    s = Settings(); s.qdrant_path = s.sqlite_path = ":memory:"; s.chunk_strategy = a.chunking
    c = build_container(s)
    await c.worker.start()
    sid = ds.get("session_id", "eval")
    c.sql.create_session(sid, {})
    t0 = time.perf_counter()
    for m in ds["messages"]:
        c.sql.add_message(sid, m["message_id"], m["speaker"], m["content"], m["timestamp"], m.get("metadata", {}), m.get("supersedes"))
        c.worker.enqueue(sid, m["message_id"])
    await c.worker.queue.join()
    ingest_s = time.perf_counter() - t0
    lag = c.metrics.snapshot()["latency_ms"].get("index_lag_ms")
    out = {"dataset": a.dataset, "k": a.k, "chunk_strategy": a.chunking, "embedder": c.embedder.name, "scoring": a.scoring,
           "validity": a.validity, "use_buffer": not a.no_buffer, "n_messages": len(ds["messages"]), "n_queries": len(ds["queries"]),
           "ingest_total_s": ingest_s, "index_lag_ms": lag, "methods": {}}
    for method in a.methods.split(","):
        per, lats = [], []
        for q in ds["queries"][:3]:      # warm-up (thread pool, caches) - not recorded; single cold calls otherwise dominate p95/p99
            await c.retriever.retrieve(RetrievalRequest(query_id="w", session_id=sid, assistant_id="eval", query=q["query"], top_k=a.k,
                                                        method=method, use_cache=False, use_buffer=not a.no_buffer, validity=a.validity))
        for _ in range(a.reps):
            for q in ds["queries"]:
                r = await c.retriever.retrieve(RetrievalRequest(
                    query_id=q["query_id"], session_id=sid, assistant_id="eval", query=q["query"], top_k=a.k, method=method,
                    use_cache=False, use_buffer=not a.no_buffer, validity=a.validity))
                lats.append(r.latency.total_ms)
                sets = [set(x.covered_message_ids) if a.scoring == "covered" else {x.message_id} for x in r.results]
                per.append(score(sets, set(q["relevant_message_ids"]), set(q.get("stale_message_ids", [])), a.k))
        agg = {}
        for m in ("recall", "precision", "mrr", "ndcg", "stale", "stale_top1"):
            v = [p[m] for p in per if m in p]
            if v:
                agg[m] = float(np.mean(v))
        agg.update({f"latency_p{p}_ms": float(np.percentile(lats, p)) for p in (50, 95, 99)})
        out["methods"][method] = agg
    await c.worker.stop()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "evaluation/datasets/synthetic_smoke.json"))
    ap.add_argument("--k", type=int, default=3); ap.add_argument("--chunking", default="message"); ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--methods", default="recent,sparse,dense,hybrid,ladder")
    ap.add_argument("--scoring", default="covered", choices=["covered", "strict"])
    ap.add_argument("--validity", default="prefer_current", choices=["include", "prefer_current", "current_only"])
    ap.add_argument("--no-buffer", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    res = asyncio.run(run(a))
    print(f'{res["n_queries"]}q/{res["n_messages"]}msg embedder={res["embedder"]} chunking={a.chunking} k={a.k} scoring={a.scoring} validity={a.validity}')
    print(f'{"method":8s} {"R@k":>6s} {"P@k":>6s} {"MRR":>6s} {"NDCG":>6s} {"stale":>6s} {"st@1":>6s} {"p50ms":>7s} {"p95ms":>7s} {"p99ms":>7s}')
    for m, v in res["methods"].items():
        f = lambda k: f'{v[k]:6.2f}' if k in v else "     -"
        print(f'{m:8s} {f("recall")} {f("precision")} {f("mrr")} {f("ndcg")} {f("stale")} {f("stale_top1")} '
              f'{v["latency_p50_ms"]:7.2f} {v["latency_p95_ms"]:7.2f} {v["latency_p99_ms"]:7.2f}')
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
