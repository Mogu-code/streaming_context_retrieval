"""v0.3 LoCoMo study (real bge embedder):
- Compares EMBED_CONTEXT=0,1,2,3 on per-message chunks vs merged chunks (window=3) across conv0, conv1, conv2.
- Primary scoring: strict (anchor message only); covered also recorded for merged-chunk reference.
- Reports Recall@k, Precision@k, MRR, NDCG@k, and mean context tokens returned per query, all with bootstrap 95% CIs.
- Tunes RRF (dense, sparse) weights on conv0 ONLY and reports tuned vs default (1,1) on conv1 and conv2.
"""
from __future__ import annotations
import argparse, asyncio, json, math, os, pathlib, sys, time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "scripts"))

from app.core.config import Settings  # noqa: E402
from app.core.container import build_container  # noqa: E402
from app.rag.aggregator import est_tokens  # noqa: E402
from app.retrieval.fusion import rrf  # noqa: E402
from app.schemas.retrieval import RetrievalRequest  # noqa: E402
from load_test import machine_info  # noqa: E402
from run_eval import score as score_query  # noqa: E402


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(arr.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def paired_bootstrap_diff(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 42) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean_diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def summarize(per: list[dict], seed: int = 42) -> dict:
    out = {}
    for m in ("recall", "precision", "mrr", "ndcg", "context_tokens"):
        out[m] = bootstrap_ci([p[m] for p in per], seed=seed)
    return out


async def eval_config(ds_path: pathlib.Path, chunking: str, embed_context: int, k: int,
                      rrf_grid: list[tuple[float, float]] | None = None,
                      use_embedder: str = "bge", torch_threads: int = 0) -> dict:
    ds = json.loads(ds_path.read_text())
    s = Settings()
    s.qdrant_path = s.sqlite_path = ":memory:"
    s.embedder = use_embedder
    s.chunk_strategy = chunking
    s.embed_context = embed_context
    s.query_embed_cache = 2048
    if torch_threads > 0:
        s.torch_num_threads = torch_threads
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

    n_cand = k * s.candidate_multiplier
    methods = ("sparse", "dense", "hybrid")
    per_strict: dict[str, list[dict]] = {m: [] for m in methods}
    per_covered: dict[str, list[dict]] = {m: [] for m in methods}
    lats: dict[str, list[float]] = {m: [] for m in methods}
    # Cache dense/sparse top-n_cand per query for clean offline RRF-weight tuning/evaluation
    rrf_cache: list[tuple[set, dict[str, dict], list[str], list[str]]] = []

    for q in ds["queries"]:
        gold = set(q["relevant_message_ids"])
        # Retrieve candidate lists once per method
        for m in methods:
            r = await c.retriever.retrieve(RetrievalRequest(
                query_id=q["query_id"], session_id=sid, assistant_id="eval",
                query=q["query"], top_k=k, method=m, use_cache=False,
            ))
            lats[m].append(r.latency.total_ms)
            tokens = float(sum(est_tokens(x.content) + 8 for x in r.results))
            sc_s = score_query([{x.message_id} for x in r.results], gold, set(), k)
            sc_c = score_query([set(x.covered_message_ids) for x in r.results], gold, set(), k)
            sc_s["context_tokens"] = tokens
            sc_c["context_tokens"] = tokens
            per_strict[m].append(sc_s)
            per_covered[m].append(sc_c)

        if rrf_grid:
            # Exact same candidate retrieval as hybrid (top n_cand)
            r_d = await c.retriever.retrieve(RetrievalRequest(
                query_id=q["query_id"], session_id=sid, assistant_id="eval",
                query=q["query"], top_k=n_cand, method="dense", use_cache=False,
            ))
            r_s = await c.retriever.retrieve(RetrievalRequest(
                query_id=q["query_id"], session_id=sid, assistant_id="eval",
                query=q["query"], top_k=n_cand, method="sparse", use_cache=False,
            ))
            meta = {x.chunk_id: {"message_id": x.message_id, "content": x.content,
                                 "covered": list(x.covered_message_ids)} for x in (*r_d.results, *r_s.results)}
            rrf_cache.append((gold, meta, [x.chunk_id for x in r_d.results], [x.chunk_id for x in r_s.results]))

    rrf_results = {}
    if rrf_grid:
        for wd, ws in rrf_grid:
            label = f"d{wd:g}_s{ws:g}"
            ps, pc = [], []
            for gold, meta, d_ids, s_ids in rrf_cache:
                fused = rrf({"dense": d_ids, "sparse": s_ids}, s.rrf_k, {"dense": wd, "sparse": ws})
                seen, chosen = set(), []
                for cid, _, _ in fused:
                    ch = meta.get(cid)
                    if ch is None or ch["message_id"] in seen:
                        continue
                    seen.add(ch["message_id"])
                    chosen.append(ch)
                    if len(chosen) >= k:
                        break
                toks = float(sum(est_tokens(x["content"]) + 8 for x in chosen))
                a_s = score_query([{x["message_id"]} for x in chosen], gold, set(), k)
                a_c = score_query([set(x["covered"]) for x in chosen], gold, set(), k)
                a_s["context_tokens"] = toks
                a_c["context_tokens"] = toks
                ps.append(a_s)
                pc.append(a_c)
            rrf_results[label] = {"w_dense": wd, "w_sparse": ws, "strict": summarize(ps), "covered": summarize(pc),
                                  "_raw_strict": ps, "_raw_covered": pc}

    await c.worker.stop()
    mi = machine_info(c.embedder.name, getattr(c.embedder, "model_name", c.embedder.name), s.torch_num_threads, s.encoder_workers)
    c.close()

    methods_out = {}
    for m in methods:
        methods_out[m] = {
            "strict": summarize(per_strict[m]),
            "covered": summarize(per_covered[m]),
            "latency_p50_ms": float(np.percentile(lats[m], 50)),
            "latency_p95_ms": float(np.percentile(lats[m], 95)),
            "latency_p99_ms": float(np.percentile(lats[m], 99)),
            "_raw_strict": per_strict[m],
            "_raw_covered": per_covered[m],
        }
    return {
        "dataset": str(ds_path.name),
        "n_messages": len(ds["messages"]),
        "n_queries": len(ds["queries"]),
        "chunk_strategy": chunking,
        "embed_context": embed_context,
        "k": k,
        "ingest_total_s": round(ingest_s, 2),
        "machine": mi,
        "methods": methods_out,
        "rrf_grid": rrf_results,
    }


def strip_raw(obj):
    if isinstance(obj, dict):
        return {k: strip_raw(v) for k, v in obj.items() if not k.startswith("_raw_")}
    if isinstance(obj, list):
        return [strip_raw(x) for x in obj]
    return obj


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--embedder", default="bge")
    ap.add_argument("--torch-threads", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "evaluation/results/v03_locomo_bge_study.json"))
    a = ap.parse_args()

    convs = [ROOT / "evaluation/datasets" / f"locomo_conv{i}.json" for i in (0, 1, 2)]
    configs = [
        ("msg_ctx0", "message", 0),
        ("msg_ctx1", "message", 1),
        ("msg_ctx2", "message", 2),
        ("msg_ctx3", "message", 3),
        ("merged_w3", "merged", 0),
    ]
    grid = [(0.25, 1.0), (0.5, 1.0), (0.75, 1.0), (1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (3.0, 1.0)]

    all_res: dict[str, dict] = {}
    machine = None
    for ds_path in convs:
        cname = ds_path.stem
        all_res[cname] = {}
        for label, strat, ctx in configs:
            print(f"Running {cname} / {label} ({strat}, embed_context={ctx}) ...", flush=True)
            rrf_g = grid if label in ("msg_ctx0", "msg_ctx2", "merged_w3") else None
            r = await eval_config(ds_path, strat, ctx, a.k, rrf_grid=rrf_g, use_embedder=a.embedder, torch_threads=a.torch_threads)
            machine = r["machine"]
            all_res[cname][label] = r
            h = r["methods"]["hybrid"]["strict"]
            d = r["methods"]["dense"]["strict"]
            sp = r["methods"]["sparse"]["strict"]
            print(f"  strict R@{a.k}: sparse={sp['recall']['mean']:.3f} dense={d['recall']['mean']:.3f} "
                  f"hybrid={h['recall']['mean']:.3f} toks={h['context_tokens']['mean']:.1f} ({r['ingest_total_s']}s)", flush=True)

    # Tune RRF weights on conv0 ONLY; report tuned vs default on conv1+conv2 combined
    rrf_tuning = {}
    for label in ("msg_ctx0", "msg_ctx2", "merged_w3"):
        c0_grid = all_res["locomo_conv0"][label]["rrf_grid"]
        best_key = max(c0_grid.keys(), key=lambda key: (c0_grid[key]["strict"]["recall"]["mean"], c0_grid[key]["strict"]["ndcg"]["mean"]))
        def_key = "d1_s1"
        best_w = (c0_grid[best_key]["w_dense"], c0_grid[best_key]["w_sparse"])

        # Pool conv1 + conv2
        eval_default_s = all_res["locomo_conv1"][label]["rrf_grid"][def_key]["_raw_strict"] + all_res["locomo_conv2"][label]["rrf_grid"][def_key]["_raw_strict"]
        eval_tuned_s = all_res["locomo_conv1"][label]["rrf_grid"][best_key]["_raw_strict"] + all_res["locomo_conv2"][label]["rrf_grid"][best_key]["_raw_strict"]
        eval_default_c = all_res["locomo_conv1"][label]["rrf_grid"][def_key]["_raw_covered"] + all_res["locomo_conv2"][label]["rrf_grid"][def_key]["_raw_covered"]
        eval_tuned_c = all_res["locomo_conv1"][label]["rrf_grid"][best_key]["_raw_covered"] + all_res["locomo_conv2"][label]["rrf_grid"][best_key]["_raw_covered"]

        rrf_tuning[label] = {
            "tuned_on": "locomo_conv0",
            "best_key": best_key,
            "best_weights": {"dense": best_w[0], "sparse": best_w[1]},
            "conv0_default_strict": strip_raw(c0_grid[def_key]["strict"]),
            "conv0_tuned_strict": strip_raw(c0_grid[best_key]["strict"]),
            "heldout_convs": ["locomo_conv1", "locomo_conv2"],
            "heldout_default_strict": summarize(eval_default_s),
            "heldout_tuned_strict": summarize(eval_tuned_s),
            "heldout_diff_recall_strict": paired_bootstrap_diff([x["recall"] for x in eval_tuned_s], [x["recall"] for x in eval_default_s]),
            "heldout_diff_ndcg_strict": paired_bootstrap_diff([x["ndcg"] for x in eval_tuned_s], [x["ndcg"] for x in eval_default_s]),
            "heldout_default_covered": summarize(eval_default_c),
            "heldout_tuned_covered": summarize(eval_tuned_c),
        }

    # Pooled summary across all 3 conversations (383 queries) with paired bootstrap CI vs msg_ctx0
    pooled = {}
    for label, _, _ in configs:
        pooled[label] = {}
        for m in ("sparse", "dense", "hybrid"):
            ps = sum((all_res[c][label]["methods"][m]["_raw_strict"] for c in ("locomo_conv0", "locomo_conv1", "locomo_conv2")), [])
            pc = sum((all_res[c][label]["methods"][m]["_raw_covered"] for c in ("locomo_conv0", "locomo_conv1", "locomo_conv2")), [])
            pooled[label][m] = {"strict": summarize(ps), "covered": summarize(pc)}

    comparisons = {}
    base_d = sum((all_res[c]["msg_ctx0"]["methods"]["dense"]["_raw_strict"] for c in ("locomo_conv0", "locomo_conv1", "locomo_conv2")), [])
    base_h = sum((all_res[c]["msg_ctx0"]["methods"]["hybrid"]["_raw_strict"] for c in ("locomo_conv0", "locomo_conv1", "locomo_conv2")), [])
    for label in ("msg_ctx1", "msg_ctx2", "msg_ctx3", "merged_w3"):
        cur_d = sum((all_res[c][label]["methods"]["dense"]["_raw_strict"] for c in ("locomo_conv0", "locomo_conv1", "locomo_conv2")), [])
        cur_h = sum((all_res[c][label]["methods"]["hybrid"]["_raw_strict"] for c in ("locomo_conv0", "locomo_conv1", "locomo_conv2")), [])
        comparisons[f"{label}_vs_msg_ctx0"] = {
            "dense_recall_strict_diff": paired_bootstrap_diff([x["recall"] for x in cur_d], [x["recall"] for x in base_d]),
            "hybrid_recall_strict_diff": paired_bootstrap_diff([x["recall"] for x in cur_h], [x["recall"] for x in base_h]),
            "hybrid_ndcg_strict_diff": paired_bootstrap_diff([x["ndcg"] for x in cur_h], [x["ndcg"] for x in base_h]),
        }

    out = {
        "simulated": a.embedder == "sim",
        "machine": machine,
        "k": a.k,
        "n_bootstrap": 2000,
        "pooled_383q": pooled,
        "paired_diffs_vs_msg_ctx0": comparisons,
        "rrf_tuning": rrf_tuning,
        "per_conv": strip_raw(all_res),
    }
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"Wrote {a.out}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
