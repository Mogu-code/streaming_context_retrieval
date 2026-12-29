"""Task 6: real EMBEDDER=bge load sweep (policies off vs shed, 10/20/25/30/35/40 rps, >=1000 samples, 3 repeats).
Measures per-encode bge latency first to compare observed ceiling against workers / encode_time.
Saves incrementally after every run so partial progress is never lost."""
from __future__ import annotations
import argparse, asyncio, json, math, os, pathlib, sys, time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "scripts"))

from app.ingestion.embedder import make_embedder  # noqa: E402
import load_test  # noqa: E402


def measure_encode_time(torch_threads: int = 0, n_warmup: int = 5, n_trials: int = 40) -> dict:
    emb = make_embedder("bge", 384, "", None, torch_threads)
    qs = [f"Represent this sentence for searching relevant passages: query number {i} about backend architecture"
          for i in range(n_warmup + n_trials)]
    for q in qs[:n_warmup]:
        emb.embed([q])
    times_ms = []
    for q in qs[n_warmup:]:
        t0 = time.perf_counter()
        emb.embed([q])
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "n_trials": n_trials,
        "mean_ms": round(float(np.mean(times_ms)), 3),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 3),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
        "p99_ms": round(float(np.percentile(times_ms, 99)), 3),
        "min_ms": round(float(np.min(times_ms)), 3),
        "max_ms": round(float(np.max(times_ms)), 3),
        "theoretical_rps_per_worker_from_mean": round(1000.0 / float(np.mean(times_ms)), 2),
        "theoretical_rps_per_worker_from_p50": round(1000.0 / float(np.percentile(times_ms, 50)), 2),
    }


def median_summary(runs: list[dict], policies: list[str], rps_list: list[float]) -> list[dict]:
    out = []
    for pol in policies:
        for rps in rps_list:
            sub = [r for r in runs if r["policy"] == pol and r["rps_offered"] == rps]
            if not sub:
                continue
            def med(fn):
                vals = [fn(x) for x in sub]
                vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
                return round(float(np.median(vals)), 2) if vals else None
            out.append({
                "policy": pol,
                "rps_offered": rps,
                "n_repeats": len(sub),
                "median_wall_s": med(lambda x: x["wall_s"]),
                "median_requests": med(lambda x: x["requests"]),
                "median_200": med(lambda x: x["http_status"].get("200", 0)),
                "median_503": med(lambda x: x["http_status"].get("503", 0)),
                "median_errors": med(lambda x: x["http_status"].get("-1", 0)),
                "median_degraded": med(lambda x: x["degraded"]),
                "median_served_rps": med(lambda x: x["served_rps"]),
                "median_goodput_rps": med(lambda x: x["goodput_rps"]),
                "median_legacy_served_per_nominal_s": med(lambda x: x["legacy_served_per_nominal_s"]),
                "median_all_p50_ms": med(lambda x: x["latency_all_ms"]["p50"]),
                "median_all_p95_ms": med(lambda x: x["latency_all_ms"]["p95"]),
                "median_all_p99_ms": med(lambda x: x["latency_all_ms"]["p99"]),
                "median_all_max_ms": med(lambda x: x["latency_all_ms"]["max"]),
                "median_srv_p50_ms": med(lambda x: x["latency_served_ms"]["p50"]),
                "median_srv_p99_ms": med(lambda x: x["latency_served_ms"]["p99"]),
                "median_shed": med(lambda x: x["encoder"]["shed"]),
                "median_expired": med(lambda x: x["encoder"]["expired"]),
            })
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "evaluation/datasets/synthetic_smoke.json"))
    ap.add_argument("--policies", nargs="+", default=["off", "shed"])
    ap.add_argument("--rps", type=float, nargs="+", default=[10, 20, 25, 30, 35, 40])
    ap.add_argument("--min-samples", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--method", default="hybrid")
    ap.add_argument("--encoder-workers", type=int, default=1)
    ap.add_argument("--torch-threads", type=int, default=0)
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--assistants", type=int, default=4)
    ap.add_argument("--write-rps", type=float, default=0)
    ap.add_argument("--vec-cache", type=int, default=2048)
    ap.add_argument("--distinct", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", default=str(ROOT / "evaluation/results/v03_bge_load_sweep.json"))
    a = ap.parse_args()

    out_path = pathlib.Path(a.out)
    print("Measuring baseline bge single-query encode time ...", flush=True)
    enc_bench = measure_encode_time(torch_threads=a.torch_threads)
    emb = make_embedder("bge", 384, "", None, a.torch_threads)
    mi = load_test.machine_info(emb.name, getattr(emb, "model_name", emb.name), a.torch_threads, a.encoder_workers)
    print(f"Encode time: mean={enc_bench['mean_ms']}ms p50={enc_bench['p50_ms']}ms "
          f"(theory {enc_bench['theoretical_rps_per_worker_from_mean'] * a.encoder_workers:.1f} rps @ {a.encoder_workers} worker)", flush=True)

    payload = {
        "simulated": False,
        "machine": mi,
        "method": a.method,
        "min_samples": a.min_samples,
        "repeats": a.repeats,
        "encode_time_benchmark": enc_bench,
        "theoretical_ceiling_rps_mean": round(enc_bench["theoretical_rps_per_worker_from_mean"] * a.encoder_workers, 2),
        "theoretical_ceiling_rps_p50": round(enc_bench["theoretical_rps_per_worker_from_p50"] * a.encoder_workers, 2),
        "runs": [],
        "medians": [],
    }

    for rep in range(a.repeats):
        for pol in a.policies:
            for rps in a.rps:
                secs = math.ceil((a.min_samples / rps) * 100) / 100.0
                if int(rps * secs) < a.min_samples:
                    secs = (a.min_samples + 1) / rps
                ns = argparse.Namespace(
                    dataset=a.dataset, rps=rps, seconds=secs, write_rps=a.write_rps,
                    sessions=a.sessions, assistants=a.assistants, method=a.method,
                    embedder="bge", sim_ms=25.0, sim_cores=1, policy=pol,
                    encoder_workers=a.encoder_workers, max_wait_ms=None,
                    vec_cache=a.vec_cache, distinct=a.distinct, embed_context=None,
                    probe_delay_ms=0.0, torch_threads=a.torch_threads, timeout=a.timeout,
                )
                print(f"[rep {rep}] policy={pol} offer={rps:g} rps secs={secs:.2f} (n={int(rps*secs)}) ...", flush=True)
                r = await load_test.run(ns)
                r["repeat"] = rep
                payload["runs"].append(r)
                payload["medians"] = median_summary(payload["runs"], a.policies, a.rps)
                out_path.write_text(json.dumps(payload, indent=1))
                st = r["http_status"]
                print(f"  wall={r['wall_s']:.2f}s srv/s={r['served_rps']} good/s={r['goodput_rps']} "
                      f"200={st.get('200',0)} 503={st.get('503',0)} err={st.get('-1',0)} "
                      f"all_p50={r['latency_all_ms']['p50']:.0f}ms all_p99={r['latency_all_ms']['p99']:.0f}ms "
                      f"srv_p99={r['latency_served_ms']['p99']:.0f}ms shed={r['encoder']['shed']}", flush=True)
    print(f"Done. Wrote {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
