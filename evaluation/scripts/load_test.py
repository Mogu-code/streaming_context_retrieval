"""Open-loop load test (in-process ASGI; harness/relative comparisons, NOT publishable absolute numbers).

* Requests are scheduled on a fixed clock (--rps) regardless of whether earlier ones finished; latency is measured from the
  SCHEDULED time (no coordinated omission). 503s count as completed requests (fast rejection is the point of shedding) but are
  reported separately from served ones: p99 of ALL requests is what a client sees, p99 of SERVED shows the cost of admitted work.
* Queries are DISTINCT by default (a unique reference token is appended). v0.2 cycled 8 queries; with a query-vector cache that
  would make the encoder nearly idle and any overload fix look perfect for the wrong reason. `--distinct N` limits the pool to
  N distinct queries to measure the cache's effect on purpose.
* Freshness under load: the seed burst is drained BEFORE the window opens, and index lag / read-your-writes are measured ONLY for
  writes issued inside the window (ids w*), read back from the store - not from a global metric that includes seeding.
  After each write a probe asks for that write's unique code `delay` ms later, with and without the recent-turn buffer.
* `--embedder sim` is a capacity model (SIM_ENCODE_MS x SIM_CORES), not bge: it validates the control mechanism and the harness.
  The real ceiling must be measured with --embedder bge on the target machine.

  python evaluation/scripts/load_test.py --embedder sim --sim-ms 25 --rps 50 --seconds 10 --write-rps 5 --method ladder
"""
from __future__ import annotations
import argparse, asyncio, json, os, pathlib, platform, sys, time

import httpx
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


def machine_info(embedder: str, model_name: str, torch_num_threads: int, encoder_workers: int) -> dict:
    cpu = platform.processor() or "unknown"
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    elif pathlib.Path("/proc/cpuinfo").exists():
        for line in pathlib.Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {
        "cpu_model": cpu,
        "logical_cores": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "embedder": embedder,
        "model_name": model_name,
        "torch_num_threads": torch_num_threads,
        "encoder_workers": encoder_workers,
    }


def compute_throughput(lat_served: list[float], http_200: int, degraded: int, good_250: int,
                       wall_s: float, nominal_s: float, deadline_ms: float = 250.0) -> dict:
    """Compute wall-time throughput metrics and preserve legacy nominal-seconds figures under distinct names."""
    wall_div = max(wall_s, 1e-9)
    nom_div = max(nominal_s, 1e-9)
    return {
        "served_rps": round(len(lat_served) / wall_div, 2),
        "goodput_rps": round(good_250 / wall_div, 2),
        "goodput_deadline_ms": deadline_ms,
        "good_250_count": good_250,
        "non_degraded_200_rps": round(max(http_200 - degraded, 0) / wall_div, 2),
        "legacy_served_per_nominal_s": round(len(lat_served) / nom_div, 2),
        "legacy_goodput_per_nominal_s": round(max(http_200 - degraded, 0) / nom_div, 2),
    }


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


async def run(a) -> dict:
    s = Settings(); s.qdrant_path = s.sqlite_path = ":memory:"
    s.embedder, s.sim_encode_ms, s.sim_cores = a.embedder, a.sim_ms, a.sim_cores
    s.overload_policy, s.encoder_workers = a.policy, a.encoder_workers
    if getattr(a, "torch_threads", None) is not None:
        s.torch_num_threads = a.torch_threads
    if a.max_wait_ms is not None:
        s.encoder_max_wait_ms = a.max_wait_ms
    s.query_embed_cache = a.vec_cache
    if a.embed_context is not None:
        s.embed_context = a.embed_context
    app = create_app(s)
    data = json.loads(pathlib.Path(a.dataset).read_text())
    qs = data["queries"]
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=getattr(a, "timeout", 120)) as cl:
            sessions = [f"load{i}" for i in range(a.sessions)]
            for sid in sessions:
                await cl.post("/sessions", json={"session_id": sid})
                for m in data["messages"]:
                    await cl.post(f"/sessions/{sid}/messages", json={k: m[k] for k in ("message_id", "speaker", "content", "timestamp")})
            while sum([(await cl.get(f"/sessions/{sid}/status")).json()["pending_tasks"] for sid in sessions]):
                await asyncio.sleep(0.05)                    # drain the seed burst BEFORE the window opens
            c = app.state.c
            codes: dict[int, int] = {}
            lat_all, lat_served, degraded, good_250, shed_reasons, bad = [], [], 0, 0, {}, 0
            n = int(a.rps * a.seconds)
            probes = {"on": [], "off": []}
            writes: list[tuple[str, str, float]] = []        # (session, message_id, ack_time)
            t0 = time.perf_counter()

            async def one(i, target):
                nonlocal degraded, good_250, bad
                sid = sessions[i % len(sessions)]
                base = qs[(i if a.distinct <= 0 else i % a.distinct) % len(qs)]["query"]
                q = f"{base} ref{i if a.distinct <= 0 else i % a.distinct}"
                try:
                    r = await cl.post("/retrieve", json={"query_id": f"l{i}", "session_id": sid, "assistant_id": f"A{i % a.assistants}",
                                                         "query": q, "top_k": 5, "method": a.method, "use_cache": False})
                    codes[r.status_code] = codes.get(r.status_code, 0) + 1
                    ms = (time.perf_counter() - (t0 + target)) * 1000        # from SCHEDULED time
                    lat_all.append(ms)
                    if r.status_code == 200:
                        j = r.json()
                        lat_served.append(ms)
                        if j["session_id"] != sid or j["query_id"] != f"l{i}":
                            bad += 1
                        if j.get("degraded"):
                            degraded += 1
                            shed_reasons[j.get("shed_reason") or "deadline"] = shed_reasons.get(j.get("shed_reason") or "deadline", 0) + 1
                        elif ms <= 250.0:
                            good_250 += 1
                    elif r.status_code == 503:
                        shed_reasons[r.json().get("reason", "503")] = shed_reasons.get(r.json().get("reason", "503"), 0) + 1
                except Exception:
                    codes[-1] = codes.get(-1, 0) + 1

            async def probe(sid, mid, k):
                await asyncio.sleep(a.probe_delay_ms / 1000)
                for buf in (True, False):
                    r = await cl.post("/retrieve", json={"query_id": f"p{k}", "session_id": sid, "assistant_id": "probe",
                                                         "query": f"budget code zeta{k}", "top_k": 5, "method": "ladder" if buf else "hybrid",
                                                         "use_cache": False, "use_buffer": buf})
                    if r.status_code == 200:
                        probes["on" if buf else "off"].append(mid in [x["message_id"] for x in r.json()["results"]])

            async def writer():
                ps = []
                for k in range(int(a.write_rps * a.seconds)):
                    await asyncio.sleep(max(0, t0 + k / a.write_rps - time.perf_counter()))
                    sid = sessions[k % len(sessions)]
                    r = await cl.post(f"/sessions/{sid}/messages", json={"message_id": f"w{k}", "speaker": "u",
                                                                          "content": f"Live note {k}: budget code zeta{k}."})
                    if r.status_code == 202:
                        writes.append((sid, f"w{k}", time.perf_counter()))
                        ps.append(asyncio.create_task(probe(sid, f"w{k}", k)))
                await asyncio.gather(*ps)

            tasks = []
            wt = asyncio.create_task(writer()) if a.write_rps else None
            for i in range(n):
                target = i / a.rps
                await asyncio.sleep(max(0, t0 + target - time.perf_counter()))
                tasks.append(asyncio.create_task(one(i, target)))
            await asyncio.gather(*tasks)
            if wt:
                await wt
            wall = time.perf_counter() - t0
            while c.worker.pending:
                await asyncio.sleep(0.05)
            lags = []                                          # ack -> indexed, ONLY for writes made inside the window
            for sid, mid, _ in writes:
                m = c.sql.get_message(sid, mid)
                if m and m.get("indexed_at"):
                    lags.append((m["indexed_at"] - m["received_at"]) * 1000)
            enc = c.encoder.stats()
            vc = {"hits": c.vec_cache.hits, "misses": c.vec_cache.misses} if c.vec_cache is not None else None
            mi = machine_info(c.embedder.name, getattr(c.embedder, "model_name", c.embedder.name), s.torch_num_threads, s.encoder_workers)
            tp = compute_throughput(lat_served, codes.get(200, 0), degraded, good_250, wall, a.seconds)
    out = {"simulated": a.embedder == "sim", "machine": mi,
           "embedder": a.embedder, "sim_ms": a.sim_ms if a.embedder == "sim" else None, "sim_cores": a.sim_cores if a.embedder == "sim" else None,
           "policy": a.policy, "method": a.method, "rps_offered": a.rps, "seconds": a.seconds, "requests": n, "wall_s": round(wall, 3),
           "http_status": {str(k): v for k, v in sorted(codes.items())}, "served": len(lat_served), **tp,
           "degraded": degraded, "shed_or_degrade_reasons": shed_reasons, "mismatched_ids_or_sessions": bad,
           "latency_all_ms": {"p50": pct(lat_all, 50), "p95": pct(lat_all, 95), "p99": pct(lat_all, 99), "max": max(lat_all, default=float("nan"))},
           "latency_served_ms": {"p50": pct(lat_served, 50), "p95": pct(lat_served, 95), "p99": pct(lat_served, 99)},
           "samples": len(lat_all), "p99_reliable": len(lat_all) >= 1000,
           "encoder": enc, "vector_cache": vc, "write_rps": a.write_rps, "writes_in_window": len(writes),
           "freshness_under_load": {"n_writes": len(lags), "index_lag_ms": {"p50": pct(lags, 50), "p95": pct(lags, 95), "p99": pct(lags, 99)} if lags else None,
                                    "probe_delay_ms": a.probe_delay_ms,
                                    "found_with_buffer": (sum(probes["on"]) / len(probes["on"])) if probes["on"] else None,
                                    "found_without_buffer": (sum(probes["off"]) / len(probes["off"])) if probes["off"] else None,
                                    "n_probes": len(probes["on"])}}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "evaluation/datasets/synthetic_smoke.json"))
    ap.add_argument("--rps", type=float, default=50); ap.add_argument("--seconds", type=float, default=10); ap.add_argument("--write-rps", type=float, default=0)
    ap.add_argument("--sessions", type=int, default=2); ap.add_argument("--assistants", type=int, default=4); ap.add_argument("--method", default="ladder")
    ap.add_argument("--embedder", default="sim"); ap.add_argument("--sim-ms", type=float, default=25); ap.add_argument("--sim-cores", type=int, default=1)
    ap.add_argument("--policy", default="shed", choices=["shed", "off"]); ap.add_argument("--encoder-workers", type=int, default=1)
    ap.add_argument("--max-wait-ms", type=float, default=None); ap.add_argument("--vec-cache", type=int, default=2048)
    ap.add_argument("--distinct", type=int, default=0, help="0 = every query distinct; N = cycle N distinct queries")
    ap.add_argument("--embed-context", type=int, default=None); ap.add_argument("--probe-delay-ms", type=float, default=0)
    ap.add_argument("--torch-threads", type=int, default=None)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = asyncio.run(run(a))
    print(json.dumps(res, indent=1))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
