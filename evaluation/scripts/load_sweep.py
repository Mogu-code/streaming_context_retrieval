"""Offered-load sweep: finds where throughput saturates and whether latency stays bounded above capacity.

  python evaluation/scripts/load_sweep.py --embedder sim --sim-ms 25 --rps 25 30 35 40 50 60 80 --policies off shed --out evaluation/results/overload_sweep_sim.json

With --embedder sim the capacity is known by construction (cores / sim-ms), so this validates the CONTROL MECHANISM:
  done-when = p99 (all requests, from scheduled time) stays bounded at offered loads above capacity.
With --embedder bge (needs the model + the target machine) it measures the REAL ceiling. Do that before quoting any number."""
from __future__ import annotations
import argparse, asyncio, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation/scripts"))
import load_test  # noqa: E402


async def main(a):
    rows = []
    hdr = f'{"policy":6s} {"offer":>5s} {"wall_s":>6s} {"srv/s":>6s} {"good/s":>6s} {"200":>5s} {"503":>5s} {"degr":>5s} | {"all p50":>8s} {"all p99":>9s} {"srv p99":>9s} | encoder shed/expired'
    print(hdr); print("-" * len(hdr))
    for pol in a.policies:
        for rps in a.rps:
            secs = max(a.seconds, a.min_samples / rps) if a.min_samples else a.seconds
            reps = []
            for rep in range(a.repeats):
                ns = argparse.Namespace(**{**vars(a), "rps": rps, "seconds": secs, "policy": pol})
                r = await load_test.run(ns)
                r["repeat"] = rep
                reps.append(r)
                rows.append(r)
                st = r["http_status"]
                print(f'{pol:6s} {rps:5.0f} {r["wall_s"]:6.2f} {r["served_rps"]:6.1f} {r["goodput_rps"]:6.1f} {st.get("200", 0):5d} {st.get("503", 0):5d} {r["degraded"]:5d} | '
                      f'{r["latency_all_ms"]["p50"]:8.0f} {r["latency_all_ms"]["p99"]:9.0f} {r["latency_served_ms"]["p99"]:9.0f} | '
                      f'{r["encoder"]["shed"]}/{r["encoder"]["expired"]}', flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "evaluation/datasets/synthetic_smoke.json"))
    ap.add_argument("--rps", type=float, nargs="+", default=[25, 30, 35, 40, 50, 60, 80]); ap.add_argument("--policies", nargs="+", default=["off", "shed"])
    ap.add_argument("--seconds", type=float, default=8); ap.add_argument("--min-samples", type=int, default=0); ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--write-rps", type=float, default=0); ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--assistants", type=int, default=4); ap.add_argument("--method", default="ladder"); ap.add_argument("--embedder", default="sim")
    ap.add_argument("--sim-ms", type=float, default=25); ap.add_argument("--sim-cores", type=int, default=1); ap.add_argument("--encoder-workers", type=int, default=1)
    ap.add_argument("--torch-threads", type=int, default=None)
    ap.add_argument("--max-wait-ms", type=float, default=None); ap.add_argument("--vec-cache", type=int, default=2048); ap.add_argument("--distinct", type=int, default=0)
    ap.add_argument("--embed-context", type=int, default=None); ap.add_argument("--probe-delay-ms", type=float, default=0); ap.add_argument("--out")
    a = ap.parse_args()
    rows = asyncio.run(main(a))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows, indent=1))
