# Review Summary — Streaming Context Retrieval (`v0.1 → v0.2 → v0.3`)

_Prepared 29 Dec 2026 on branch `v03-verify` (branched from `origin/feature/v03-stage-e` at `23041bf`)._
_Machine: `13th Gen Intel(R) Core(TM) i7-13620H` (16 logical cores), `Windows-10-10.0.26300-SP0`, Python `3.11.9`, `BAAI/bge-small-en-v1.5`, `TORCH_NUM_THREADS=0`, `ENCODER_WORKERS=1`._

---

## 1. Branch lineage & evolution

| Version / Branch | Commit | Summary of changes |
|---|---|---|
| **v0.1** (Initial MVP) | `deba851` | FastAPI + WebSocket modular monolith, durable SQLite log + async worker, incremental chunking (`message` / `merged`), embedded Qdrant + SQLite FTS5 BM25, unweighted RRF hybrid, contextualizer, extractive/pluggable RAG, LRU response cache, `/metrics`, parallel-assistant isolation. |
| **v0.2** (merged into `main`) | `294331f` → `f3af7b5` | Read-your-writes buffer (keyword + dense cosine), per-session watermark, explicit `supersedes` + `validity` modes, tombstone `DELETE` (incl. merged chunks), deadline `method=ladder`, router (`chat_mode`), `covered_message_ids`, stop-word-free FTS query, LoCoMo + sequential dataset converters, freshness & open-loop load scripts, `bge` eval baselines (`locomo0/1/2`, `load_bge_*`). Identified **40 rps collapse** (`hybrid`: 1.7 rps, 671 s p50). |
| **v0.3** (`feature/v03-stage-e`, Adwika) | `23041bf` | Built directly on `main` (+2,933 / −246 lines): bounded `EncoderService` + EWMA delay-based admission control + work expiry + `PriorityGate` + `ArrivalClockMiddleware` + HTTP `503` / `Retry-After`; dedicated `query_pool` / `ingest_pool`; query/doc vector cache; SQLite WAL + per-thread readers + indexed FTS5 `skey` + UTC epoch `ts` + pushed-down filters + schema `_migrate`; `EMBED_CONTEXT` + weighted RRF + `RETRY_FAILED_ON_START` + `WS_MAX_MESSAGE_BYTES`; chunker split/trim fixes; lazy `app` export; reworked `load_test.py` + `load_sweep.py`; `test_v03_overload.py`. |
| **`v03-verify`** (this branch) | HEAD | Fixed `load_test.py` / `load_sweep.py` throughput denominator (`wall_s` vs nominal `seconds`, `goodput_rps` = `<=250 ms`); fixed `vec_cache` check-then-use eviction gap & hit double-counting via atomic `EncoderService.encode_query_and_docs()`; fixed `overload.py` lock/accounting bugs; added 14 new tests (`EMBEDDER=hash`: **50 passed**); ran real `bge` LoCoMo study (383q, bootstrap 95% CIs, strict) and real `bge` load sweep (`shed` vs `off`, 36 runs, `>=1000` samples/point). |

---

## 2. Measured results (with caveats)

### A. Test suites
- Unmodified `feature/v03-stage-e`, `EMBEDDER=hash`: **36 passed** in 24.06s.
- Unmodified `feature/v03-stage-e`, `EMBEDDER=bge` (`HF_HUB_OFFLINE=1`): **1 failed, 35 passed** in 225.53s (`test_parallel_assistants_and_session_isolation` received HTTP `503` when 20 concurrent cold `hybrid` requests hit default `OVERLOAD_POLICY=shed` with `encoder_workers=1, encoder_max_wait_ms=200`).
- `v03-verify`, `EMBEDDER=hash`: **50 passed** in 11.55s (includes new tests for load reporting, cache race/double-counting, `parse_filters` naive/aware UTC, `_migrate`, `EMBED_CONTEXT`, RRF weights, `QUERY_EMBED_CACHE=0`, `WS_MAX_MESSAGE_BYTES`, and `RETRY_FAILED_ON_START`).

### B. Retrieval quality — `EMBED_CONTEXT` vs `merged` (`BAAI/bge-small-en-v1.5`, LoCoMo `conv0/1/2`, 383q, `k=5`, `strict`)
Result file: [v03_locomo_bge_study.json](file:///c:/Users/MOKSHDAA/Desktop/github/streaming-context-retrieval/evaluation/results/v03_locomo_bge_study.json)

| Config | `dense` R@5 | `hybrid` R@5 [95% CI] | `hybrid` MRR | `hybrid` NDCG@5 [95% CI] | Tokens/query |
|---|---:|---|---:|---|---:|
| `msg_ctx0` | 0.297 | 0.438 [0.392, 0.485] | 0.322 | 0.342 [0.303, 0.381] | 212.0 |
| **`msg_ctx1`** | **0.488** | **0.575** [0.526, 0.620] | **0.420** | **0.441** [0.400, 0.480] | **230.1** |
| **`msg_ctx2`** | 0.422 | **0.584** [0.537, 0.627] | 0.399 | 0.428 [0.390, 0.465] | **233.4** |
| `msg_ctx3` | 0.298 | 0.530 [0.482, 0.576] | 0.337 | 0.375 [0.337, 0.412] | 229.7 |
| `merged_w3` | 0.425 | 0.547 [0.501, 0.596] | 0.342 | 0.382 [0.345, 0.419] | **614.0** |

- **Takeaway:** `EMBED_CONTEXT=1` dramatically improves per-message dense (+0.191 R@5) and hybrid (+0.137 R@5, +0.099 NDCG@5; paired bootstrap 95% CIs exclude 0) while using **2.7× fewer context tokens** than `merged_w3` (230 vs 614). `EMBED_CONTEXT=3` dilutes dense back to baseline (0.298).
- **RRF tuning (tuned on `conv0`, held-out `conv1+conv2` = 233q, `strict`):**
  - `msg_ctx0`: `dense=0.25, sparse=1.0` improved held-out R@5 `0.435 → 0.489` (`+0.055 [+0.024, +0.090]`).
  - `msg_ctx2`: unweighted `dense=1.0, sparse=1.0` was already optimal on `conv0` (held-out `0.611`).
  - `merged_w3`: `dense=0.25, sparse=1.0` improved held-out R@5 `0.524 → 0.587` (`+0.063 [+0.034, +0.097]`).
- **Caveat:** `merged_w3` looks much higher under lenient `covered` scoring (`0.758` R@5), which counts any chunk covering a gold message even at 2.7× token cost. `msg_ctx1` was not yet in the RRF tuning grid.

### C. Load & overload control (`BAAI/bge-small-en-v1.5`, `method=hybrid`, 3 repeats, `>=1000` samples/point, `write_rps=0`)
Result file: [v03_bge_load_sweep.json](file:///c:/Users/MOKSHDAA/Desktop/github/streaming-context-retrieval/evaluation/results/v03_bge_load_sweep.json)

- Single-query `bge` encode baseline: **`mean = 13.649 ms` (`p50 = 13.600 ms`)** → encode-only theoretical ceiling **`73.3 rps`** @ 1 worker.
- Cool-CPU (`rep=0`, `shed`): `10–35 rps` served `1000/1000` (`p50 = 31–38 ms`, `p99 = 54–93 ms`); `40 rps` served `849/1000` (`goodput = 31.9 rps`, `all p99 = 297 ms`). Observed full-pipeline ceiling ≈ **34–35 rps (~46–48% of encode-only ceiling)**.
- **3-repeat medians (actual `wall_s`):**
  - `shed`: `all p50` **25–39 ms**, `all p99` **68–389 ms**, `goodput` **20.0 rps @ 20 offered / 24.6 rps @ 25 offered / 3.0 rps @ 40 offered** (laptop thermal throttling during the 45-min run lowered `rep=1/2` capacity to ~8–10 rps, and `shed` adapted automatically).
  - `off`: collapsed at **every** offered rate — `all p50` **5.6–42.3 s**, `all p99` **27.7–73.2 s**, `goodput` **0.0–0.5 rps**.
  - **Comparison to v0.2 (`671 s` p50 / `676 s` p99 at 40 rps):** Qualitatively **reproduced** (unbounded queueing, zero shedding, `0.0 rps` goodput at 40 rps); quantitatively **~9× smaller** (`42.3 s / 73.2 s` median) due to `write_rps=0`, WAL/`skey`/`query_pool` already present even in `off`, 1,000 vs 1,200 requests, and faster CPU (`13.6 ms` encode).
- **Caveat on earlier `feature/v03-stage-e` sweeps (`overload_sweep_sim_*.json`):** Those runs used `EMBEDDER=sim` (**simulated** 25 ms sleep) and divided throughput by nominal `seconds` (8.0) instead of `wall_s`.

### D. Earlier v0.2 capabilities retained (`main`)
- **Read-your-writes buffer (`fresh_bge_*`, 30 pending):** keyword 100% found on vs 0% off (50–500 ms injected delay); paraphrase at 150 ms: 73% on.
- **Staleness (`seq_f40_*`, 6 queries, oracle labels):** `validity=include` stale@k = 1.00; `prefer_current` = 0.00.

---

## 3. What is NOT established (do not claim)
- Production / network-level latency or throughput (all load tests were in-process ASGI on one laptop CPU that throttled during `rep=1/2`).
- Freshness lag under concurrent writes + overload on `v0.3` (`write_rps=0` in Task 6).
- Automatic supersession detection (all labels are explicit/oracle).
- Answer-level RAG quality (no LLM judge yet; OpenAI/Anthropic providers untested).
- Multi-domain / LongMemEval / large sequential-chain evaluation (`>= 50` chains with two labellers).
- Research novelty claim (literature review in `docs/NOVELTY_CHECKLIST.md` is still incomplete).
- `TORCH_NUM_THREADS` / `ENCODER_WORKERS` tuning or ONNX INT8 speedup.

---

## 4. Next steps
1. Address `test_parallel_assistants_and_session_isolation` under `EMBEDDER=bge` (consider single-flight coalescing of identical concurrent cold query encodes).
2. Run external `k6`/`wrk2` load sweep against `uvicorn` on a cooled/pinned host with `write_rps > 0`, sweeping `TORCH_NUM_THREADS` and `ENCODER_WORKERS`, plus `method=ladder`.
3. Add `msg_ctx1` to the RRF grid and test an alternative encoder (e.g., `bge-base` / `e5-small-v2`).
4. Build LongMemEval knowledge-update eval, `>= 50` sequential chains, and an answer-level LLM judge.
5. Resolve open mentor questions in `docs/OPEN_QUESTIONS.md` and complete `docs/NOVELTY_CHECKLIST.md`.
