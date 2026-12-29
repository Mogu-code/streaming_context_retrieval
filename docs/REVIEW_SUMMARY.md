# Review Summary — Streaming Context Retrieval (`v0.1 → v0.2 → v0.3`)

_Prepared 29 Dec 2026 on branch `v03-verify` (branched from `origin/feature/v03-stage-e` at `23041bf`, merged `4cd1549` at `3d10bda`)._
_Machine: `13th Gen Intel(R) Core(TM) i7-13620H` (16 logical cores), `Windows-10-10.0.26300-SP0`, Python `3.11.9`, `BAAI/bge-small-en-v1.5`, `TORCH_NUM_THREADS=0`, `ENCODER_WORKERS=1`._

---

## 1. Branch lineage & evolution

| Version / Branch | Commit | Summary of changes |
|---|---|---|
| **v0.1** (Initial MVP) | `deba851` | FastAPI + WebSocket modular monolith, durable SQLite log + async worker, incremental chunking (`message` / `merged`), embedded Qdrant + SQLite FTS5 BM25, unweighted RRF hybrid, contextualizer, extractive/pluggable RAG, LRU response cache, `/metrics`, parallel-assistant isolation. |
| **v0.2** (merged into `main`; branch deleted) | `294331f` → `f3af7b5` | Read-your-writes buffer (keyword + dense cosine), per-session watermark, explicit `supersedes` + `validity` modes, tombstone `DELETE` (incl. merged chunks), deadline `method=ladder`, router (`chat_mode`), `covered_message_ids`, stop-word-free FTS query, LoCoMo + sequential dataset converters, freshness & open-loop load scripts, `bge` eval baselines (`locomo0/1/2`, `load_bge_*`). Identified **40 rps collapse** (`hybrid`: 1.7 rps, 671 s p50). |
| **v0.3** (`feature/v03-stage-e`, Adwika) | `23041bf`, `4cd1549` | Built directly on `main`: bounded `EncoderService` + EWMA delay-based admission control + work expiry + `PriorityGate` + `ArrivalClockMiddleware` + HTTP `503` / `Retry-After`; dedicated `query_pool` / `ingest_pool`; query/doc vector cache; SQLite WAL + per-thread readers + indexed FTS5 `skey` + UTC epoch `ts` + pushed-down filters + schema `_migrate`; `EMBED_CONTEXT` + weighted RRF + `RETRY_FAILED_ON_START` + `WS_MAX_MESSAGE_BYTES`; chunker split/trim fixes; lazy `app` export; reworked `load_test.py` + `load_sweep.py`; `test_v03_overload.py`; and `4cd1549` (`contains_superseded` filtering for `current_only` merged chunks). |
| **`v03-verify`** (this branch) | `3d10bda`+ | Fixed `load_test.py` / `load_sweep.py` throughput denominator (`wall_s` vs nominal `seconds`, `goodput_rps` = `<=250 ms`); fixed `vec_cache` check-then-use eviction gap & hit double-counting via atomic `EncoderService.encode_query_and_docs()`; fixed `overload.py` lock/accounting bugs; added 14 new tests; merged Adwika's `4cd1549` (`contains_superseded` + 1 test → **51 tests**); set `overload_policy="off"` in `test_parallel_assistants_and_session_isolation` (tests isolation, not shedding); ran real `bge` LoCoMo study (383q, bootstrap 95% CIs, strict) and real `bge` load sweep (`shed` vs `off`, 36 runs, `>=1000` samples/point). |

---

## 2. Measured results (with caveats)

### A. Test suites
- Unmodified `feature/v03-stage-e` (`23041bf`), `EMBEDDER=hash`: **36 passed** in 24.06s.
- Unmodified `feature/v03-stage-e` (`23041bf`), `EMBEDDER=bge` (`HF_HUB_OFFLINE=1`): **1 failed, 35 passed** in 225.53s (`test_parallel_assistants_and_session_isolation` received HTTP `503` when 20 concurrent cold `hybrid` requests hit default `OVERLOAD_POLICY=shed` with `encoder_workers=1, encoder_max_wait_ms=200`).
- `v03-verify`, `EMBEDDER=hash`: **51 passed** in 8.48s (includes 14 new tests in `test_load_reporting.py`, `test_cache_race.py`, `test_v03_features.py`, plus `test_current_only_excludes_merged_chunk_containing_superseded_message` from `4cd1549`).
- `v03-verify`, `EMBEDDER=bge` (`HF_HUB_OFFLINE=1`), `tests/test_concurrency.py` (with `overload_policy="off"`): **1 passed** in 21.33s.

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
- **Cool run, one worker, laptop CPU, in-process generator (`rep=0`, `shed`):** ceiling is **~34–35 rps** (~46–48% of encode-only ceiling), with `all p99` **under 250 ms up to 35 rps** (`10–35 rps`: `1000/1000` served, `p50 = 31–38 ms`, `p99 = 54–93 ms`; `25 rps`: `999` served / `1` shed, `p99 = 155 ms`), and **~31.9 rps goodput at 40 rps** (`849` served / `151` shed, `all p99 = 297 ms`).
- **3-repeat medians (actual `wall_s`) — thermal-throttling caveat:**
  - `shed`: `all p50` **25–39 ms**, `all p99` **68–389 ms**, `goodput` **20.0 rps @ 20 offered, 24.6 rps @ 25 offered, 17.4 rps @ 30 offered, 2.4 rps @ 35 offered, 3.0 rps @ 40 offered**. **The 3-repeat medians for `shed` at 35 and 40 rps (`2.4` and `3.0 rps`) are thermal-throttling artifacts, NOT system capacity** (the numbers are non-monotonic across repeats because laptop CPU throttled during `rep=1` and `rep=2` of the 45-min continuous run). `shed` adapted automatically to keep latency bounded.
  - `off`: collapsed at **every** offered rate — `all p50` **5.6–42.3 s**, `all p99` **27.7–73.2 s**, `goodput` **0.0–0.5 rps**.
  - **Comparison to v0.2 (`671 s` p50 / `676 s` p99 at 40 rps):** Qualitatively **reproduced** (unbounded queueing, zero shedding, `0.0 rps` goodput at 40 rps); quantitatively **~9× smaller** (`42.3 s / 73.2 s` median) due to `write_rps=0`, WAL/`skey`/`query_pool` already active even in `off`, 1,000 vs 1,200 requests, and faster CPU (`13.6 ms` encode).
- **In-process caveat:** the load generator runs **in the same process as the server** (in-process ASGI). Always label the clean capacity figure as **"cool run, one worker, laptop CPU, in-process generator"** — not external network throughput.
- **Caveat on earlier `feature/v03-stage-e` sweeps (`overload_sweep_sim_*.json`):** Those runs used `EMBEDDER=sim` (**simulated** 25 ms sleep) and divided throughput by nominal `seconds` (8.0) instead of `wall_s`.

### D. Merged-chunk validity (`4cd1549`, merged at `3d10bda`) — `contains_superseded`
- `RetrievedItem.contains_superseded: bool = False` flags any chunk whose `covered_message_ids` includes a superseded message (`SQLiteStore.get_chunks()`).
- **Caveats:**
  1. `validity="current_only"` drops merged chunks with `contains_superseded=True` — **including the newer, valid anchor message itself** (e.g., `flight_new#m3` merges `[flight_old, flight_new]`, so `current_only` returns no `flight_new` result, as asserted in `test_current_only_excludes_merged_chunk_containing_superseded_message`).
  2. `prefer_current` still only demotes on anchor `superseded`, not `contains_superseded`.
  3. Buffered chunks do not populate `contains_superseded`.
  4. `chunk_strategy="message"` + `EMBED_CONTEXT=1` avoids mixing superseded and current messages in one chunk while beating `merged_w3` on LoCoMo strict R@5/NDCG@5 at 2.7× fewer tokens.
  5. `app/storage/sqlite_store.py` in `4cd1549` includes ~550 lines of formatting diff; no unrelated behavioural changes were found.

### E. Earlier v0.2 capabilities retained (`main`)
- **Read-your-writes buffer (`fresh_bge_*`, 30 pending):** keyword 100% found on vs 0% off (50–500 ms injected delay); paraphrase at 150 ms: 73% on.
- **Staleness (`seq_f40_*`, 6 queries, oracle labels):** `validity=include` stale@k = 1.00; `prefer_current` = 0.00.

---

## 3. What is NOT established (do not claim)
- Production / network-level latency or throughput (all load tests were in-process ASGI on one laptop CPU that throttled during `rep=1/2`; quote the clean ceiling strictly as *"cool run, one worker, laptop CPU, in-process generator"*).
- Freshness lag under concurrent writes + overload on `v0.3` (`write_rps=0` in Task 6).
- Automatic supersession detection (all labels are explicit/oracle).
- Answer-level RAG quality (no LLM judge yet; OpenAI/Anthropic providers untested).
- Multi-domain / LongMemEval / large sequential-chain evaluation (`>= 50` chains with two labellers).
- Research novelty claim (literature review in `docs/NOVELTY_CHECKLIST.md` is still incomplete).
- `TORCH_NUM_THREADS` / `ENCODER_WORKERS` tuning or ONNX INT8 speedup.

---

## 4. Next steps
1. Decide behaviour of `contains_superseded` under `current_only` on merged chunks (keep dropping the anchor, rebuild/strip superseded turns inside merged chunks, or make `message` + `EMBED_CONTEXT=1` the default) and consider single-flight coalescing of identical concurrent cold query encodes.
2. Run external `k6`/`wrk2` load sweep against `uvicorn` on a cooled/pinned host with `write_rps > 0`, sweeping `TORCH_NUM_THREADS` and `ENCODER_WORKERS`, plus `method=ladder`.
3. Add `msg_ctx1` to the RRF grid and test an alternative encoder (e.g., `bge-base` / `e5-small-v2`).
4. Build LongMemEval knowledge-update eval, `>= 50` sequential chains, and an answer-level LLM judge.
5. Resolve open mentor questions in `docs/OPEN_QUESTIONS.md` and complete `docs/NOVELTY_CHECKLIST.md`.
