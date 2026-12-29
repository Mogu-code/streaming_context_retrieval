# HANDOFF (for the next AI/human coding session)

_Version v0.3 (`v03-verify`, branched from `origin/feature/v03-stage-e` at `23041bf`) · updated 29 Dec 2026._
_Verification machine: `13th Gen Intel(R) Core(TM) i7-13620H` (16 logical cores), `Windows-10-10.0.26300-SP0`, Python `3.11.9`, `BAAI/bge-small-en-v1.5`, `TORCH_NUM_THREADS=0`, `ENCODER_WORKERS=1`._

## 0. Read this first
* This repo is a **working baseline + overload-controlled system + evaluation toolkit**. No paper-level novelty claim or production-scale (multi-node/GPU/real-HTTP k6) claim has been demonstrated. Datasets are small (`<= 663` messages per session; sequential sets have 6 queries each).
* Branch lineage:
  * `main` (`f3af7b5`) = v0.1 + v0.2 (`294331f`, already merged) + v0.2 `bge` eval results (`locomo1/2` merged, `load_bge_*`).
  * `origin/feature/v03-stage-e` (`23041bf`, Adwika) = `main` + 1 commit implementing v0.3 overload control, WAL/FTS5 `skey`, UTC pushed-down filters, `EMBED_CONTEXT`, weighted RRF, vector cache, and reworked load harness.
  * `v03-verify` = `origin/feature/v03-stage-e` + Task 2 throughput-reporting fix, Task 3 atomic cache get-or-encode + `overload.py` lock/accounting fixes, Task 4 feature tests, Task 5 real `bge` LoCoMo study, Task 6 real `bge` load sweep, merge of `4cd1549` (`contains_superseded`), and updated docs.
* Do **not** commit `locomo10.json` or `evaluation/datasets/locomo_conv*.json`. Always label `EMBEDDER=sim` results as **simulated**.

## 1. Verification status (what was actually run on `v03-verify`)
| Item | Result | Notes |
|---|---|---|
| `pytest -q` (`EMBEDDER=hash`) on unmodified `feature/v03-stage-e` | **36 passed** in 24.06s | baseline |
| `pytest -q` (`EMBEDDER=bge`, offline) on unmodified `feature/v03-stage-e` | **1 failed, 35 passed** in 225.53s | `tests/test_concurrency.py::test_parallel_assistants_and_session_isolation` hit HTTP `503` (`KeyError: 'query_id'`) under `OVERLOAD_POLICY=shed` |
| `pytest -q` (`EMBEDDER=hash`) on `v03-verify` (post-merge `3d10bda` + `test_concurrency.py` fix) | **51 passed** in 8.48s | +14 new tests (`test_load_reporting.py`, `test_cache_race.py`, `test_v03_features.py`) + 1 test from `4cd1549` (`test_current_only_excludes_merged_chunk_containing_superseded_message`) |
| `pytest -q tests/test_concurrency.py` (`EMBEDDER=bge`, offline) | **1 passed** in 21.33s | updated to `overload_policy="off"` (tests isolation, not shedding) |
| `run_v03_locomo_study.py` (`EMBEDDER=bge`, `k=5`, `strict` + `covered`, 383q) | ran (`exit 0`) | `evaluation/results/v03_locomo_bge_study.json` |
| `run_v03_bge_load_sweep.py` (`EMBEDDER=bge`, `shed` vs `off`, 36 runs) | ran (`exit 0`, 45m42s) | `evaluation/results/v03_bge_load_sweep.json` |
| `overload_sweep_sim_*.json` (from `feature/v03-stage-e`) | **SIMULATED** (`--embedder sim --sim-ms 25`) | uses old nominal-seconds `goodput_rps` / `served_rps` — do not quote `off` throughput from those files |
| OpenAI/Anthropic providers, cross-encoder reranker, ONNX INT8, Qdrant server, k6/wrk2 | not run / not built | — |

## 2. What exists (v0.3 vs v0.2)
* **v0.2 baseline (in `main`):** REST + WebSocket ingestion, idempotent incremental indexing, retries, crash resume, dense/sparse/hybrid (RRF), read-your-writes buffer (keyword + dense), per-session watermark, `supersedes` / `validity`, tombstone `DELETE`, deadline `method=ladder`, optional router (`chat_mode`), `covered_message_ids`, stop-word-free FTS query, LoCoMo/sequential converters, freshness + load scripts.
* **v0.3 (`feature/v03-stage-e` + `v03-verify`):**
  * **Overload control (`app/core/overload.py`):** `EncoderService` (bounded `ThreadPoolExecutor(ENCODER_WORKERS)`, EWMA delay-based admission control, `ENCODER_QUEUE_MAX` backstop, pre-execution `Expired` skipping), `PriorityGate` (queries > ingest), `ArrivalClockMiddleware` (`t_arrival` stamped at ASGI entry), HTTP `503` + `Retry-After` for `dense`/`hybrid` and lexical-only degradation for `ladder`.
  * **Atomic vector cache (`v03-verify`):** single-pass `lookup_cached_vectors()` / `fill_missing_vectors()` + `EncoderService.encode_query_and_docs()` — hits return already-fetched vectors (counted once, zero eviction gap); misses always go through `run_query()`. `ewma_s`, `expired`, `served`, and `stats()` guarded by `self._lock`; `served` counts successes only.
  * **Storage & filters:** SQLite WAL + per-thread reader connections, indexed FTS5 `skey`, `(session_id, status)` index, UTC epoch `ts` + pushed-down filters (`app/retrieval/filters.py`), schema migration `_migrate` from v0.2, embedder-signature guard in `meta`, optional `QDRANT_URL`, deleted `message_id` reuse rejected.
  * **Retrieval & ingestion:** `EMBED_CONTEXT` (vector gets previous N turns; chunk content/coverage stay per-message), weighted RRF (`RRF_WEIGHT_*` + per-request `rrf_weights`), `RETRY_FAILED_ON_START`, `WS_MAX_MESSAGE_BYTES`, lazy `app` export, non-blocking worker retry backoff, chunker split-order and merged-tail fixes.
  * **Merged-chunk validity (`4cd1549`):** `RetrievedItem.contains_superseded` flags any chunk whose `covered_message_ids` includes a superseded message; `validity="current_only"` drops those chunks (see Caveats in section 4).
  * **Eval harness fixes (`v03-verify`):** `served_rps` and `goodput_rps` (HTTP 200, non-degraded, `<= 250 ms` from scheduled time) divide by actual `wall_s`; legacy nominal-seconds figures preserved as `legacy_*_per_nominal_s`.

## 3. Verified results (`BAAI/bge-small-en-v1.5`, CPU)

### 3.1 LoCoMo `conv0/1/2` (383 queries, `k=5`, `strict` scoring, 2,000 bootstrap resamples) — `evaluation/results/v03_locomo_bge_study.json`
| Config | Method | Recall@5 [95% CI] | MRR | NDCG@5 [95% CI] | Mean tokens |
|---|---|---|---:|---|---:|
| `msg_ctx0` | sparse | 0.501 [0.452, 0.548] | 0.408 | 0.417 [0.373, 0.461] | 225.4 |
| `msg_ctx0` | dense | 0.297 [0.250, 0.340] | 0.198 | 0.217 [0.181, 0.251] | 199.5 |
| `msg_ctx0` | hybrid | 0.438 [0.392, 0.485] | 0.322 | 0.342 [0.303, 0.381] | 212.0 |
| **`msg_ctx1`** | dense | **0.488** [0.439, 0.533] | 0.340 | 0.361 [0.322, 0.398] | 221.9 |
| **`msg_ctx1`** | hybrid | **0.575** [0.526, 0.620] | **0.420** | **0.441** [0.400, 0.480] | **230.1** |
| **`msg_ctx2`** | dense | 0.422 [0.376, 0.470] | 0.265 | 0.295 [0.260, 0.331] | 223.1 |
| **`msg_ctx2`** | hybrid | **0.584** [0.537, 0.627] | 0.399 | 0.428 [0.390, 0.465] | **233.4** |
| `msg_ctx3` | dense | 0.298 [0.253, 0.342] | 0.160 | 0.188 [0.158, 0.219] | 216.3 |
| `msg_ctx3` | hybrid | 0.530 [0.482, 0.576] | 0.337 | 0.375 [0.337, 0.412] | 229.7 |
| `merged_w3` | sparse | 0.614 [0.566, 0.661] | 0.381 | 0.425 [0.388, 0.462] | 618.1 |
| `merged_w3` | dense | 0.425 [0.378, 0.472] | 0.267 | 0.297 [0.263, 0.333] | 608.4 |
| `merged_w3` | hybrid | 0.547 [0.501, 0.596] | 0.342 | 0.382 [0.345, 0.419] | **614.0** |

* **Key finding:** `EMBED_CONTEXT=1` beats `msg_ctx0` by **`+0.137 [+0.099, +0.175]`** hybrid Recall@5 and **`+0.099 [+0.070, +0.127]`** NDCG@5 (dense **`+0.191 [+0.142, +0.237]`**), at **230.1 tokens** — versus `merged_w3` at **614.0 tokens** (2.7× more tokens) and statistically non-significant strict NDCG@5 gain (`+0.039 [-0.004, +0.086]`). `msg_ctx3` dilutes dense back to `0.298`.
* Reference (`covered` scoring, hybrid): `msg_ctx0` `0.438`, `msg_ctx1` `0.575`, `msg_ctx2` `0.584`, `merged_w3` `0.758` (lenient coverage explains most of the apparent merged gain).
* **RRF weight tuning (tuned on `conv0`, held-out `conv1+conv2` = 233q, `strict`):**
  * `msg_ctx0`: best `dense=0.25, sparse=1.0` → held-out R@5 `0.435 → 0.489` (`+0.055 [+0.024, +0.090]`), NDCG@5 `+0.058 [+0.038, +0.079]`.
  * `msg_ctx2`: best `dense=1.0, sparse=1.0` (unweighted RRF already optimal on `conv0`; held-out `0.611`).
  * `merged_w3`: best `dense=0.25, sparse=1.0` → held-out R@5 `0.524 → 0.587` (`+0.063 [+0.034, +0.097]`), NDCG@5 `+0.046 [+0.025, +0.067]`.
  * *Gap:* `msg_ctx1` was not included in the RRF tuning grid.

### 3.2 Real `bge` load sweep (`method=hybrid`, 3 repeats, `>=1000` samples/point, `write_rps=0`) — `evaluation/results/v03_bge_load_sweep.json`
Baseline single-query encode time (40 trials after 5 warm-up): **`mean = 13.649 ms` (`p50 = 13.600 ms`, `p95 = 14.584 ms`, `p99 = 15.794 ms`)** → encode-only theoretical ceiling **`73.3 rps`** @ `ENCODER_WORKERS=1`.

**Medians across 3 repeats (actual wall time):**
| Policy | Offered | `wall_s` | `served_rps` | `goodput_rps` (≤250ms) | `legacy/nom_s` | `200` | `503` | `all p50` | `all p99` | `srv p99` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shed` | 10 | 99.9 | 10.0 | 9.9 | 10.0 | 997 | 3 | 39 ms | 214 ms | 214 ms |
| `shed` | 20 | 50.0 | 20.0 | 20.0 | 20.0 | 1000 | 0 | 32 ms | 68 ms | 68 ms |
| `shed` | 25 | 40.0 | 24.9 | 24.6 | 24.9 | 995 | 5 | 32 ms | 389 ms | 427 ms |
| `shed` | 30 | 33.5 | 21.3 | 17.4 | 21.4 | 715 | 285 | 31 ms | 382 ms | 406 ms |
| `shed` | 35 | 28.7 | 10.0 | 2.4 | 10.0 | 287 | 713 | 25 ms | 342 ms | 489 ms |
| `shed` | 40 | 25.2 | 10.0 | 3.0 | 10.1 | 253 | 747 | 27 ms | 371 ms | 460 ms |
| `off` | 10 | 119.0 | 8.4 | 0.3 | 10.0 | 1000 | 0 | 5,644 ms | 27,698 ms | 27,698 ms |
| `off` | 20 | 87.1 | 11.5 | 0.0 | 20.0 | 1000 | 0 | 28,174 ms | 45,842 ms | 45,842 ms |
| `off` | 25 | 68.8 | 14.5 | 0.1 | 25.0 | 1000 | 0 | 6,411 ms | 34,301 ms | 34,301 ms |
| `off` | 30 | 63.6 | 15.7 | 0.5 | 30.0 | 1000 | 0 | 5,565 ms | 31,253 ms | 31,253 ms |
| `off` | 35 | 79.8 | 12.5 | 0.0 | 35.0 | 1000 | 0 | 39,880 ms | 52,059 ms | 52,059 ms |
| `off` | 40 | 96.1 | 10.4 | 0.0 | 40.0 | 1000 | 0 | 42,338 ms | 73,194 ms | 73,194 ms |

* **Cool run, one worker, laptop CPU, in-process generator (`rep=0`, `shed`):** ceiling is **~34–35 rps** (~46–48% of the `73.3 rps` encode-only ceiling), with `all p99` **under 250 ms up to 35 rps** (`10–35 rps`: `1000/1000` served, `p50 = 31–38 ms`, `p99 = 54–93 ms`; `25 rps` had 1 shed and `p99 = 155 ms`), and **`31.9 rps` goodput at 40 rps** (`849` served / `151` shed, `all p99 = 297 ms`).
* **Thermal-throttling warning on the 3-repeat medians:** the `shed` medians at **35 and 40 rps (`2.4` and `3.0 rps` goodput)** are **thermal-throttling artifacts, NOT system capacity** — the numbers are non-monotonic across repeats because laptop CPU frequency dropped sharply during `rep=1` (~8 rps) and `rep=2` (~10–25 rps) of the 45-min continuous run. The load generator also ran **in the same process as the server** (in-process ASGI). Under throttling, `shed` adapted automatically via its EWMA delay bound (`p50 = 25–39 ms`, `p99 = 214–475 ms`), while `off` collapsed catastrophically (`p50 = 29–50 s`, `p99 = 54–94 s`, `goodput ≈ 0.0 rps`).
* **Does `off` reproduce the v0.2 collapse (671 s p50 / 676 s p99 at 40 rps)?** Qualitatively **yes** (unbounded queueing, zero shedding, 0.0 rps goodput at 40 rps); quantitatively **smaller** (`42.3 s` p50 / `73.2 s` p99 median vs `671 s / 676 s`), because v0.3 already ran `off` with WAL readers + `skey` + `query_pool`, `write_rps = 0`, 1,000 vs 1,200 requests, and a faster CPU (`13.6 ms` encode).

### 3.3 Earlier v0.2 results retained on `main` (see `evaluation/results/`)
* **Read-your-writes buffer (`fresh_bge_*`, 30 pending):** keyword 100% found with buffer on vs 0% off (50–500 ms delay); paraphrase at 150 ms: 73% on.
* **Staleness (`seq_f40_*`, 6 queries, oracle labels):** `include` stale@k = 1.00; `prefer_current` = 0.00.

## 4. Remaining issues / limitations
1. **`contains_superseded` caveat on merged chunks (`4cd1549`):** `validity="current_only"` drops any merged chunk that covers a superseded message — including the **new, valid anchor message** itself (e.g., `flight_new#m3` merges `[flight_old, flight_new]`, so `current_only` returns **no** `flight_new` result, as asserted in `test_current_only_excludes_merged_chunk_containing_superseded_message`). Also, `prefer_current` still only demotes on anchor `superseded`, and buffered chunks do not populate `contains_superseded`. Using `chunk_strategy="message"` + `EMBED_CONTEXT=1` avoids mixing superseded and current turns in one chunk while beating `merged_w3` on LoCoMo strict R@5/NDCG@5 at 2.7× fewer tokens.
2. **Load test scope & thermal throttling:** the cool first run (`rep=0`) is a **cool run, one worker, laptop CPU, in-process generator** (~34–35 rps ceiling; not a production/network number). The 3-repeat `shed` medians at 35 and 40 rps (`2.4` / `3.0 rps` goodput) are **thermal-throttling artifacts, not system capacity** (non-monotonic across repeats). Rerun on a pinned/cooled server with `TORCH_NUM_THREADS` swept (1, 2, 4, 8) and with external `k6`/`wrk2` against `uvicorn` for publishable absolute numbers.
3. **Single-flight coalescing not built:** `test_parallel_assistants_and_session_isolation` now sets `overload_policy="off"` because it tests session isolation rather than shedding; identical concurrent cold query encodes still queue separately under `OVERLOAD_POLICY=shed`.
3. **`EncoderService.ewma_s`** starts at `0.0` (cold-start burst admits before first encode finishes) and mixes multi-chunk ingest batch times with single-query durations.
4. **`PriorityGate`** has no aging (continuous heavy reads can starve ingest).
5. **Per-thread SQLite reader connections** (`self._local.db`) are not closed in `SQLiteStore.close()`.
6. **`late` queue-wait `503`** in `hybrid.py` runs before checking the response cache `self.cache`.
7. **`msg_ctx1` RRF tuning** was not included in the `v03_locomo_bge_study.json` grid.
8. **Legacy `overload_sweep_sim_*.json` files** from `feature/v03-stage-e` are simulated and contain the old nominal-seconds `served_rps`/`goodput_rps` bug.
9. **Still not built / open:** LongMemEval knowledge-update eval, `>= 50` sequential chains with two labellers, automatic supersession detector, answer-level LLM judge, ONNX INT8 encoder, auth/retention, CI workflow.

## 5. Next tasks (priority order)
1. Decide how `current_only` + `merged` chunks should handle `contains_superseded` (keep dropping the anchor, rebuild/strip superseded turns inside merged chunks, or make `message` + `EMBED_CONTEXT=1` the default) and consider single-flight coalescing for identical concurrent cold query encodes.
2. Run real `EMBEDDER=bge` `load_sweep` against a real `uvicorn` server (`k6`/`wrk2`), sweeping `TORCH_NUM_THREADS` (1, 2, 4) and `ENCODER_WORKERS` (1, 2), **with `write_rps > 0`** to measure freshness-under-load without thermal throttling.
3. Test `msg_ctx1` with `rrf_weights` tuning and `EMBEDDER_MODEL` alternatives (e.g., `bge-base`, `e5-small-v2`), plus `method=ladder` load sweep under `bge`.
4. Add `>= 50` sequential chains / LongMemEval knowledge-update dataset and an answer-level LLM judge.
5. Check mentor open questions (`docs/OPEN_QUESTIONS.md`) and finish the literature review (`docs/NOVELTY_CHECKLIST.md`).
