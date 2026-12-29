# Changelog

## v0.3 (`feature/v03-stage-e` + `v03-verify`, 29 Dec 2026) — overload control, storage scaling, context-window embedding
Added (`feature/v03-stage-e`):
- Overload control (`app/core/overload.py`): `EncoderService` with bounded `ThreadPoolExecutor(ENCODER_WORKERS)`, EWMA delay-based admission control (`ENCODER_MAX_WAIT_MS`), hard queue backstop (`ENCODER_QUEUE_MAX`), deadline-aware shedding and pre-execution work expiry (`Expired`), `PriorityGate` (queries prioritized over ingest), `ArrivalClockMiddleware` (`t_arrival` stamped at ASGI entry), and `OVERLOAD_POLICY=shed|off`.
- Dedicated thread pools (`query_pool`, `ingest_pool`), query + buffered-doc vector LRU cache (`QUERY_EMBED_CACHE`), `EMBEDDER_MODEL` / `EMBEDDER_QUERY_PREFIX` / `TORCH_NUM_THREADS`, `SimulatedEncoder` (`EMBEDDER=sim`), SQLite `meta` embedder-signature guard.
- SQLite WAL + per-thread reader connections, indexed FTS5 `skey` column, `(session_id, status)` index, UTC epoch `ts` column + schema migration (`_migrate`) from v0.2, pushed-down filters (`app/retrieval/filters.py`), optional `QDRANT_URL` server mode.
- Context-window embedding (`EMBED_CONTEXT`), configurable global & per-request RRF weights (`rrf_weights`), `RETRY_FAILED_ON_START`, `WS_MAX_MESSAGE_BYTES`, lazy `app` export in `app/main.py`.
- Reworked `evaluation/scripts/load_test.py` (seed burst drained before window, distinct queries by default, freshness-under-load probes) and added `evaluation/scripts/load_sweep.py` + `tests/test_v03_overload.py` (11 tests).

Changed / Fixed (`v03-verify`):
- Throughput reporting (`evaluation/scripts/load_test.py`, `load_sweep.py`): `served_rps` and `goodput_rps` (HTTP 200, non-degraded, `<= 250 ms` from scheduled time) now divide by actual `wall_s` instead of nominal `seconds`; old values preserved as `legacy_served_per_nominal_s` / `legacy_goodput_per_nominal_s`. Added `machine_info()`, `--min-samples`, `--repeats`, `--torch-threads`, `--timeout`.
- Cache check-then-use race & double-counting (`app/ingestion/embedder.py`, `app/core/overload.py`, `app/retrieval/hybrid.py`): replaced `cache_covers()` + inline `_encode_sync()` with single-pass `lookup_cached_vectors()` / `fill_missing_vectors()` and atomic `EncoderService.encode_query_and_docs()`. Eliminated direct event-loop `embed()` calls on eviction and stopped double-counting `vec_cache.hits`.
- `EncoderService` thread safety (`app/core/overload.py`): guarded `ewma_s`, `expired`, `served`, and `stats()` with `self._lock`; moved `self.served += 1` to `else` so `Expired`/failed calls are not counted as served.
- Tests added: `tests/test_load_reporting.py` (2 tests), `tests/test_cache_race.py` (3 tests), `tests/test_v03_features.py` (9 tests: `parse_filters` naive/aware + 422, `_migrate`, `EMBED_CONTEXT`, RRF weights, `QUERY_EMBED_CACHE=0`, `WS_MAX_MESSAGE_BYTES`, `RETRY_FAILED_ON_START`).
- Evaluation scripts added: `evaluation/scripts/run_v03_locomo_study.py` and `evaluation/scripts/run_v03_bge_load_sweep.py`.

Fixed in `feature/v03-stage-e`:
- Chunker sentence-splitting order bug and merged-chunk tail truncation (keeps newest message whole); non-blocking worker retry backoff; WebSocket send lock + SQLite off the event loop; rejects reusing deleted `message_id`.

Merged from `feature/v03-stage-e` (`4cd1549` -> `3d10bda`):
- `RetrievedItem.contains_superseded` (`app/schemas/retrieval.py`, `app/storage/sqlite_store.py`, `app/retrieval/hybrid.py`, `tests/test_buffer_validity.py`): flags chunks whose `covered_message_ids` include any superseded message; `validity="current_only"` excludes them. *Caveat:* on merged chunks this also drops the newer valid anchor message (e.g. `flight_new#m3`), `prefer_current` is unchanged, and buffered chunks do not populate `contains_superseded`. `chunk_strategy="message"` + `EMBED_CONTEXT=1` avoids mixing superseded and current turns.

Fixed in `v03-verify` (pre-merge):
- `tests/test_concurrency.py::test_parallel_assistants_and_session_isolation` sets `overload_policy="off"` because it tests session isolation rather than overload shedding (20 simultaneous cold `bge` `hybrid` encodes legitimately hit HTTP `503` under default shedding).

Tests: `EMBEDDER=hash` 36 -> **51 passed** (8.48s); `tests/test_concurrency.py` with `EMBEDDER=bge` (`HF_HUB_OFFLINE=1`) **1 passed** (21.33s). On unmodified `feature/v03-stage-e` (`23041bf`), `EMBEDDER=bge` gave 1 failed / 35 passed (`test_parallel_assistants_and_session_isolation` HTTP `503`).

## v0.2 (13 Dec 2026) — review of the v7 design + teammate add-on
Added: read-your-writes buffer (keyword + dense) · per-session watermark · `supersedes` validity labels and `validity` modes · DELETE tombstones
(incl. merged chunks) · `ladder` method with deadlines and conditional rerank · router (`chat_mode`) · `covered_message_ids` · stop-word-free FTS query ·
`/status` watermark/head_seq/deleted · open-loop load test · freshness (read-your-writes) experiment · stale@K metric · novelty-aware scoring ·
LoCoMo converter and sequential datasets (teammate) · `.env` loading · embedder singleton cache · progress bars off.
Changed: `recent` baseline now reads raw latest messages (zero index lag) instead of only indexed ones; cache key includes a session version;
merged chunks keep their covered-message list; eval default scoring is `covered`, novelty-aware.
Fixed: sparse query noise from stop-words; merged-chunk scoring bias; NDCG>1 double counting (found and fixed within this release); test that left a
patched embedder behind; missing `pytest-asyncio` (already in requirements.txt here; teammate's base lacked it).
Tests: 18 -> 25 (all pass with the hash embedder; bge run pending on the team's machine).
