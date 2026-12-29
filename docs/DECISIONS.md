# Decision log
| ID | Decision | Why | Revisit when |
|---|---|---|---|
| D1 | Modular monolith | Simplicity; no measured need for distribution | Throughput tests show saturation |
| D2 | SQLite for raw messages + FTS5/BM25 | Zero-ops, transactional, `bm25()` built in | Write contention or multi-node |
| D3 | Qdrant embedded/local mode | No server for demos; same client API as server | Multi-process/scale-out (move to Qdrant server; also enables payload indexes) |
| D4 | Default embedder `hash` (offline lexical hashing) | Sandbox cannot download models; keeps demo/tests offline. `EMBEDDER=bge` selects BAAI/bge-small-en-v1.5 (code written, **untested here**) | First action on a networked machine: run tests/eval with `bge` |
| D5 | RRF k=60, candidates = 4×top_k | Common default; no calibration needed | Ablation |
| D6 | Dedup results by source message | Callers expect evidence per message | If multi-chunk evidence matters |
| D7 | `session_id` only in URL for message ingest | Prevents body/URL mismatch leaking across sessions | — |
| D8 | Cache key includes indexed-message count | Correct invalidation without TTL | Large sessions (count is O(1) per session query today; fine) |
| D9 | Default LLM provider `extractive` | Demo must not need a key | — |
| D10 | Providers via raw `httpx`, not SDKs | Fewer dependencies; **OpenAI/Anthropic paths untested** (no key/network) | Before relying on them |
| D11 | Adopt buffer, watermark, validity labels, tombstones, ladder, router **behind switches**; defer hot tier, INT8 ONNX, partial-query retrieval, trust classes | They fix measured/stated problems and can be ablated; the deferred ones lack evidence of need (or already exist in the literature) | After E5/E9 |
| D12 | Buffer dense scoring: encode query + buffered turns in ONE encoder call, merge into dense candidates by cosine; keyword overlap enters RRF as a small ranking | Same scoring function as the index = principled merge; no extra round trip | If buffer size grows (cost is batch growth) |
| D13 | Supersession uses explicit client labels (`supersedes`) | Automatic same-fact detection is a research problem (StaleBench, MemStrata); labels give an upper-bound baseline | When a detector exists |
| D14 | Cache key includes a per-session version bumped on arrival, index completion, supersession, deletion | Buffer/validity make results depend on pending state, not just indexed count | Multi-process deployment (version is in-memory) |
| D15 | `method=ladder` is never cached and not used for quality measurement; `hybrid` is | Deadline results are time-dependent | — |
| D16 | Eval scoring is novelty-aware and defaults to `covered`; always report `strict` too | Overlapping merged chunks double-counted evidence (NDCG>1 bug) | — |
| D17 | Embedders are process-wide singletons (cached in `make_embedder`) | Avoid reloading bge per app (tests took 83 s); tests that patch `embed` must restore it | — |
| D18 | Bounded `EncoderService` with EWMA delay-based admission control (`OVERLOAD_POLICY=shed` default; `off` kept for baseline comparison) | Count-only bounds shed cheap bursts; delay-based bounds adapt to real encoder speed and prevent unbounded queueing collapse | When moving to batched GPU serving or INT8 ONNX |
| D19 | `ArrivalClockMiddleware` stamps `t_arrival` at ASGI entry; deadlines and `queue_wait_ms` count from arrival | Starting the deadline at handler entry hid queue time under overload | — |
| D20 | `PriorityGate` prioritizes query encodes over ingest encodes (non-preemptive) | Protects read-lane tail latency from background write bursts | If write starvation appears under sustained heavy reads (add aging) |
| D21 | Single-pass `EncoderService.encode_query_and_docs()` replaces `cache_covers()` + inline `_encode_sync()` | Fixes check-then-use eviction gap (which could run `embed()` directly on the event loop bypassing admission control) and double-counted `vec_cache.hits` | — |
| D22 | SQLite WAL with per-thread reader connections + indexed FTS5 `skey` column + UTC epoch `ts` | Readers never block on writer lock; session filtering moves inside FTS5 inverted index; naive/aware timestamp `TypeError` eliminated | Multi-process/scale-out |
| D23 | Embedder signature stored in SQLite `meta` table; refuse to open mismatched index | Prevents silently querying garbage vectors across different models/dimensions | — |
| D24 | `load_test.py` reports `served_rps` and `goodput_rps` (HTTP 200, non-degraded, `<= 250 ms` from scheduled time) divided by actual `wall_s`; old nominal-seconds metrics renamed `legacy_*_per_nominal_s` | Nominal `seconds` overstates throughput whenever overloaded runs spill past the scheduled window (e.g. `sim` `policy=off` at 80 rps took 18.49 s for 8 s offered) | — |
| D25 | `EMBED_CONTEXT` embeds previous N turns into the vector while keeping chunk content and `covered_message_ids` strictly per-message | Separates context-aware semantic representation from lenient multi-message coverage scoring | Revisit after LoCoMo `conv0–conv2` strict study |
