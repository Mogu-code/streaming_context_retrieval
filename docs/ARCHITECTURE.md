# Architecture (v0.3)

Modular monolith: one FastAPI process, asyncio, bounded thread pools (`query_pool`, `ingest_pool`), and a bounded `EncoderService`.
v0.3 builds directly on v0.2 (which adopted selected parts of the "v7" design behind ablation switches) by adding overload control,
per-thread SQLite WAL readers, indexed FTS5 session filtering, UTC pushed-down filters, context-window embedding, and a query/doc vector cache.
See `V7_GAP_ANALYSIS.md` for what was adopted/deferred from v7.

```mermaid
flowchart LR
  subgraph W[Write lane]
    G[Gateway REST / WS<br/>size check, arrival clock,<br/>stable message_id, seq] --> LOG[(SQLite WAL messages<br/>writer lock + per-thread readers,<br/>UTC ts, supersedes, tombstones)]
    LOG --> Q[[asyncio queue<br/>non-blocking retry backoff]]
    Q --> CH[Chunker<br/>message | merged<br/>optional EMBED_CONTEXT]
    CH --> PG{PriorityGate<br/>low priority: ingest}
    PG --> EN[EncoderService<br/>ENCODER_WORKERS slots]
    EN --> QD[(Qdrant local or server<br/>dense + payload filter)]
    CH --> FTS[(SQLite FTS5<br/>indexed skey + BM25)]
    QD --> WM[Watermark<br/>highest seq with all<br/>earlier turns indexed]
    FTS --> WM
  end
  subgraph R[Read lane]
    RQ[/retrieve or /rag/query<br/>ArrivalClockMiddleware stamps t_arrival/] --> RT{Router<br/>chat fits prompt?}
    RT -- yes --> FULL[Whole live chat]
    RT -- no --> CTX[Contextualizer]
    CTX --> CA{Response LRU cache<br/>key incl. session ver + RRF weights}
    CA -- miss --> T0[T0 sparse skey + buffer keyword<br/>query_pool]
    CA -- miss --> VC{Atomic vector cache lookup<br/>query + buffered docs}
    VC -- hit --> T1[T1 dense + buffer cosine -> weighted RRF]
    VC -- miss --> PG2{PriorityGate + admission<br/>high priority: query<br/>EWMA delay & deadline check}
    PG2 -- shed --> SHED[Overloaded -> HTTP 503 + Retry-After<br/>ladder degrades to lexical-only]
    PG2 -- admit --> EN
    EN --> T1
    T0 --> T1
    T1 --> T2[T2 rerank<br/>only if top results close]
    T2 --> T3[T3 dedup, validity, filters]
    T3 --> AG[Evidence / context aggregator<br/>budget, chronological, superseded tagged]
    FULL --> LLM
    AG --> LLM[Generator provider]
  end
  LOG -. pending rows = buffer .-> T0
  LOG -. pending rows = buffer .-> VC
  QD -.-> T1
  FTS -.-> T0
  WM -. returned with every result .-> T3
```

## v0.3 Overload Control & Read/Write Isolation
| Component | Mechanism | Behaviour / Switch |
|---|---|---|
| `ArrivalClockMiddleware` | Pure-ASGI middleware stamping `scope["state"]["t_arrival"]` (`perf_counter`) | Every deadline and `queue_wait_ms` counts from request arrival, including event-loop / thread-pool wait |
| `EncoderService` | Bounded `ThreadPoolExecutor(ENCODER_WORKERS)` + EWMA delay-based admission control | Admits a query encode only if expected queueing delay `<= ENCODER_MAX_WAIT_MS` (and `now + est_wait + ewma <= deadline` for deadline calls). `ENCODER_QUEUE_MAX` is a hard backstop. `OVERLOAD_POLICY=shed` (default) or `off` (legacy unbounded) |
| `PriorityGate` | Condition-variable gate shared by query and ingest lanes | Queries wait only for a free slot; ingest also waits while any query is waiting (non-preemptive: at most one in-flight ingest call delays a query) |
| Work expiry | Pre-execution deadline checks (before and after acquiring `PriorityGate`) | Queued encodes whose deadline already passed raise `Expired` and are skipped instead of wasting encoder time |
| `503` + `Retry-After` | Exception handler for `Overloaded` in `app/main.py` | `dense`/`hybrid` return HTTP `503` (`{"detail":"overloaded","reason":...}`) with `Retry-After`; `method=ladder` degrades to lexical-only (`degraded=true`, `shed_reason` set) |
| Atomic vector cache | `EncoderService.encode_query_and_docs()` does a single-pass `lookup_cached_vectors()` | Hits return already-fetched vectors immediately without queuing or double-counting; misses always go through `run_query()` (eliminates the check-then-use eviction gap) |
| Dedicated thread pools | `query_pool` (`QUERY_THREADS=4`) and `ingest_pool` (`INGEST_THREADS=2`) | SQLite/Qdrant lookups never run on the event loop or share asyncio's default executor |
| SQLite WAL + FTS5 `skey` | Writer lock + per-thread reader connections; indexed `skey` column in `chunks_fts`; UTC epoch `ts` | Readers never block on writer lock; FTS5 restricts session inside the inverted index; filters pushed down into SQL/Qdrant |
| Context-window embedding | `EMBED_CONTEXT=N` prepends previous `N` turns to `embed_text` only | Chunk `content` and `covered_message_ids` stay strictly per-message; buffered turns use the same context rule |

Deadline: `method=ladder` abandons a stage that misses the remaining budget (measured from `t_arrival`) and returns the best earlier result with `degraded=true`, `shed_reason`, and completed `stages`. `method=hybrid` has no deadline (used for quality measurements).

## What v0.2 added over v0.1
| Capability | Mechanism | Switch |
|---|---|---|
| Read-your-writes | Messages stored but not yet indexed ("buffer") are searched: encoded with the query and scored by cosine, plus keyword overlap as a small RRF ranking | `use_buffer` (request), `BUFFER_MAX` |
| Freshness contract | `watermark` = largest seq with every earlier message indexed/deleted (correct under out-of-order worker completion) | always on |
| Validity (supersession) | Client may label `supersedes: [earlier ids]`; superseded messages are demoted/dropped/tagged | `validity` = include / prefer_current / current_only |
| Deletion | `DELETE /sessions/{id}/messages/{mid}` tombstone: removed from FTS, Qdrant, buffer; merged chunks rebuilt without it | endpoint |
| Deadline ladder | T0 sparse+buffer → T1 dense+RRF → T2 conditional rerank → T3 dedup/validity | `method=ladder`, `DEADLINE_MS` |
| Router | If the whole live chat fits `(MODEL_CONTEXT_TOKENS − PROMPT_RESERVE_TOKENS) × ROUTER_THRESHOLD`, send it whole; else retrieve | `/rag/query` `chat_mode` = retrieve / auto / full |
| Fair merged-chunk scoring | chunks carry `covered_message_ids`; harness scores coverage | `--scoring covered|strict` |
| Better sparse query | stop-words removed from the FTS query | always on |

## Properties kept from v0.1
Incremental (only the new message is chunked/embedded) · idempotent (unique `(session, message_id)`, deterministic Qdrant IDs, delete+insert FTS rows, 409 on conflicting reuse or reusing a deleted ID) · durable-first (message committed before queueing; retries with non-blocking backoff; crash resume with configurable `RETRY_FAILED_ON_START`) · session isolation (every index query filtered by `session_id`/`skey`; tested) · parallel assistants (read-only access to shared indexes; `query_id`/`assistant_id` echoed; no assistant-to-assistant communication).

## Deliberately NOT built (yet)
Hot in-memory tier · INT8/ONNX encoder · partial-query retrieval while typing · trust classes/visibility labels · automatic supersession detection · outbox/CDC · LLM-based query rewriting · single-flight coalescing of identical concurrent cold query encodes.

## Known limits
Single process; embedded Qdrant is single-process and serialises searches under a lock (optional `QDRANT_URL` enables server mode); running encoder threads cannot be preempted (only queued ones are skipped); `PriorityGate` has no aging so continuous heavy query load can starve ingest; `ewma_s` starts at `0.0` (cold-start bursts admit until the first encode finishes) and mixes ingest batch durations with single-query durations; per-thread SQLite reader connections are not explicitly closed in `close()`; supersession labels are explicit; no auth/rate limiting/retention policy; `late` queue-wait shedding runs before response-cache lookup.
