# Architecture (v0.2)

Modular monolith: one FastAPI process, asyncio, a small worker pool. v0.2 = the v0.1 baseline plus the parts of the "v7" design that
fix problems we actually measured, each behind a switch so it can be ablated. See `V7_GAP_ANALYSIS.md` for what was adopted/deferred and why.

```mermaid
flowchart LR
  subgraph W[Write lane]
    G[Gateway REST / WS<br/>session check, stable message_id, seq] --> LOG[(SQLite messages<br/>durable log, status machine,<br/>supersedes / tombstones)]
    LOG --> Q[[asyncio queue + retry]]
    Q --> CH[Chunker<br/>message | merged<br/>covered_message_ids]
    CH --> EN[Encoder]
    EN --> QD[(Qdrant local<br/>dense)]
    CH --> FTS[(SQLite FTS5<br/>BM25)]
    QD --> WM[Watermark<br/>highest seq with all<br/>earlier turns indexed]
    FTS --> WM
  end
  subgraph R[Read lane]
    RQ[/retrieve or /rag/query<br/>session_id, query_id, assistant_id/] --> RT{Router<br/>chat fits prompt?}
    RT -- yes --> FULL[Whole live chat]
    RT -- no --> CTX[Contextualizer]
    CTX --> CA{LRU cache<br/>key incl. session version}
    CA -- miss --> T0[T0 sparse + buffer keyword]
    CA -- miss --> ENQ[Encode query + buffered turns<br/>one call]
    T0 --> T1[T1 dense + buffer cosine -> RRF]
    ENQ --> T1
    T1 --> T2[T2 rerank<br/>only if top results close]
    T2 --> T3[T3 dedup, validity, filters]
    T3 --> AG[Evidence / context aggregator<br/>budget, chronological, superseded tagged]
    FULL --> LLM
    AG --> LLM[Generator provider]
  end
  LOG -. pending rows = buffer .-> T0
  LOG -. pending rows = buffer .-> ENQ
  QD -.-> T1
  FTS -.-> T0
  WM -. returned with every result .-> T3
```
Deadline: `method=ladder` abandons a stage that misses the remaining budget (`DEADLINE_MS`, per-request `deadline_ms`) and returns the previous stage's result with `degraded=true` and the list of completed `stages`. `method=hybrid` has no deadline (use it for quality measurements).

## What v0.2 adds over v0.1
| Capability | Mechanism | Switch |
|---|---|---|
| Read-your-writes | Messages stored but not yet indexed ("buffer") are searched: encoded in the same encoder call as the query and scored by cosine (merged into dense candidates), plus keyword overlap as a small RRF ranking | `use_buffer` (request), `BUFFER_MAX` |
| Freshness contract | `watermark` = largest seq with every earlier message indexed/deleted (correct under out-of-order worker completion); returned in every retrieval/status/context | always on |
| Validity (supersession) | Client may label `supersedes: [earlier ids]`; superseded messages are demoted/dropped/tagged | `validity` = include / prefer_current / current_only |
| Deletion | `DELETE /sessions/{id}/messages/{mid}` tombstone: removed from FTS, Qdrant, buffer; merged chunks that contained the text are removed and neighbours re-chunked | endpoint |
| Deadline ladder | T0 sparse+buffer → T1 dense+RRF → T2 conditional rerank → T3 dedup/validity | `method=ladder`, `DEADLINE_MS` |
| Router | If the whole live chat fits `(MODEL_CONTEXT_TOKENS − PROMPT_RESERVE_TOKENS) × ROUTER_THRESHOLD`, send it whole; else retrieve | `/rag/query` `chat_mode` = retrieve / auto / full |
| Fair merged-chunk scoring | chunks carry `covered_message_ids`; harness scores coverage | `--scoring covered|strict` |
| Better sparse query | stop-words removed from the FTS query | always on |

## Properties kept from v0.1
Incremental (only the new message is chunked/embedded) · idempotent (unique `(session, message_id)`, deterministic Qdrant IDs, delete+insert FTS rows, 409 on conflicting reuse) · durable-first (message committed before queueing; retries with backoff; crash resume) · session isolation (every index query filtered by `session_id`; tested) · parallel assistants (read-only access to shared indexes; `query_id`/`assistant_id` echoed; no assistant-to-assistant communication).

## Deliberately NOT built (yet)
Hot in-memory tier (conversation indexes are small; query encoding dominates latency; tiering exists in the literature — see NOVELTY_CHECKLIST) · INT8/ONNX encoder (worth testing: encoding is the largest latency component) · partial-query retrieval while typing (exists in Stream RAG; optional) · trust classes/visibility labels · automatic supersession detection · outbox/CDC (single store, so the messages table is the log) · LLM-based query rewriting.

## Known limits
Single process; one SQLite connection under a lock; embedded Qdrant is single-process and serialises searches under a lock (limits concurrent dense throughput); filters are post-filters; supersession labels are explicit (oracle in the datasets); merged chunks blur validity (a chunk is valid iff its anchor message is); buffer dense scoring encodes raw message text (not merged text); no auth/rate limiting/retention policy; ladder cannot truly cancel a running encoder thread — it only stops waiting for it.
