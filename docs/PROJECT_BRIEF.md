# Project Brief — Streaming Context Retrieval for Real-Time User Interactions

**Duration:** 6 months · **Team:** 5 undergraduate students · **Domain:** RAG, conversational memory, IR, real-time systems.

## Problem
LLMs need relevant context to answer questions about long-running conversations. (1) Relevant facts may be buried dozens/hundreds of messages back: a sliding window loses them, the full transcript costs tokens and can hurt quality. (2) The conversation keeps changing, so new messages must become retrievable quickly **without re-processing the whole conversation**.

## Requirements from the worklet brief (targets to MEASURE, not claims)
| # | Requirement | Status |
|---|---|---|
| R1 | Streaming chunking + real-time vector indexing | MVP implemented |
| R2 | Hybrid dense + sparse retrieval | MVP implemented (RRF) |
| R3 | Retrieval latency < 250 ms | Not yet measured on real data/models |
| R4 | >= 20% retrieval-quality improvement | Metric undefined (see OPEN_QUESTIONS) |
| R5 | Three evaluation domains | Not started |
| R6 | 500–1,000 queries (count needs mentor confirmation) | Not started |
| R7 | FastAPI + WebSocket | MVP implemented |
| R8 | Caching + monitoring | MVP: LRU + /metrics |
| R9 | Paper + open-source release | Not started |
| R10 | Multiple baselines + ablations | Harness exists; baselines partial |

## Mentor feedback driving the design
Architecture approved; support **parallel assistants** querying one long conversation; support **sequential queries** (retrieve + collate before generating); must be **scalable**; improve latency; study MoshiRAG and related RAG work.

## Preliminary research direction (NOT a novelty claim)
"An incrementally indexed conversational retrieval system that supports concurrent assistant queries and context-dependent sequential interactions, while evaluating retrieval latency, index freshness, retrieval quality, and scalability." A systematic literature review is required before claiming any gap.
