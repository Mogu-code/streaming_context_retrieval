# v7 design vs. this repository — gap analysis and decisions

Sources: the v7 PDF ("Architecture in Simple Phases", 9 Dec 2026); our v0.1 repo; the teammate's add-on zip (datasets, converter, docs — her modified `app/` was **not** provided, so her `ladder`/`use_buffer` code was not inspected; only her written claims are quoted).

| v7 component | v0.1 | v0.2 (this repo) | Decision / why |
|---|---|---|---|
| Gateway, stable turn ID, sequence number | yes | yes | keep |
| Event log + outbox | message committed before queueing; resume on restart | same, plus `supersedes`, tombstones | Outbox adds nothing with a single store; revisit only if indexing moves to another process |
| Ingest worker, 256-token windows + 32 overlap | per-message / merged-message chunks | same | Windows are an ablation, not a default; messages are short (LoCoMo turns are ~tens of tokens) |
| Shared INT8 ONNX encoder | bge-small (PyTorch) | same | **Do test**: encoding is ~90% of dense latency on CPU (see EXPERIMENTS) |
| Hot (memory) + warm (disk) tiers | warm-style only | warm-style only | **Defer.** Not needed at conversation scale; tiering is published (LUMA-RAG per teammate's search, unverified by us). Only build if scale tests show Qdrant/FTS cannot meet p99 |
| Consistency manager + watermark | none | watermark per session | adopted (cheap, needed for correctness with >1 worker) |
| Recent-turn buffer | none | yes: keyword **and dense** (query + buffered turns encoded in one call) | adopted; fixes the keyword-only limitation noted by the teammate |
| Router (skip search if chat fits) | none | `/rag/query chat_mode=auto` | adopted as an **ablation**; default stays `retrieve` so retrieval is always evaluated |
| Query controller / partial queries | none | none | deferred: exists in Stream RAG; only if mentors require predictive retrieval |
| Deadline ladder T0–T3 | stage timings only | `method=ladder` with real deadlines + conditional rerank | adopted; equals hybrid when time suffices (tested), degrades gracefully when not (tested) |
| Evidence manager (dedup, validity, trust, freshness, token cap) | dedup + budget | + superseded tagging/demotion, watermark & pending count in context | validity adopted (explicit labels only); trust/visibility classes deferred |
| Tombstone deletes obeyed by all tiers | none | yes, incl. merged chunks and buffer | adopted (privacy requirement is open) |
| Measurement plane (replayer, open-loop load, judge) | in-process harness | + open-loop load script, freshness experiment, stale@k, LoCoMo/sequential datasets | partly adopted; LLM judge / answer accuracy / TTFT not built |
| vLLM / SGLang prefix cache | provider abstraction only | same | out of scope until a GPU/serving decision |

## What the v7 document leaves out
Parallel assistants and explicit sequential-query collation (mentor requirements) are not discussed; they are implemented here. Its "new measures" (freshness lag, stale-read rate) already exist in the literature and industry practice — see NOVELTY_CHECKLIST.

## Teammate's add-on: what we used
`make_real_datasets.py` (LoCoMo converter + six dependent-question chains with filler, flight chain carries oracle `supersedes`), the three `sequential_filler*.json` files, `requirements-dev.txt` idea, and the novelty checklist (re-verified in part, see that file). Her LoCoMo numbers with the hash embedder are **reproduced exactly** by this repo's harness (conv0, k=5: sparse 0.46, dense 0.19, hybrid 0.33 Recall@5). Her sequential claim "ladder 0.50 vs sparse 0.42 at filler 40" is **not** reproduced by our ladder (0.42 vs 0.42; at filler 0/10 hybrid/ladder are 0.50 vs sparse 0.42) — expected, since the two ladders are different implementations and each set has only 6 chains. Neither is evidence.
