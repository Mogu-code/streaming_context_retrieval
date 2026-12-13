# NOVELTY CHECKLIST — nothing here is a claim until a row is marked CHECKED (full text read)

Two sources, kept separate:
* **[T] teammate's search**, 11 Dec 2026, snippet level — we did **not** re-verify these.
* **[V] our verification search**, 13 Dec 2026 — search-result abstracts/snippets read; still **not** full-text reads.
Cite from the PDFs only. IDs below are as shown in the search results; confirm each opens the paper you think it does.

## Related work, by topic
| Topic | Work | Seen by | What it says (abstract/snippet level) |
|---|---|---|---|
| Speech RAG | Stream RAG (arXiv 2510.02044), MoshiRAG (arXiv 2604.12928) | [V] abstracts (earlier session), [T] | retrieval during speech; async retrieval for full-duplex models. [T]'s "~1.5 s latency cliff" for MoshiRAG is unverified |
| Answer staleness | StaleBench, Zenodo 20697152 | [T], [V] | after a fact changes, how long the system keeps giving the old answer; ~half of answers stay stale even with immediate re-indexing, attributed to document position in context, not retrieval |
| **Retrieval staleness** | **StaleBench, arXiv 2611.19752** ("Isolating Stale Retrieval in Agent Memory, and Pricing the Fix") | [V] | separates stale from missed answers, adds `contamination@k` and footprint, controls how hard same-fact detection is. **Overlaps our stale@k / contamination ideas** |
| Supersession | MemStrata, arXiv 2606.26511 (HF papers page) | [V] | deterministic (subject, relation, object) supersession in a bi-temporal ledger; reports RAG serves superseded values 15–40% of the time on its benchmarks. **Overlaps "validity/supersession"** |
| Staleness scheduling | ChurnBench, arXiv 2609.11515 | [V] snippet | refresh scheduling vs staleness for agents |
| Multi-agent memory consistency | arXiv 2603.10062 (position paper, computer-architecture view) | [V] snippet | argues visibility/ordering consistency for shared agent memory is the largest conceptual gap and not formalised. Supports our read-your-writes/watermark angle; we have not read whether anyone *measures* it |
| In-process retrieval | arXiv 2607.05690 ("Memory in the Loop") | [V] snippet | reports 1.7 ms in-process vs ~110 ms cloud vector DB per retrieval in its setting — supports embedded storage |
| Freshness in practice | vendor/industry posts: source-position **watermark**, source-to-searchable lag p50/p95/p99, tombstones, streaming merge (FreshDiskANN) | [V] | watermark and freshness-lag SLOs are standard engineering practice, not new |
| Streaming indexes | Zhu 2025 (2508.05662), SPI (2511.16681), LiveVectorLake (2601.05270), LUMA-RAG hot+warm tiers (2511.02371), PULSAR change-to-searchable lag (2608.28572) | [T] only | **Not verified.** A targeted search for PULSAR returned nothing matching, so we cannot confirm that title/ID. Treat as leads |
| Datasets | LoCoMo (2402.17753), LongMemEval (2410.10813), Lost in the Middle (2307.03172) | [T] says verified | we downloaded LoCoMo and ran it; check dataset licences before redistributing |

## Claims table
| Candidate claim | Status | Safe only if |
|---|---|---|
| "Freshness lag / watermark is new" | **DO NOT CLAIM** (industry standard; PULSAR-style metric per [T]) | we cite and merely *report* it for conversational memory |
| "Stale-read / stale-fact rate is new" | **DO NOT CLAIM** (StaleBench arXiv 2611.19752, MemStrata) | we define retrieval staleness precisely and cite both |
| "Contamination metric is new" | **DO NOT CLAIM** (`contamination@k` exists in StaleBench) | read it before naming ours |
| "Supersession/validity handling is new" | **DO NOT CLAIM** (MemStrata) | we only use explicit labels as a baseline; detection is future work and must be compared to MemStrata-style rules |
| "Hot/warm tiering is new" | **DO NOT CLAIM** | — |
| "Retrieve on partial input is new" | **DO NOT CLAIM** (Stream RAG) | optional extension only |
| Read-your-writes **buffer** for conversational memory: measured effect on recall of just-written turns under realistic encoder latency | **CANDIDATE** — no prior work found in our (shallow) search | systematic search + real-encoder results (`freshness_test.py` with bge) |
| Shared session index serving **concurrent assistants**, measured for p99 + freshness + isolation under live writes | **CANDIDATE** — the consistency position paper suggests the gap is open | systematic search + open-loop load on a real server |
| Combined study: buffer + watermark + validity + deadline + router, **ablated**, on LoCoMo/LongMemEval-style data with latency | **CANDIDATE** as an *evaluation/systems* contribution | honest framing: engineering integration + measurement, not a new algorithm |

## Searches still to run (Google Scholar / arXiv / ACM DL)
`read-your-writes retrieval-augmented generation` · `consistency model agent memory visibility ordering` · `conversational memory index freshness latency` ·
`multi-agent shared memory retrieval benchmark` · `streaming RAG index update latency p99` · `LongMemEval retrieval latency` · full reads of StaleBench (both), MemStrata, 2603.10062, Stream RAG, MoshiRAG.

## Honest summary
Most individual ideas here already exist. The defensible contribution is likely an **empirical systems study** of conversational memory under live writes and concurrent readers (freshness, staleness, p99, isolation, with ablations and real encoders), not a new retrieval algorithm. Confirm that this is enough with the mentors.
