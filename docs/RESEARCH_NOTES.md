# Research notes

**Verification status legend:** ✅ abstract fetched and read during setup (2026-12-09) · ⚠️ NOT opened; written from general background knowledge, must be verified against the paper before citing. The sandbox could not reach most paper hosts. Do not copy ⚠️ statements into the paper without reading the source.

**Important framing:** the two speech-RAG papers retrieve *external knowledge* for spoken-dialogue models. Our project retrieves from the *conversation's own history*. Connection is the latency/asynchrony idea, not an identical problem.

## 1. MoshiRAG (arXiv 2604.12928, Apr 2026; ICML 2026) ✅ (abstract)
* **Problem:** full-duplex speech-to-speech LMs are interactive but weak on factuality; scaling the model makes real-time inference too expensive.
* **Contribution:** modular design: compact full-duplex model + *selective, asynchronous* retrieval from stronger knowledge sources. The model identifies knowledge-demanding queries; retrieval finishes in the natural gap between response onset and delivery of the core information. Retrieval methods are plug-and-play without retraining.
* **Useful for us:** (a) retrieval should not block the interaction — supports our decoupled ingestion/retrieval and a future *predictive/asynchronous* retrieval mode; (b) selective retrieval (don't retrieve every turn); (c) pluggable retriever interface (matches our provider seams).
* **Does not solve:** indexing a continuously growing conversation, session isolation, multi-assistant access, retrieval-quality metrics for history. **Read the full text** for: how the retriever is queried, latency numbers, evaluation setup.
* **Connection:** whether our system must retrieve *while the user is speaking* is an open question.

## 2. Stream RAG (arXiv 2510.02044, Oct 2025) ✅ (abstract)
* **Problem:** tool use (search/KG) in speech-in/speech-out systems adds latency and breaks conversational flow; such systems hallucinate without grounding.
* **Contribution:** Streaming RAG predicts tool queries *in parallel with user speech*, before the user finishes; post-training teaches when to issue calls and how to fuse audio queries with retrieved text. Introduces AudioCRAG (CRAG queries converted to speech). The abstract reports QA accuracy up to 200% relative gain (11.1% → 34.2% absolute) and 20% lower tool-use latency, and says the approach is modality-agnostic (typed input too).
* **Useful:** the "retrieve before the query is finished" idea → optional speculative retrieval on partial utterances; AudioCRAG-style benchmark construction by converting an existing text dataset.
* **Does not solve:** our incremental *indexing* of conversation memory; it targets web/KG tools.
* **Note:** "streaming" there means streaming *queries*; ours is streaming *indexing*. Keep the terms distinct in our paper.

## 3. RAG — Lewis et al., 2020 (arXiv 2005.11401) ⚠️
* Problem: parametric LMs struggle with knowledge-intensive tasks and provenance. Contribution (background knowledge): combine a pretrained seq2seq generator with a dense retriever over a non-parametric corpus (Wikipedia). Useful: the retrieve-then-generate framing and the principle that provenance is inspectable. Not solved: dynamic corpora, conversation memory. **Verify details before citing.**

## 4. Lost in the Middle (arXiv 2307.03172) ⚠️
* Background knowledge: LLMs use information in long contexts less reliably when it sits in the middle than at the start/end. Useful: motivates a short, budgeted, well-ordered context rather than dumping the transcript; motivates a "context position" ablation. Not solved: how to *select* evidence. **Verify** exact claims/settings.

## 5. LongMemEval (arXiv 2410.10813) ⚠️
* Background knowledge: benchmark for long-term interactive memory of chat assistants (multiple memory abilities incl. knowledge updates and temporal reasoning). Useful: candidate **evaluation dataset** and a taxonomy matching our "decision later changed" scenario. **Verify** licence, size, domains, and whether it supplies retrieval-level relevance labels.

## 6. MemGPT (arXiv 2310.08560) ⚠️
* Background knowledge: manages LLM memory tiers (context vs external storage) with LLM-driven paging, inspired by OS virtual memory. Useful: alternative architecture (agent-managed memory) to compare with our passive index; summarisation/eviction ideas. Not solved: low-latency scalable multi-reader retrieval. **Verify.**

## 7. Reciprocal Rank Fusion — Cormack, Clarke, Büttcher, SIGIR 2009 (doi 10.1145/1571941.1572114) ⚠️
* Fuses rankings with score(d)=Σ 1/(k+rank); needs no score calibration. We use k=60 (the value commonly associated with the paper; **verify**). Ablate k and compare against weighted-score fusion.

## Literature-review TODO (before any novelty claim)
Conversational/long-term memory retrieval; incremental/streaming index updates (vector DB freshness); hybrid retrieval (BM25 + dense) surveys; query rewriting for multi-turn; multi-agent shared memory; latency-aware RAG; speech-RAG. Record each paper: claim, dataset, metric, and what it leaves open.


---
## Update 13 Dec 2026 — literature found during the v7/add-on review (abstract/snippet level; read before citing)
See `NOVELTY_CHECKLIST.md` for the full table and the claims we must NOT make. Highlights that change the project:
* **StaleBench (arXiv 2611.19752)** and **MemStrata (arXiv 2606.26511)** already cover retrieval-level staleness metrics (`contamination@k`, stale-fact-error rate) and supersession. Our stale@k and `supersedes` are therefore *baselines/instrumentation*, not contributions.
* **StaleBench (Zenodo 20697152)** reports that answers stay stale about half the time even with immediate re-indexing, blamed on document position in context — consistent with the "Lost in the Middle" motivation for short, ordered, tagged context (our aggregator orders chronologically and tags superseded evidence; whether that helps is untested).
* **arXiv 2603.10062** (position paper) names multi-agent memory *consistency* as an unformalised gap — the strongest hook for our watermark/read-your-writes + concurrent-assistant work. Verify by reading whether anything measures it.
* **Freshness watermarks and source-to-searchable lag p50/p95/p99** are standard industry practice (not novel).
* Still ⚠️ (not opened by us): RAG (Lewis 2020), MemGPT, LongMemEval, RRF. The teammate reports Lost in the Middle as verified; we did not re-check.
