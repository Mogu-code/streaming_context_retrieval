# Experiment plan

## Systems compared
1. `recent` sliding window · 2. `dense` · 3. `sparse` (BM25) · 4. `hybrid` (RRF) · 5. proposed streaming hybrid (hybrid + chosen chunking + contextualisation). Selected via `method` and env (`CHUNK_STRATEGY`).

## Metrics
Recall@K, Precision@K, MRR, NDCG@K (implemented in `evaluation/scripts/run_eval.py`; migrate to `ranx`/`ir-measures` for real runs). Latency p50/p95/p99 for **retrieval only**; index freshness lag (message arrival → searchable); throughput under concurrent queries (Locust/k6 — TODO); generation latency separately; end-to-end reported separately.

## Ablations (TODO)
chunking (message vs merged, window 1/3/5) · RRF k · candidate multiplier · cache on/off · contextualisation on/off · reranker on/off · embedder (bge vs others) · context budget · worker count.

## Datasets (TODO — undecided)
Three domains needed. Candidates to evaluate: LongMemEval; synthetic conversations generated from templates/LLM with *human-verified* relevance labels; domain transcripts (meetings, support, technical chat) — privacy review required. Convert to the JSON format in `evaluation/datasets/`.

## Current status — honest
`evaluation/datasets/synthetic_smoke.json` has 46 messages / 8 queries written by the setup author. It validates the harness and shows the recent-window baseline failing on early facts. **It is far too small and too easy to support any research claim, and the default embedder is a hash-based lexical stand-in, not a semantic model.** The 20% target is undefined until the metric is agreed. No latency target conclusion can be drawn: measurements are on 46 messages, in-memory/local, without a real embedding model.

Reproduce: `python evaluation/scripts/run_eval.py --k 3 --out evaluation/results/smoke.json` (also `--chunking merged`).
