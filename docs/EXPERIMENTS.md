# Experiments

## Tooling (all in `evaluation/scripts/`)
| Script | Purpose |
|---|---|
| `make_real_datasets.py` | LoCoMo -> repo format (`--locomo locomo10.json --convs 3`); six dependent-question chains with 0/10/40 filler turns (`--sequential`; flight chain carries ORACLE `supersedes`). From the teammate's add-on |
| `run_eval.py` | Recall@K, Precision@K, MRR, NDCG@K, stale@K, stale@1, latency p50/p95/p99. `--methods`, `--chunking`, `--validity`, `--no-buffer`, `--scoring covered|strict` |
| `freshness_test.py` | read-your-writes: store a turn, query immediately, buffer on vs off; `--encode-delay-ms` delays the indexing path only; `--mode keyword|paraphrase` |
| `load_test.py` | open-loop load (fixed arrival clock, latency from scheduled time), several assistants x sessions, optional concurrent writer |

Scoring notes: **novelty-aware** (a hit counts only if the item covers gold evidence not covered by a higher-ranked item). `covered` scoring
credits merged chunks for every message inside them — it is more lenient than `strict` and favours larger chunks, so **any chunking
comparison must also report context tokens / equal token budget**. A bug where overlapping merged chunks gave NDCG > 1 was found and fixed
during this iteration.

## Results so far — EMBEDDER=hash (lexical stand-in), one sandbox machine, single runs. SMOKE TESTS, NOT EVIDENCE
Dense results here are NOT semantic. Nothing below supports a research claim.

LoCoMo (real data, gold = evidence turns, categories 1–4), message chunking, k=5:
| conversation | method | R@5 | P@5 | MRR | NDCG@5 |
|---|---|---|---|---|---|
| conv0 (419 msgs, 150 q) | recent / sparse / dense / hybrid / ladder | 0.00 / 0.46 / 0.19 / 0.33 / 0.33 | 0.00 / 0.10 / 0.04 / 0.07 / 0.07 | 0.00 / 0.34 / 0.13 / 0.22 / 0.22 | 0.00 / 0.36 / 0.15 / 0.25 / 0.25 |
| conv1 (369 msgs, 81 q) | same | 0.00 / 0.54 / 0.30 / 0.40 / 0.40 | 0.00 / 0.13 / 0.06 / 0.09 / 0.09 | 0.00 / 0.45 / 0.26 / 0.34 / 0.34 | 0.00 / 0.46 / 0.26 / 0.34 / 0.34 |

Sequential chains (6 dependent questions, k=3): hybrid R@3 = 0.50 / 0.50 / 0.42 at filler 0 / 10 / 40; sparse 0.42 throughout. With the oracle label on the flight chain, `validity=include` puts a stale message in the top-3 for that query (stale@3 = 1.00); `prefer_current` removes it (0.00). **n = 1 stale-labelled query: this shows the mechanism, not a rate.**

Read-your-writes (`freshness_test.py`, keyword mode, 24 trials, indexing delayed by 150 ms to emulate a slow encoder, hash): turn found immediately — **buffer on 24/24, buffer off 0/24**. With no delay the hash embedder indexes in <1 ms so the window is almost closed (that will not hold with bge: 25–640 ms indexing observed on the team's Windows CPU). Paraphrase mode needs a real encoder; with hash it is 2/16, as expected.

Open-loop load smoke (in-process ASGI, hash, 40 req/s for 6 s, 2 sessions x 4 assistants, 5 writes/s): hybrid p50/p95/p99 = 6.1 / 9.3 / 11.5 ms, ladder 6.6 / 10.0 / 16.4 ms, 0 errors, 0 id/session mismatches, index lag p50 1.5 ms. Shares one CPU with the generator — not a capacity result.

Team's bge runs (Windows, CPU; v0.1 code and **old strict scoring**, k=3, 46 msgs/8 q): see HANDOFF §3. Re-run with v0.2.

## Planned experiments (each should state hypothesis, dataset, metric, baseline, n, CI)
| # | Question | Needs |
|---|---|---|
| E1 | Baselines on LoCoMo (3 convs) + LongMemEval: recent / sparse / dense / hybrid | bge, bootstrap CIs |
| E2 | Fusion: RRF k sweep, weighted fusion, candidate multiplier | E1 |
| E3 | Chunking at **equal token budget**: message vs merged (window 1/3/5), covered vs strict | E1 |
| E4 | Read-your-writes: delay sweep 0/50/150/500 ms, keyword + paraphrase, under write bursts; cost of encoding buffered turns | bge |
| E5 | Concurrency: open-loop sweep (k6/wrk2 against real uvicorn) until p99 > 250 ms; 1–N assistants; query-embedding cache; ONNX INT8 encoder | real server |
| E6 | Validity: oracle vs detected supersession (compare a MemStrata-style rule), stale@k, then answer-level accuracy | detector, LLM judge, LongMemEval knowledge-update |
| E7 | Router crossover: answer accuracy vs chat length, full chat vs retrieval | LLM, answer-level eval |
| E8 | Ladder: deadline sweep, degradation rate, p99 protection | E5 |
| E9 | Encoder: bge-small PyTorch vs ONNX INT8 — latency and recall | onnxruntime |

Everything not in this list is not started. No latency, quality-improvement, scalability or novelty target has been demonstrated.
