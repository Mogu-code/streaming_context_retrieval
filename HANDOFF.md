# HANDOFF (for the next AI/human coding session)

_Version v0.2 · 13 Dec 2026 · developed in a Linux sandbox (Py 3.12) and previously run by the team on Windows 11 / Py 3.11 (v0.1)._

## 0. Read this first
* This repo is a **working baseline + evaluation toolkit**. No latency target, quality improvement, scalability or novelty claim has been demonstrated.
* v0.2 merges: our v0.1 repo, the "v7" architecture PDF (adopted selectively, see `docs/V7_GAP_ANALYSIS.md`), and the teammate's add-on (datasets, LoCoMo converter, novelty notes). **Her modified `app/` (ladder, `use_buffer`, REVIEW.md, "48 passed") was never provided**, so it was not inspected. Choose ONE repo as source of truth and port what is missing (§6).
* Literature: most single ideas (freshness lag, stale rate, contamination, supersession, tiering, partial-query retrieval) already exist. Read `docs/NOVELTY_CHECKLIST.md` before writing any novelty sentence.

## 1. Verification status (what was actually run)
| Item | Result | Where |
|---|---|---|
| `pytest` — 25 tests, `EMBEDDER=hash` | **25 passed** | sandbox |
| v0.1 `pytest` 18 tests with `EMBEDDER=bge` | 18 passed (83 s) | team's Windows machine |
| **v0.2 with `EMBEDDER=bge`** (tests, eval, demo, freshness) | **NOT RUN** — the bge path through the new `encode_query_and_docs` (query prefix + buffered docs in one call) is untested | — |
| `demo/demo.py`, `run_eval.py` (smoke, sequential x3, LoCoMo conv0/1), `freshness_test.py`, `load_test.py` — hash | ran; numbers in `docs/EXPERIMENTS.md`, JSON in `evaluation/results/` | sandbox |
| OpenAI/Anthropic providers, cross-encoder reranker | written, never executed | — |
| ONNX INT8 encoder, hot tier, partial-query retrieval, answer-level (LLM) eval, LongMemEval | not built | — |

## 2. What exists (v0.2)
Everything in v0.1 (REST + WS ingestion, idempotent incremental indexing, retries, crash resume, dense/sparse/hybrid RRF, contextualizer, aggregator, extractive RAG, metrics, cache, parallel-assistant isolation) **plus**: read-your-writes buffer (keyword + dense) · watermark · `supersedes`/`validity` · tombstone DELETE (also cleans merged chunks) · `method=ladder` with deadlines/conditional rerank · router (`chat_mode`) · `covered_message_ids` · stop-word-free FTS · novelty-aware eval scoring + stale@k · freshness experiment · open-loop load test · LoCoMo + sequential datasets · `.env` loading · embedder singleton. Details: `docs/CHANGELOG.md`, `docs/ARCHITECTURE.md`.

## 3. Findings so far (hash embedder unless stated; smoke level)
* Our harness reproduces the teammate's LoCoMo conv0 numbers exactly (R@5: sparse 0.46, dense 0.19, hybrid 0.33) — two independent implementations agree. Dense is weak only because hash is lexical. **Rerun with bge before concluding anything.**
* Team's earlier bge run (v0.1, 46 msgs, old strict scoring): dense R@3 0.75, hybrid 0.69, merged-chunk dense collapsed to 0.31 — **at least partly a scoring artifact** (merged chunk anchored on its newest message). v0.2 scores by coverage; with hash, merged R@3 = 1.00 (covered) vs 0.75–0.81 (strict). `covered` is lenient and favours bigger chunks: compare at equal token budget (E3).
* Read-your-writes: with indexing delayed 150 ms the buffer finds 24/24 just-written turns vs 0/24 without it (keyword mode, hash, emulated delay). With a real encoder the window is 25–640 ms on the team's CPU, so the effect should be real but is unmeasured. Paraphrase queries need bge.
* Oracle supersession labels remove the stale message from the top-3 (flight chain). n=1 query: mechanism only.
* Concurrency (v0.1 observation, bge): 3 concurrent dense queries took ~44 ms each (65 ms wall) vs ~25 ms single — query encoding and the Qdrant lock serialise. Not yet addressed.
* Latency is dominated by query encoding (~20 ms on CPU vs ~1 ms sparse at 46 messages). No conclusion about the 250 ms target (46–663 messages; scope of the target undefined).
* Open-loop smoke (hash, in-process): 40 req/s, p99 11.5 ms hybrid, 0 errors, 0 session/id mismatches. Shares a CPU with the generator.

## 4. Known issues / limitations
1. Unverified bge path in v0.2 (§1). First action on a networked machine.
2. Ladder stops *waiting* for a slow encoder thread but cannot kill it; under sustained overload threads pile up. Needs a bounded executor.
3. Embedded Qdrant is single-process and serialises searches under a lock; one SQLite connection under a lock.
4. Supersession is explicit-label only; no detector. Merged chunks blur validity (valid iff anchor valid).
5. Buffer dense scoring encodes raw message text, not merged text; buffer is capped by `BUFFER_MAX` (oldest pending turns beyond it are invisible until indexed — `pending_unindexed` reports the true count).
6. Filters are post-filters. No auth, rate limits, retention policy.
7. `recent` baseline now ignores the index (zero lag) — intended, but numbers differ from v0.1.
8. Sequential datasets: 6 chains (author >=50 with two labellers for any paper). LoCoMo has few knowledge updates; use LongMemEval knowledge-update questions for staleness.
9. Cache and version counters are in-memory (single process).
10. LoCoMo licence not checked by us; do not commit `locomo10.json` or the derived `locomo_conv*.json` before checking. They are generated locally by `make_real_datasets.py` and are NOT in this zip (it ships only the synthetic and sequential sets); `.gitignore` should list them.

## 5. How to run (see README for PowerShell commands)
`pip install -r requirements-dev.txt` · `pytest -q` · `python demo/demo.py` · `uvicorn app.main:app` · scripts in `evaluation/scripts/` · config in `.env.example`.

## 6. Reconciling with the teammate's repo
1. Send her this zip; ask her for a `git diff` of her `app/` against our v0.1 (or the repo link).
2. Run our `run_eval.py` against her datasets on her ladder/buffer (her `--methods ...,ladder`) and compare to ours on the same bge run. Prefer the implementation with tests + ablation switches; port the other's ideas as flags.
3. Keep her `NOVELTY_CHECKLIST` rows marked [T] until someone opens the papers.

## 7. Next tasks (priority)
1. **Team machine, bge:** `pytest`; `run_eval.py` on `synthetic_smoke`, `locomo_conv0..2`, `sequential_filler{0,10,40}` (message + merged, strict + covered, `--validity include` ablation, `--no-buffer`); `freshness_test.py` keyword + paraphrase with delays 0/50/150/500; commit JSONs to `evaluation/results/`. Fix whatever breaks.
2. **Mentor questions** (`docs/OPEN_QUESTIONS.md` 1–17), especially: latency scope, the 20% metric, datasets, novelty bar (#12), concurrency target (#17).
3. **Systematic literature review**: the searches and full reads listed in `docs/NOVELTY_CHECKLIST.md`; verify the [T] rows; read StaleBench (both) and MemStrata fully.
4. Experiments E1–E9 (`docs/EXPERIMENTS.md`): bootstrap CIs, equal-token chunking comparison, real-server open-loop load (k6/wrk2), ONNX INT8 encoder, query-embedding cache, bounded executor.
5. Datasets: LongMemEval converter (knowledge-update track), >=50 sequential chains with two labellers, three domains.
6. Supersession detector vs oracle labels (compare a MemStrata-style rule); answer-level eval with an LLM judge; router crossover study.
7. Frontend, CI (pytest), Dockerfile, auth/retention decisions.
