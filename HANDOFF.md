# HANDOFF (for the next AI/human coding session)

_Version v0.2 · updated 13 Dec 2026 · developed in a Linux sandbox (Py 3.12); verified by the team on Windows 11 / Python 3.11 with bge-small-en-v1.5._

## 0. Read this first
* This repo is a **working baseline + evaluation toolkit**. No latency-target, scalability, answer-quality or novelty claim has been demonstrated. Datasets are small (<= 663 messages per session) and the sequential sets have 6 queries each.
* v0.2 merges: our v0.1 repo, the "v7" architecture PDF (adopted selectively, see `docs/V7_GAP_ANALYSIS.md`), and a teammate's add-on (datasets, LoCoMo converter, novelty notes). **Her modified `app/` (ladder, `use_buffer`, REVIEW.md, "48 passed") was never provided**, so it was not inspected. Choose ONE repo as source of truth and port what is missing (section 7).
* Literature: most single ideas (freshness lag, stale rate, contamination, supersession, tiering, partial-query retrieval) already exist. The novelty table in `docs/NOVELTY_CHECKLIST.md` is a lead list, not a finished review. Read it before writing any novelty sentence.

## 1. Verification status (what was actually run)
| Item | Result | Where |
|---|---|---|
| `pytest`, 25 tests, `EMBEDDER=hash` | 25 passed (~9 s) | sandbox + team Windows |
| `pytest`, 25 tests, `EMBEDDER=bge` | 25 passed (~71 s, mostly model load) | team Windows, Py 3.11 |
| `run_eval.py` (smoke, sequential x3, LoCoMo conv0-2), `freshness_test.py`, `load_test.py` with bge | ran; JSON in `evaluation/results/` | team Windows |
| `demo/demo.py` | ran (hash, sandbox) | sandbox |
| OpenAI/Anthropic providers, cross-encoder reranker | written, **never executed** | none |
| ONNX INT8 encoder, hot tier, partial-query retrieval, answer-level (LLM) eval, LongMemEval | not built | none |

## 2. What exists (v0.2)
Everything in v0.1: REST + WebSocket ingestion, idempotent incremental indexing, retries, crash resume, dense / sparse / hybrid (RRF) retrieval, contextualizer, aggregator, extractive RAG, metrics, cache, parallel-assistant isolation.
Added in v0.2: stop-word-free FTS query; `covered_message_ids` on merged chunks; `recent` baseline reads raw latest messages (zero index lag); cache key includes a session version; read-your-writes buffer (keyword + dense); per-session watermark; `supersedes` / `validity` (`include`, `prefer_current`, `current_only`); tombstone DELETE (also cleans merged chunks); `method=ladder` (deadlines, conditional rerank); optional router (`chat_mode`); stale@k and covered/strict scoring; freshness experiment; open-loop load test; LoCoMo + sequential dataset converters; `.env` loading; embedder singleton cache.
Details: `docs/CHANGELOG.md`, `docs/ARCHITECTURE.md`. Deferred from v7 (no evidence yet): hot/warm tiers, partial-query retrieval, vLLM, trust classes, outbox, ONNX INT8.

## 3. Results (bge-small, CPU, unless stated). JSON in `evaluation/results/`

### 3.1 LoCoMo, 3 conversations (150 / 81 / 152 queries = 383), Recall@5
| chunking | sparse | dense | hybrid |
|---|---|---|---|
| message | 0.46 / 0.54 / 0.51 | 0.32 / 0.26 / 0.29 | 0.45 / 0.42 / 0.44 |
| merged  | 0.71 / 0.74 / 0.71 | 0.66 / 0.67 / 0.69 | 0.75 / 0.78 / 0.76 |

* One chunk per message: sparse beats dense in all three conversations; hybrid sits between them. The hash-embedder runs (`locomo*_hash.json`) show the same weakness (dense 0.19 / 0.30), so it is chunk granularity, not only the encoder.
* Merged chunks: dense roughly doubles; hybrid is best by ~0.04-0.05 over sparse (significance not tested; MRR agrees).
* **Caveat:** a merged chunk covers up to 3 messages and `covered` scoring counts any hit, so part of the gain is lenient scoring (precision rises only 0.10 -> 0.17). An equal-message-budget comparison is required before claiming merged chunking helps. `strict` scoring equals `covered` on message chunking (sanity check, no new information).
* Ladder equals hybrid in accuracy on every dataset.

### 3.2 Stale-answer metric
`validity=include`: stale@k = 1.00 for every method (sequential_filler40). `prefer_current`: 0.00 there. `prefer_current` demotes rather than drops, so stale items can still appear when the candidate set is small (filler0: sparse stale 1.00). Supersession labels are oracle-provided: this shows the mechanism, not automatic detection. Including stale items also lowers recall slightly (dense 0.69 -> 0.64).

### 3.3 Read-your-writes buffer (freshness_test, 30 trials, 30 messages pending)
* Keyword queries: buffer on finds 100% at encode delays 0/50/150/500 ms; buffer off finds 90% at 0 ms and 0% at 50-500 ms (an earlier 150 ms run gave 43%: the "off" figure depends on timing).
* Paraphrase queries (150 ms): buffer on finds 73%; about a quarter of paraphrased newest turns are still missed (known limitation).
* Report as "mechanism works under injected delay X", not as a gain percentage. Lag ~ injected delay + ~20 ms, so it carries no independent information.

### 3.4 Load test (3 assistants, 2 sessions, 152 messages, bge on CPU; latency measured from SCHEDULED time)
| method | offered rps | achieved | p50 ms | p99 ms | degraded | errors | id/session mismatches |
|---|---|---|---|---|---|---|---|
| hybrid | 5 | 5.0 | 37 | 67 | 0 | 0 | 0 |
| ladder | 5 | 5.0 | 32 | 55 | 0 | 0 | 0 |
| hybrid | 10 | 10.0 | 36 | 56 | 0 | 0 | 0 |
| hybrid | 20 | 20.0 | 35 | 72 | 0 | 0 | 0 |
| hybrid | 40 | 1.7 | 671,068 | 676,431 | 0 | 0 | 0 |
| ladder | 40 | 7.3 | 72,845 | 140,061 | 1200/1200 | 0 | 0 |

* Healthy up to 20 rps. Between 20 and 40 rps the system saturates and collapses: queues grow without bound, no errors, no load shedding. Ceiling is somewhere in 20-40 rps, not located.
* No cross-session or wrong-ID results at any load: isolation holds even when overloaded.
* Hybrid's fall to 1.7 rps is far below a simple capacity ceiling (~25 ms CPU per query suggests very roughly 30 rps). Suspected thread/CPU contention or the Qdrant lock. **Not diagnosed.**
* Ladder degraded all 1200 requests and sustained 7.3 rps vs hybrid's 1.7, but its p50 was still 73 s: the 250 ms deadline does not bound latency under overload. Suspected cause: the deadline clock starts at handler entry, not at request arrival, so queue time is excluded. **Not verified in code.**
* **Index-lag figures in the load JSONs (p50 ~350-500 ms, p95 ~1.1 s) mostly measure the seeding burst.** Sample counts 132 / 152 = 92 seed messages (46 per session) + 2 writes/s x duration. They do not rise with read rate (p50 494 -> 393 -> 356 ms at 5/10/20 rps). `write_rps` is the total across sessions, not per assistant. Lag under load needs a test that excludes seeding.

### 3.5 Latency
Query embedding ~20 ms on CPU; dense/hybrid p50 ~20-30 ms, sparse ~1-3 ms at 46-663 messages. Tail spikes in the first run vanished with 20 repetitions (warm-up). Nothing here supports a claim about the 250 ms target at scale (its scope is also undefined, see open questions). `run_eval` index lag is a burst (all messages enqueued at once; LoCoMo conv0 merged p50 ~22 s): do not quote it as production lag.

## 4. Not established / do not claim
* Sequential datasets (6 queries each): method rankings are noise.
* Dense-vs-sparse differences on the 8-query smoke set: noise.
* Merged-chunk gains until the equal-budget comparison is done.
* Ladder improves retrieval accuracy (it does not, on any dataset so far).
* Unexplained: `seq_f0_bge.json` (first run) had dense p50 162 ms on 14 messages and the ladder fell back to a cheaper tier (recall 0.56, stale 0.70). The rerun (`seq_f0_bge_rerun.json`) is normal on accuracy but dense p50 is still ~113 ms (vs ~20 ms elsewhere). Cause unknown (suspected background CPU load). Cite the rerun, not the first run.
* Novelty claims: the literature has not been read in full.
* The teammate's "ladder 0.50 vs sparse 0.42" is not reproduced by this code (her ladder is different code, never seen).

## 5. Known issues / limitations
1. Ladder stops *waiting* for a slow encoder thread but cannot kill it; under sustained overload work piles up (observed at 40 rps, section 3.4). Needs a bounded executor / load shedding.
2. Embedded Qdrant is single-process and serialises searches under a lock; one SQLite connection under a lock. Concurrent queries barely run in parallel (v0.1: 3 concurrent dense queries ~44 ms each vs ~25 ms single).
3. Supersession is explicit-label only; no detector. Merged chunks blur validity (valid iff anchor valid); with merged chunking, dense stale = 1.00 on smoke because one chunk can hold both old and new messages.
4. Buffer dense scoring encodes raw message text, not merged text; buffer capped by `BUFFER_MAX` (older pending turns invisible until indexed; `pending_unindexed` reports the true count).
5. Filters are post-filters. No auth, rate limits, retention policy.
6. Cache and version counters are in-memory (single process).
7. Embedder model is hardcoded to `BAAI/bge-small-en-v1.5` in `embedder.py`; RRF is unweighted (`RRF_K=60`).
8. LoCoMo licence not checked. Do not commit `locomo10.json` or `locomo_conv*.json`; they are generated locally and listed in `.gitignore`.
9. LoCoMo has few knowledge updates; use LongMemEval knowledge-update questions for staleness.
10. Sequential datasets: 6 chains. A paper needs >= 50 with two labellers.

## 6. Results map (`evaluation/results/`)
* `smoke_bge_*`, `smoke_hash_*`: 8-query synthetic set (message / merged / no-buffer). `smoke_message_chunking.json` and `smoke_merged_chunking.json` are **old v0.1 outputs** (before the stop-word fix, no scoring fields): archive or delete.
* `seq_f{0,10,40}_*`: sequential chains with 0 / 10 / 40 filler messages; `_prefer` / `_include` = validity mode; `seq_f0_bge.json` is the contaminated first run.
* `locomo{0,1,2}_{bge,hash}[_merged|_strict].json`: LoCoMo conversations.
* `fresh_bge_kw_d{0,50,150,500}.json`, `fresh_bge_para_d150.json`, `freshness_hash_*`: buffer experiments (kw = keyword queries, para = paraphrase, d = injected encode delay in ms).
* `load_bge_*`, `load_hash_*`: open-loop load tests (`_r10/_r20/_r40` = offered rps; hash runs are a short in-process smoke test).

## 7. Reconciling with the teammate's repo
1. Ask her for a `git diff` of her `app/` against our v0.1, or her repo link.
2. Run `run_eval.py` against her ladder/buffer on the same bge setup and compare. Prefer the implementation with tests and ablation switches; port the other's ideas as flags.
3. Keep her `NOVELTY_CHECKLIST` rows marked [T] until someone opens the papers.

## 8. Next tasks (priority order)
1. **Diagnose the 40 rps collapse:** check the Qdrant lock, torch thread count, executor size. Test whether starting the ladder deadline at request arrival bounds latency. Locate the ceiling with 25 / 30 / 35 rps runs.
2. **Lag-under-load test** that excludes the seed burst (so freshness under concurrent writes can be reported).
3. **Equal-message-budget scorer**, then rerun message vs merged on LoCoMo.
4. **Fix dense on per-message chunks** (options: context-window embedding, configurable model name, weighted RRF). Decide how merged chunks interact with validity filtering.
5. **Mentor questions** (`docs/OPEN_QUESTIONS.md`): what the 250 ms target includes, the 20% metric, datasets, novelty bar, concurrency target.
6. **Systematic literature review**: the searches and full reads in `docs/NOVELTY_CHECKLIST.md`; verify the [T] rows; read StaleBench (both) and MemStrata fully.
7. Experiments E1-E9 (`docs/EXPERIMENTS.md`): bootstrap CIs, real-server open-loop load (k6/wrk2), ONNX INT8 encoder, query-embedding cache, bounded executor.
8. Datasets: LongMemEval converter (knowledge-update track), >= 50 sequential chains with two labellers.
9. Supersession detector vs oracle labels; answer-level eval with an LLM judge; router crossover study.
10. Frontend, CI (pytest), Dockerfile, auth/retention decisions.

## 9. How to run (Windows PowerShell)
```powershell
$env:EMBEDDER="bge"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"
pip install -r requirements-dev.txt
python -m pytest -q
python demo/demo.py
python evaluation/scripts/run_eval.py --dataset evaluation/datasets/locomo_conv0.json --k 5 --chunking merged --out evaluation/results/x.json
python evaluation/scripts/freshness_test.py --encode-delay-ms 150
python evaluation/scripts/load_test.py --method hybrid --rps 20 --seconds 30 --write-rps 2 --assistants 3
uvicorn app.main:app
```
Config in `.env.example` (real environment variables override `.env`). LoCoMo data: `git clone https://github.com/snap-research/locomo` (raw.githubusercontent.com may be blocked on some networks), copy `data/locomo10.json` to the repo root, then `python evaluation/scripts/make_real_datasets.py --locomo locomo10.json --convs 3`. Do not commit the data.