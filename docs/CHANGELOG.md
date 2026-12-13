# Changelog

## v0.2 (13 Dec 2026) — review of the v7 design + teammate add-on
Added: read-your-writes buffer (keyword + dense) · per-session watermark · `supersedes` validity labels and `validity` modes · DELETE tombstones
(incl. merged chunks) · `ladder` method with deadlines and conditional rerank · router (`chat_mode`) · `covered_message_ids` · stop-word-free FTS query ·
`/status` watermark/head_seq/deleted · open-loop load test · freshness (read-your-writes) experiment · stale@K metric · novelty-aware scoring ·
LoCoMo converter and sequential datasets (teammate) · `.env` loading · embedder singleton cache · progress bars off.
Changed: `recent` baseline now reads raw latest messages (zero index lag) instead of only indexed ones; cache key includes a session version;
merged chunks keep their covered-message list; eval default scoring is `covered`, novelty-aware.
Fixed: sparse query noise from stop-words; merged-chunk scoring bias; NDCG>1 double counting (found and fixed within this release); test that left a
patched embedder behind; missing `pytest-asyncio` (already in requirements.txt here; teammate's base lacked it).
Tests: 18 -> 25 (all pass with the hash embedder; bge run pending on the team's machine).
