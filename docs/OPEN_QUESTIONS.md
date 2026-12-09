# Open questions (ask mentors; do not assume)
| # | Question | Current default (configurable) |
|---|---|---|
| 1 | Text, voice, or both? | Text-first; ingestion interface can accept a transcription stream later |
| 2 | Must retrieval run predictively while the user speaks (cf. Stream RAG / MoshiRAG)? | No |
| 3 | Parallel assistants: independent retrieval only, or collaboration/shared answers? | Independent, shared session index |
| 4 | Include external documents and older sessions in v1? | Current session only |
| 5 | Does the 250 ms target include query embedding, network, ranking, aggregation? | We report each component and the total; no claim until defined |
| 6 | Exact metric for the "20% improvement" (Recall@K? NDCG@K? answer accuracy?) vs which baseline? | Report all; none designated |
| 7 | Which three domains/datasets? | Synthetic smoke set only |
| 8 | 500 or 1,000 queries? (brief contains both) | Harness takes any size |
| 9 | Does Samsung supply hardware or datasets? | CPU baseline, optional GPU |
| 10 | Data retention, privacy, anonymisation rules? | Synthetic data only; no retention policy implemented |
| 11 | Is LLM generation in scope for the final evaluation or retrieval only? | Both supported separately |
