from __future__ import annotations


def rrf(rankings: dict[str, list[str]], k: int = 60, weights: dict[str, float] | None = None) -> list[tuple[str, float, list[str]]]:
    """Reciprocal Rank Fusion (Cormack et al. 2009): score(d) = sum_r 1 / (k + rank_r(d)), rank from 1.
    Returns [(doc_id, fused_score, [retrievers that returned it])] sorted by score desc (stable on ties)."""
    scores: dict[str, float] = {}
    srcs: dict[str, list[str]] = {}
    first_seen: dict[str, int] = {}
    for name, ids in rankings.items():
        for rank, d in enumerate(ids, start=1):
            scores[d] = scores.get(d, 0.0) + (weights or {}).get(name, 1.0) / (k + rank)
            srcs.setdefault(d, []).append(name)
            first_seen.setdefault(d, len(first_seen))
    return [(d, s, srcs[d]) for d, s in sorted(scores.items(), key=lambda x: (-x[1], first_seen[x[0]]))]
