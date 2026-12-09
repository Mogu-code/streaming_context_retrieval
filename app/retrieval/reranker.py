"""Optional cross-encoder reranker (RERANKER=cross-encoder). Disabled by default; needs sentence-transformers
and HuggingFace access. Untested in this repo's offline environment."""
from __future__ import annotations


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.m = CrossEncoder(model)

    def rerank(self, query: str, items: list[dict]) -> list[dict]:
        scores = self.m.predict([(query, i["content"]) for i in items])
        for i, s in zip(items, scores):
            i["score"] = float(s)
        return sorted(items, key=lambda x: -x["score"])


def make_reranker(kind: str):
    return None if kind == "none" else CrossEncoderReranker()
