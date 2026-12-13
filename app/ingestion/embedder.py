"""Embedders.

* HashEmbedder: deterministic feature-hashing (word unigrams/bigrams + char trigrams) -> unit vectors.
  Needs no model download. It is a *lexical-overlap* approximation, NOT a semantic model: it exists so the
  pipeline runs offline. Do not report its quality as dense-semantic quality.
* BGEEmbedder: BAAI/bge-small-en-v1.5 via sentence-transformers (needs HuggingFace access).
"""
from __future__ import annotations
import hashlib
import re
from typing import Protocol

import numpy as np

_TOK = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "is", "are", "was", "were", "we", "i", "to", "of", "and", "in", "on", "for", "it",
        "that", "this", "do", "does", "did", "what", "which", "how", "should", "our", "us", "be", "with", "as",
        "at", "by", "so", "or", "but", "if", "then", "you", "your", "can", "will", "would", "have", "has"}


def _stem(t: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if t.endswith(suf) and len(t) > len(suf) + 2:
            return t[: -len(suf)]
    return t


class Embedder(Protocol):
    dim: int
    name: str
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    name = "hash"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _h(self, s: str) -> tuple[int, float]:
        d = hashlib.blake2b(s.encode(), digest_size=8).digest()
        n = int.from_bytes(d, "little")
        return n % self.dim, 1.0 if (n >> 40) & 1 else -1.0

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = [_stem(t) for t in _TOK.findall(text.lower()) if t not in STOP]
        feats = [(f"w:{t}", 1.0) for t in toks] + [(f"b:{a}_{b}", 0.7) for a, b in zip(toks, toks[1:])]
        for t in toks:
            p = f"#{t}#"
            feats += [(f"c:{p[i:i + 3]}", 0.25) for i in range(len(p) - 2)]
        for f, w in feats:
            i, s = self._h(f)
            v[i] += s * w
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class BGEEmbedder:
    name = "bge"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model = SentenceTransformer(model)
        getdim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = getdim()

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([self.QUERY_PREFIX + text])


def embed_query(embedder, text: str) -> np.ndarray:
    return embedder.embed_query(text)[0] if hasattr(embedder, "embed_query") else embedder.embed([text])[0]


def encode_query_and_docs(embedder, query: str, docs: list[str]):
    """ONE encoder call for the query plus the (few) not-yet-indexed buffered turns: costs batch growth, not an extra round trip."""
    texts = [getattr(embedder, "QUERY_PREFIX", "") + query, *docs]
    vecs = embedder.embed(texts)
    return vecs[0], vecs[1:]


_CACHE: dict = {}


def make_embedder(kind: str, dim: int):
    """Embedders hold no per-session state; the (slow-to-load) model is created once per process."""
    key = (kind, dim)
    if key not in _CACHE:
        if kind == "bge":
            _CACHE[key] = BGEEmbedder()
        elif kind == "hash":
            _CACHE[key] = HashEmbedder(dim)
        else:
            raise ValueError(f"unknown EMBEDDER '{kind}' (use 'hash' or 'bge')")
    return _CACHE[key]
