"""Embedders.

* HashEmbedder: deterministic feature-hashing (word unigrams/bigrams + char trigrams) -> unit vectors.
  Needs no model download. It is a *lexical-overlap* approximation, NOT a semantic model: it exists so the
  pipeline runs offline. Do not report its quality as dense-semantic quality.
* BGEEmbedder: any sentence-transformers model (default BAAI/bge-small-en-v1.5); model name, query prefix and torch
  thread count are configurable (EMBEDDER_MODEL, EMBEDDER_QUERY_PREFIX, TORCH_NUM_THREADS). Needs HuggingFace access.
* SimulatedEncoder (EMBEDDER=sim): hash embedder + a CAPACITY MODEL of an encoder (SIM_ENCODE_MS per call, at most SIM_CORES
  concurrent calls). It exists to test overload control without a GPU/model download. It is NOT bge and says nothing about bge
  quality or its real per-query cost.
"""
from __future__ import annotations
import hashlib
import re
import threading
import time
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
    model_name = "hash"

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
    DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
    DEFAULT_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model: str = "", query_prefix: str | None = None, torch_threads: int = 0):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model_name = model or self.DEFAULT_MODEL
        # prefix: explicit setting wins; otherwise the bge default only for bge models, none for others (e.g. e5 needs "query: ")
        self.QUERY_PREFIX = query_prefix if query_prefix is not None else (self.DEFAULT_PREFIX if "bge" in self.model_name.lower() else "")
        if torch_threads > 0:
            import torch
            torch.set_num_threads(torch_threads)
        self.model = SentenceTransformer(self.model_name)
        getdim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = getdim()

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([self.QUERY_PREFIX + text])


class SimulatedEncoder(HashEmbedder):
    """Capacity model: each embed() call occupies one of `cores` slots for encode_ms + per_text_ms*(n-1) (GIL-free sleep,
    like a torch forward pass). Throughput ceiling ~= cores / encode_ms calls/s. Used to validate overload control."""
    name = "sim"

    def __init__(self, dim: int = 384, encode_ms: float = 25.0, cores: int = 1, per_text_ms: float = 4.0):
        super().__init__(dim)
        self.encode_ms, self.per_text_ms, self.cores = encode_ms, per_text_ms, cores
        self.model_name = f"sim-{encode_ms:g}ms-{cores}c"
        self._gate = threading.BoundedSemaphore(cores)
        self.calls = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        with self._gate:
            self.calls += 1
            time.sleep((self.encode_ms + self.per_text_ms * max(len(texts) - 1, 0)) / 1000)
            return super().embed(texts)


def embedder_signature(e) -> str:
    """Identity of the vector space: indexes built with a different signature must not be queried."""
    return f"{e.name}:{getattr(e, 'model_name', e.name)}:{e.dim}"


def embed_query(embedder, text: str) -> np.ndarray:
    return embedder.embed_query(text)[0] if hasattr(embedder, "embed_query") else embedder.embed([text])[0]


def lookup_cached_vectors(embedder, query: str, docs: list[str], cache=None):
    """Single-pass cache lookup for query + buffered doc vectors (each key looked up ONCE).
    Returns (sig, qkey, qv, dvs, todo_texts, missing_doc_indices)."""
    sig = embedder_signature(embedder)
    qtext = getattr(embedder, "QUERY_PREFIX", "") + query
    qkey = (sig, "q", qtext)
    qv = cache.get(qkey) if cache is not None else None
    dvs: list = [cache.get((sig, "d", d)) if cache is not None else None for d in docs]
    missing_idx = [j for j, v in enumerate(dvs) if v is None]
    todo = ([qtext] if qv is None else []) + [docs[j] for j in missing_idx]
    return sig, qkey, qv, dvs, todo, missing_idx


def fill_missing_vectors(embedder, sig, qkey, qv, docs: list[str], dvs: list, todo: list[str], missing_idx: list[int], cache=None):
    """Embed ONLY the previously missed texts and populate `cache`; returns (qv, dvs, n_encoded)."""
    if todo:
        vecs = embedder.embed(todo)
        i = 0
        if qv is None:
            qv, i = vecs[0], 1
            if cache is not None:
                cache.put(qkey, qv)
        for j in missing_idx:
            dvs[j] = vecs[i]; i += 1
            if cache is not None:
                cache.put((sig, "d", docs[j]), dvs[j])
    return qv, dvs, len(todo)


def encode_query_and_docs(embedder, query: str, docs: list[str], cache=None):
    """ONE encoder call for whatever is missing from `cache` (the query vector and the not-yet-indexed buffered turns).
    Returns (query_vec, doc_vecs, n_texts_encoded). With a warm cache the encoder is not called at all."""
    sig, qkey, qv, dvs, todo, missing_idx = lookup_cached_vectors(embedder, query, docs, cache)
    return fill_missing_vectors(embedder, sig, qkey, qv, docs, dvs, todo, missing_idx, cache)


_CACHE: dict = {}


def make_embedder(kind: str, dim: int, model: str = "", query_prefix: str | None = None, torch_threads: int = 0,
                  sim_encode_ms: float = 25.0, sim_cores: int = 1):
    """Embedders hold no per-session state; the (slow-to-load) model is created once per process per configuration."""
    key = (kind, dim, model, query_prefix, torch_threads, sim_encode_ms, sim_cores)
    if key not in _CACHE:
        if kind == "bge":
            _CACHE[key] = BGEEmbedder(model, query_prefix, torch_threads)
        elif kind == "hash":
            _CACHE[key] = HashEmbedder(dim)
        elif kind == "sim":
            _CACHE[key] = SimulatedEncoder(dim, sim_encode_ms, sim_cores)
        else:
            raise ValueError(f"unknown EMBEDDER '{kind}' (use 'hash', 'bge' or 'sim')")
    return _CACHE[key]
