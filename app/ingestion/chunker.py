"""Incremental chunking. Only the *new* message is chunked; earlier messages are never reprocessed.

Strategies (CHUNK_STRATEGY):
  message : one chunk per message (long messages split on sentence boundaries to <= max_chars).
  merged  : chunk for message n = the previous (window-1) messages + message n, so context-dependent
            turns ("what about that?") carry their neighbours. Chunk IDs are deterministic.
"""
from __future__ import annotations
import re

_SENT = re.compile(r"(?<=[.!?])\s+")


def _split(text: str, max_chars: int) -> list[str]:
    """Sentence-aware split to <= max_chars pieces, order preserved (v0.2 emitted a long sentence's pieces BEFORE the short
    text accumulated ahead of it)."""
    if len(text) <= max_chars:
        return [text]
    parts, cur = [], ""
    for s in _SENT.split(text):
        if len(s) > max_chars:
            if cur:
                parts.append(cur); cur = ""             # flush earlier text first
            while len(s) > max_chars:                   # hard-split pathological sentences
                parts.append(s[:max_chars]); s = s[max_chars:]
            cur = s
            continue
        if cur and len(cur) + len(s) + 1 > max_chars:
            parts.append(cur); cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        parts.append(cur)
    return parts


def embed_text_with_context(msg: dict, previous: list[dict], n: int, max_chars: int = 1200) -> str:
    """Text used ONLY to compute the vector (context-window embedding): the previous `n` messages + this one.
    The stored/returned chunk content stays the single message, so coverage and scoring remain strictly per-message
    (unlike `merged` chunking, whose chunk covers up to `window` messages)."""
    if n <= 0 or not previous:
        return msg["content"]
    ctx = [f'{m["speaker"]}: {m["content"]}' for m in previous[-n:]]
    own = f'{msg["speaker"]}: {msg["content"]}'
    room = max(max_chars - len(own) - 1, 0)
    while ctx and sum(len(c) + 1 for c in ctx) > room:  # trim OLDEST context first; the message itself is never cut
        ctx.pop(0)
    return " ".join([*ctx, own])


def chunk_message(msg: dict, previous: list[dict], strategy: str, max_chars: int, window: int, embed_context: int = 0) -> list[dict]:
    mid, seq = msg["message_id"], msg["seq"]
    if strategy == "message":
        out = [{"chunk_id": f"{mid}#{i}", "message_id": mid, "seq": seq, "content": part, "covered_message_ids": [mid]}
               for i, part in enumerate(_split(msg["content"], max_chars))]
        if embed_context > 0:                           # vector from (context + message); content/coverage stay per-message
            for c in out:
                c["embed_text"] = embed_text_with_context({**msg, "content": c["content"]}, previous, embed_context)
        return out
    if strategy == "merged":
        ctx = previous[-(window - 1):] if window > 1 else []
        limit = max_chars * window
        new = f'{msg["speaker"]}: {msg["content"]}'
        kept: list[dict] = []
        room = limit - len(new)
        for m in reversed(ctx):                         # keep the NEW message whole; trim oldest context first (v0.2 cut the tail)
            line = f'{m["speaker"]}: {m["content"]}'
            if len(line) + 1 > room:
                break
            kept.insert(0, m); room -= len(line) + 1
        text = " ".join([*(f'{m["speaker"]}: {m["content"]}' for m in kept), new])[:limit]
        covered = [m["message_id"] for m in [*kept, msg]]
        return [{"chunk_id": f"{mid}#m{window}", "message_id": mid, "seq": seq, "content": text, "covered_message_ids": covered}]
    raise ValueError(f"unknown chunk strategy '{strategy}'")
