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
    if len(text) <= max_chars:
        return [text]
    parts, cur = [], ""
    for s in _SENT.split(text):
        while len(s) > max_chars:                       # hard-split pathological sentences
            parts.append(s[:max_chars]); s = s[max_chars:]
        if cur and len(cur) + len(s) + 1 > max_chars:
            parts.append(cur); cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        parts.append(cur)
    return parts


def chunk_message(msg: dict, previous: list[dict], strategy: str, max_chars: int, window: int) -> list[dict]:
    mid, seq = msg["message_id"], msg["seq"]
    if strategy == "message":
        return [{"chunk_id": f"{mid}#{i}", "message_id": mid, "seq": seq, "content": part, "covered_message_ids": [mid]}
                for i, part in enumerate(_split(msg["content"], max_chars))]
    if strategy == "merged":
        ctx = previous[-(window - 1):] if window > 1 else []
        text = " ".join(f'{m["speaker"]}: {m["content"]}' for m in [*ctx, msg])
        covered = [m["message_id"] for m in [*ctx, msg]]
        return [{"chunk_id": f"{mid}#m{window}", "message_id": mid, "seq": seq, "content": text[: max_chars * window],
                 "covered_message_ids": covered}]
    raise ValueError(f"unknown chunk strategy '{strategy}'")
