"""Context aggregation: dedup, token budget, chronological ordering, provenance."""
from __future__ import annotations
import re

from app.schemas.retrieval import ContextItem, ContextObject, RetrievedItem

_W = re.compile(r"[a-z0-9]+")


def est_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))


def _jacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class ContextAggregator:
    def __init__(self, token_budget: int = 600, dup_threshold: float = 0.85):
        self.budget, self.dup = token_budget, dup_threshold

    def aggregate(self, query: str, items: list[RetrievedItem], token_budget: int | None = None,
                  watermark: int = 0, pending: int = 0) -> ContextObject:
        budget = token_budget or self.budget
        kept: list[RetrievedItem] = []
        sigs: list[set] = []
        used = dups = over = 0
        for it in sorted(items, key=lambda x: x.rank):          # best evidence first claims the budget
            sig = set(_W.findall(it.content.lower()))
            if any(_jacc(sig, s) >= self.dup for s in sigs):
                dups += 1; continue
            cost = est_tokens(it.content) + 8                    # +8 for speaker/timestamp/id framing
            if used + cost > budget:
                over += 1; continue
            kept.append(it); sigs.append(sig); used += cost
        kept.sort(key=lambda x: x.seq)                           # chronological presentation
        ctx = [ContextItem(message_id=i.message_id, seq=i.seq, speaker=i.speaker, timestamp=i.timestamp,
                           content=i.content, score=i.score, superseded=i.superseded, superseded_by=i.superseded_by) for i in kept]
        return ContextObject(query=query, token_budget=budget, tokens_used=used, dropped_duplicates=dups,
                             dropped_over_budget=over, items=ctx, source_message_ids=[c.message_id for c in ctx],
                             watermark=watermark, pending_unindexed=pending)


def render_context(ctx: ContextObject) -> str:
    """Prompt text. Superseded evidence is labelled, not hidden, so the LLM can see that it was replaced."""
    return "\n".join(f"[{c.message_id} | {c.timestamp.isoformat()} | {c.speaker}]"
                     f"{' [SUPERSEDED by ' + c.superseded_by + ']' if c.superseded else ''} {c.content}" for c in ctx.items)


def full_chat_context(query: str, messages: list[dict], budget: int, watermark: int = 0, pending: int = 0) -> ContextObject:
    """Router 'send the whole live chat' path: every non-deleted message in order, nothing searched, nothing missed."""
    from datetime import datetime
    items = [ContextItem(message_id=m["message_id"], seq=m["seq"], speaker=m["speaker"], timestamp=datetime.fromisoformat(m["timestamp"]),
                         content=m["content"], score=0.0, superseded=bool(m.get("superseded_by")), superseded_by=m.get("superseded_by"))
             for m in messages]
    return ContextObject(query=query, token_budget=budget, tokens_used=sum(est_tokens(m["content"]) + 8 for m in messages),
                         dropped_duplicates=0, dropped_over_budget=0, items=items,
                         source_message_ids=[i.message_id for i in items], watermark=watermark, pending_unindexed=pending)
