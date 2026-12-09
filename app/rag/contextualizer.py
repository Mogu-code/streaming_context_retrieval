"""Query contextualisation for sequential interactions.

Rule-based (no LLM needed): if the query is short or contains references ("it", "these two", "that"),
append the content words of the most recent turns so retrieval can find the antecedents.
This is a deliberately simple baseline; an LLM query-rewriter can replace it behind the same interface.
"""
from __future__ import annotations
import re

_REF = re.compile(r"\b(it|its|they|them|their|these|those|this|that|both|former|latter|same|above|earlier|previous(ly)?)\b", re.I)


class Contextualizer:
    def __init__(self, sqlite, turns: int = 3, max_words: int = 40, short_words: int = 6):
        self.sql, self.turns, self.max_words, self.short = sqlite, turns, max_words, short_words

    def needs_context(self, query: str) -> bool:
        return bool(_REF.search(query)) or len(query.split()) <= self.short

    def contextualize(self, session_id: str, query: str) -> str:
        if not self.needs_context(query):
            return query
        recent = self.sql.recent_messages(session_id, self.turns)
        extra = " ".join(m["content"] for m in reversed(recent)).split()[: self.max_words]
        return f"{query} {' '.join(extra)}".strip() if extra else query
