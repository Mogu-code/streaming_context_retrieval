from datetime import datetime, timezone
from app.rag.aggregator import ContextAggregator
from app.rag.contextualizer import Contextualizer
from app.schemas.retrieval import RetrievedItem


def item(i, text, rank):
    return RetrievedItem(rank=rank, message_id=f"m{i}", chunk_id=f"m{i}#0", seq=i, speaker="u",
                         timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc), content=text, score=1.0)


def test_aggregator_dedups_orders_and_budgets():
    items = [item(9, "We use Qdrant for vector storage", 1), item(3, "We use Qdrant for vector storage!", 2),
             item(5, "FastAPI is the backend " + "word " * 100, 3), item(1, "Early constraint: CPU only", 4)]
    ctx = ContextAggregator(token_budget=60).aggregate("q", items)
    assert ctx.dropped_duplicates == 1 and ctx.dropped_over_budget == 1
    assert [i.seq for i in ctx.items] == sorted(i.seq for i in ctx.items) == [1, 9]
    assert ctx.source_message_ids == ["m1", "m9"] and ctx.tokens_used <= 60


def test_contextualizer_expands_only_referential_queries(loaded):
    c, s = loaded
    ctx = Contextualizer(c.app.state.c.sql)
    sid = s["session_id"]
    assert ctx.contextualize(sid, "Describe the entire evaluation methodology in detail please") == \
        "Describe the entire evaluation methodology in detail please"
    assert len(ctx.contextualize(sid, "How should we connect these two?").split()) > 6


def test_rag_endpoint_extractive_fallback_without_key(loaded):
    c, s = loaded
    r = c.post("/rag/query", json={"query_id": "r1", "session_id": s["session_id"], "assistant_id": "A",
                                   "query": "How should we connect the vector database and the backend?", "top_k": 6, "contextualize": True}).json()
    assert r["provider"] == "extractive" and r["context"]["items"] and r["context"]["source_message_ids"]
    assert r["end_to_end_ms"] >= r["retrieval_latency_ms"]
    assert "[m" in r["answer"]
