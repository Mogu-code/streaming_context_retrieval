from app.retrieval.fusion import rrf
from app.storage.sqlite_store import fts_query


def test_rrf_math_and_order():
    out = rrf({"dense": ["a", "b", "c"], "sparse": ["b", "a", "d"]}, k=60)
    ids = [d for d, _, _ in out]
    assert ids[:2] == ["a", "b"] and set(ids) == {"a", "b", "c", "d"}
    score_a = dict((d, s) for d, s, _ in out)["a"]
    assert abs(score_a - (1 / 61 + 1 / 62)) < 1e-12


def test_rrf_doc_in_both_lists_beats_single_list_top():
    out = rrf({"x": ["only_x", "both"], "y": ["both"]}, k=60)
    assert out[0][0] == "both" and sorted(out[0][2]) == ["x", "y"]


def test_fts_query_sanitises():
    assert fts_query('what "is" (this)?') == '"what" OR "is" OR "this"'
    assert fts_query("!!! ??") == ""
