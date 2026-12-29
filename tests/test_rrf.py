"""Test Reciprocal Rank Fusion."""

import pytest

from src.retrieval.rrf_fusion import reciprocal_rank_fusion
from src.retrieval.types import ScoredDocument


def L(*ids):
    return [ScoredDocument(i, 1.0, {"id": i, "title": f"t-{i}"}) for i in ids]


def test_formula_and_overlap():
    res = reciprocal_rank_fusion([L("a", "b"), L("b", "c")], k=60)
    by = {r.doc_id: r.score for r in res}
    assert by["a"] == pytest.approx(1 / 61)
    assert by["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert by["c"] == pytest.approx(1 / 62)
    assert [r.doc_id for r in res] == ["b", "a", "c"]


def test_metadata_preserved():
    res = reciprocal_rank_fusion([L("a")])
    assert res[0].document["title"] == "t-a"


def test_custom_k_and_top_k():
    res = reciprocal_rank_fusion([L("a", "b", "c")], k=1, top_k=2)
    assert len(res) == 2
    assert res[0].score == pytest.approx(1 / 2)


def test_empty_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_duplicate_within_list_counted_once():
    res = reciprocal_rank_fusion([L("a", "a")], k=60)
    assert res[0].score == pytest.approx(1 / 61)


def test_invalid_params():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([L("a")], k=-1)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([L("a")], top_k=0)
