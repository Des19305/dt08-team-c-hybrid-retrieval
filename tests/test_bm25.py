"""Test BM25Retriever."""

import pytest

from src.retrieval.bm25_retriever import BM25Retriever

CORPUS = [
    {"id": "d1", "content": "Phương trình bậc nhất một ẩn ax + b = 0", "title": "PT bậc nhất"},
    {"id": "d2", "content": "Định lý Pythagore trong tam giác vuông"},
    {"id": "d3", "content": "Hằng đẳng thức đáng nhớ (a+b)^2"},
]


def make():
    r = BM25Retriever()
    r.index(CORPUS)
    return r


def test_search_ranks_relevant_first_and_keeps_metadata():
    res = make().search("phương trình bậc nhất", top_k=2)
    assert res[0].doc_id == "d1"
    assert res[0].document["title"] == "PT bậc nhất"
    assert res[0].score > 0
    assert len(res) <= 2


def test_scores_descending():
    res = make().search("tam giác vuông phương trình", top_k=3)
    scores = [r.score for r in res]
    assert scores == sorted(scores, reverse=True)


def test_empty_corpus_returns_empty():
    r = BM25Retriever()
    r.index([])
    assert r.search("abc") == []


def test_unindexed_returns_empty():
    assert BM25Retriever().search("abc") == []


@pytest.mark.parametrize("bad", ["", "   ", None, 123])
def test_invalid_query(bad):
    with pytest.raises(ValueError):
        make().search(bad)


def test_invalid_top_k():
    with pytest.raises(ValueError):
        make().search("x", top_k=0)


def test_invalid_corpus():
    with pytest.raises(ValueError):
        BM25Retriever().index([{"id": "a"}])
    with pytest.raises(ValueError):
        BM25Retriever().index([{"id": "a", "content": "x"}, {"id": "a", "content": "y"}])


def test_no_match_returns_empty():
    assert make().search("zzzz") == []
