"""Test DenseRetriever bằng embedder giả lập (không cần internet)."""

import numpy as np
import pytest

from src.retrieval.dense_retriever import DenseRetriever

VOCAB = ["phương", "trình", "tam", "giác", "hàm", "số"]


class FakeEmbedder:
    """Bag-of-words trên VOCAB nhỏ."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        return np.array([[t.lower().split().count(w) for w in VOCAB] for t in texts], dtype=float)


CORPUS = [
    {"id": "a", "content": "phương trình"},
    {"id": "b", "content": "tam giác"},
    {"id": "c", "content": "hàm số"},
]


def make():
    r = DenseRetriever(embedder=FakeEmbedder())
    r.index(CORPUS)
    return r


def test_cosine_ranking():
    res = make().search("tam giác", top_k=2)
    assert res[0].doc_id == "b"
    assert res[0].score == pytest.approx(1.0)
    assert len(res) == 2


def test_construction_does_not_load_model():
    # Không truyền embedder: chỉ tạo đối tượng, không được tải model.
    r = DenseRetriever()
    assert r._matrix is None
    assert r.search("abc") == []


def test_empty_corpus():
    r = DenseRetriever(embedder=FakeEmbedder())
    r.index([])
    assert r.search("abc") == []


@pytest.mark.parametrize("bad", ["", "  ", None])
def test_invalid_query(bad):
    with pytest.raises(ValueError):
        make().search(bad)


def test_invalid_top_k():
    with pytest.raises(ValueError):
        make().search("tam", top_k=-1)


def test_load_index_precomputed():
    r = DenseRetriever(embedder=FakeEmbedder())
    m = FakeEmbedder().encode([d["content"] for d in CORPUS])
    r.load_index(m, CORPUS)
    assert r.search("hàm số", top_k=1)[0].doc_id == "c"


def test_load_index_shape_mismatch():
    with pytest.raises(ValueError):
        DenseRetriever(embedder=FakeEmbedder()).load_index(np.zeros((2, 6)), CORPUS)


def test_zero_vector_query_does_not_crash():
    res = make().search("xyz", top_k=3)
    assert all(r.score == 0.0 for r in res)
