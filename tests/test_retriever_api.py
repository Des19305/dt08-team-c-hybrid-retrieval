"""Test Retriever API (dữ liệu mẫu nhỏ trong test, không phải dữ liệu thật của nhóm A/B)."""

import pytest
from pydantic import ValidationError

from src.graph.prerequisite_expansion import PrerequisiteGraphExpander
from src.retriever_api import CurriculumRAGRetriever, RetrieverResponse, curriculum_rag_retriever

CARDS = [
    {"chunk_id": "c1", "skill_id": "linear_eq", "title": "Phương trình bậc nhất",
     "content": "Giải phương trình bậc nhất một ẩn", "curriculum_ref": "Toán 8 - Chương 3"},
    {"chunk_id": "c2", "skill_id": "arith", "title": "Phép tính số hữu tỉ",
     "content": "Cộng trừ nhân chia số hữu tỉ", "curriculum_ref": "Toán 7 - Chương 1", "summary": "Ôn tập số hữu tỉ"},
    {"chunk_id": "c3", "skill_id": "triangle", "title": "Tam giác",
     "content": "Tính chất tam giác cân", "curriculum_ref": "Toán 7 - Chương 4"},
]
GRAPH = PrerequisiteGraphExpander.from_edges([("arith", "linear_eq")])


def req(**kw):
    base = {"query": "giải phương trình bậc nhất", "skill_id": "linear_eq",
            "mode": "concept_lookup", "include_prerequisites": True}
    return {**base, **kw}


def make():
    return CurriculumRAGRetriever(CARDS, graph=GRAPH)


def test_output_contract_shape():
    out = curriculum_rag_retriever(req(), make())
    assert set(out) == {"retrieved_chunks", "prerequisite_concepts"}
    RetrieverResponse(**out)
    chunk = out["retrieved_chunks"][0]
    assert set(chunk) == {"chunk_id", "title", "content", "curriculum_ref", "relevance_score"}
    assert chunk["chunk_id"] == "c1"
    assert isinstance(chunk["relevance_score"], float)
    assert out["prerequisite_concepts"] == [
        {"skill_id": "arith", "title": "Phép tính số hữu tỉ", "summary": "Ôn tập số hữu tỉ"}
    ]


def test_without_prerequisites():
    out = curriculum_rag_retriever(req(include_prerequisites=False), make())
    assert out["prerequisite_concepts"] == []


def test_no_graph_gives_empty_prerequisites():
    out = curriculum_rag_retriever(req(), CurriculumRAGRetriever(CARDS))
    assert out["prerequisite_concepts"] == []


def test_empty_cards():
    out = curriculum_rag_retriever(req(), CurriculumRAGRetriever([]))
    assert out == {"retrieved_chunks": [], "prerequisite_concepts": []}


@pytest.mark.parametrize("bad", [
    req(mode="unknown"), req(query="  "), {"query": "x", "mode": "concept_lookup"}, req(query=None),
])
def test_invalid_input(bad):
    with pytest.raises(ValidationError):
        curriculum_rag_retriever(bad, make())


def test_all_modes_accepted():
    for m in ("remediate_step", "attempt_switch", "concept_lookup"):
        curriculum_rag_retriever(req(mode=m), make())


def test_with_fake_dense_embedder():
    class Fake:
        def encode(self, texts):
            import numpy as np
            return np.array([[len(t.split()), 1.0] for t in texts], dtype=float)

    r = CurriculumRAGRetriever(CARDS, embedder=Fake())
    out = curriculum_rag_retriever(req(), r)
    assert out["retrieved_chunks"]


def test_card_missing_id():
    with pytest.raises(ValueError):
        CurriculumRAGRetriever([{"content": "x"}])
