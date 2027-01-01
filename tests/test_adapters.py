"""Kiểm thử Knowledge Card Adapter, Graph Adapter và Retrieval API (Canonical Internal Schema)."""

from __future__ import annotations

import networkx as nx
import pytest

from src.adapters import (
    adapt_prerequisite_graph,
    normalize_knowledge_card,
    normalize_knowledge_cards,
)
from src.retriever_api import CurriculumRAGRetriever, RetrieverResponse, curriculum_rag_retriever


# =====================================================================
# 1. Knowledge Card Adapter
# =====================================================================


def test_card_adapter_accepts_chunk_id():
    card = normalize_knowledge_card({"chunk_id": "c1", "content": "Định lý Pythagore"})
    assert card["chunk_id"] == "c1"
    assert card["content"] == "Định lý Pythagore"
    assert "id" not in card


def test_card_adapter_accepts_id_alias():
    card = normalize_knowledge_card({"id": "c2", "content": "Hằng đẳng thức"})
    assert card["chunk_id"] == "c2"
    assert card["content"] == "Hằng đẳng thức"


def test_card_adapter_accepts_matching_chunk_id_and_id():
    card = normalize_knowledge_card({"chunk_id": "c3", "id": "c3", "content": "Phương trình bậc nhất"})
    assert card["chunk_id"] == "c3"


def test_card_adapter_rejects_conflicting_chunk_id_and_id():
    with pytest.raises(ValueError, match="Xung đột định danh"):
        normalize_knowledge_card({"chunk_id": "c1", "id": "c2", "content": "Nội dung"})


def test_card_adapter_rejects_missing_both_ids():
    with pytest.raises(ValueError):
        normalize_knowledge_card({"content": "Nội dung không có ID"})
    with pytest.raises(ValueError):
        normalize_knowledge_card({"chunk_id": None, "id": None, "content": "Nội dung"})


@pytest.mark.parametrize("bad_content", [None, "", "   ", "\t\n"])
def test_card_adapter_rejects_invalid_content(bad_content):
    with pytest.raises(ValueError):
        normalize_knowledge_card({"chunk_id": "c1", "content": bad_content})


def test_card_adapter_normalizes_missing_optional_fields():
    card = normalize_knowledge_card({"chunk_id": "c1", "content": "Nội dung"})
    assert card["title"] == ""
    assert card["skill_id"] == ""
    assert card["curriculum_ref"] == ""
    assert card["summary"] == ""


def test_card_adapter_normalizes_none_optional_fields_never_string_none():
    card = normalize_knowledge_card(
        {
            "chunk_id": "c1",
            "content": "Nội dung",
            "title": None,
            "skill_id": None,
            "curriculum_ref": None,
            "summary": None,
        }
    )
    for field_name in ("title", "skill_id", "curriculum_ref", "summary"):
        assert card[field_name] == ""
        assert card[field_name] != "None"


def test_card_adapter_preserves_extra_metadata():
    card = normalize_knowledge_card(
        {
            "chunk_id": "c1",
            "content": "Nội dung",
            "topic": "Đại số",
            "grade": 8,
            "custom_meta": {"source": "dev"},
        }
    )
    assert card["topic"] == "Đại số"
    assert card["grade"] == 8
    assert card["custom_meta"] == {"source": "dev"}


def test_card_adapter_rejects_duplicate_chunk_ids():
    with pytest.raises(ValueError, match="Trùng định danh"):
        normalize_knowledge_cards(
            [
                {"chunk_id": "dup", "content": "A"},
                {"id": "dup", "content": "B"},
            ]
        )


# =====================================================================
# 2. Graph Adapter
# =====================================================================


def test_graph_adapter_empty_graph():
    expander = adapt_prerequisite_graph(nx.DiGraph())
    assert expander.get_prerequisites("any_skill", depth=1) == []
    assert expander.get_prerequisites("any_skill", depth=2) == []


def test_graph_adapter_missing_or_none_node_attrs():
    raw = nx.DiGraph()
    raw.add_node("skill_a")  # thiếu title và summary
    raw.add_node("skill_b", title=None, summary=None)
    raw.add_edge("skill_a", "skill_b")

    expander = adapt_prerequisite_graph(raw)
    assert expander.get_node_attr("skill_a", "title") == ""
    assert expander.get_node_attr("skill_a", "summary") == ""
    assert expander.get_node_attr("skill_b", "title") == ""
    assert expander.get_node_attr("skill_b", "summary") == ""


def test_graph_adapter_node_id_different_from_skill_id():
    raw = nx.DiGraph()
    raw.add_node("N001", skill_code="arith.basic", label="Số học cơ bản", desc="Cộng trừ nhân chia")
    raw.add_node("N002", skill_code="alg.linear", label="Phương trình bậc nhất", desc="Giải ax+b=0")
    raw.add_edge("N001", "N002")

    expander = adapt_prerequisite_graph(
        raw,
        skill_id_attr="skill_code",
        title_attr="label",
        summary_attr="desc",
        edge_direction="prerequisite_to_target",
    )
    prereqs = expander.get_prerequisites("alg.linear", depth=1)
    assert prereqs == [{"skill_id": "arith.basic", "depth": 1}]
    assert expander.get_node_attr("arith.basic", "title") == "Số học cơ bản"
    assert expander.get_node_attr("arith.basic", "summary") == "Cộng trừ nhân chia"


def test_graph_adapter_edge_direction_configured_reverse():
    # Đồ thị nguồn có chiều target -> prerequisite, cấu hình tường minh để đảo về canonical prerequisite -> target
    raw = nx.DiGraph()
    raw.add_node("linear_eq", title="Phương trình bậc nhất")
    raw.add_node("rational_num", title="Số hữu tỉ")
    raw.add_edge("linear_eq", "rational_num")  # target -> prerequisite trong nguồn

    expander = adapt_prerequisite_graph(raw, edge_direction="target_to_prerequisite")
    assert expander.get_prerequisites("linear_eq", depth=1) == [{"skill_id": "rational_num", "depth": 1}]
    assert expander.get_prerequisites("rational_num", depth=1) == []


def test_graph_adapter_invalid_edge_direction():
    with pytest.raises(ValueError):
        adapt_prerequisite_graph(nx.DiGraph(), edge_direction="unknown")  # type: ignore[arg-type]


def test_graph_adapter_cycle_and_depth_1_and_2():
    # Chuỗi s1 -> s2 -> s3 và chu trình s3 -> s2
    raw = nx.DiGraph()
    raw.add_edges_from([("s1", "s2"), ("s2", "s3"), ("s3", "s2")])
    expander = adapt_prerequisite_graph(raw)

    d1 = expander.get_prerequisites("s3", depth=1)
    assert d1 == [{"skill_id": "s2", "depth": 1}]

    d2 = expander.get_prerequisites("s3", depth=2)
    assert d2 == [{"skill_id": "s2", "depth": 1}, {"skill_id": "s1", "depth": 2}]
    assert all(item["skill_id"] != "s3" for item in d2)


def test_graph_adapter_unknown_skill_returns_empty():
    raw = nx.DiGraph()
    raw.add_edge("s1", "s2")
    expander = adapt_prerequisite_graph(raw)
    assert expander.get_prerequisites("non_existent_skill", depth=2) == []


# =====================================================================
# 3. Retrieval API (Canonical Schema & Defensive None Handling)
# =====================================================================


def test_api_empty_corpus_and_no_match():
    empty_retriever = CurriculumRAGRetriever([])
    res_empty = curriculum_rag_retriever(
        {
            "query": "định lý pythagore",
            "skill_id": "geo.pythagore",
            "mode": "concept_lookup",
            "include_prerequisites": True,
        },
        empty_retriever,
    )
    assert res_empty == {"retrieved_chunks": [], "prerequisite_concepts": []}

    retriever = CurriculumRAGRetriever([{"chunk_id": "c1", "content": "Phương trình bậc nhất"}])
    res_no_match = curriculum_rag_retriever(
        {
            "query": "zzzz_khong_khop",
            "skill_id": "alg.linear",
            "mode": "concept_lookup",
            "include_prerequisites": False,
        },
        retriever,
    )
    assert res_no_match == {"retrieved_chunks": [], "prerequisite_concepts": []}


def test_api_optional_none_metadata_never_serialized_as_string_none():
    cards = [
        {
            "chunk_id": "c1",
            "content": "Giải phương trình bậc nhất một ẩn",
            "title": None,
            "skill_id": "linear_eq",
            "curriculum_ref": None,
            "summary": None,
        },
        {
            "chunk_id": "c2",
            "content": "Định lý Pythagore trong tam giác vuông",
            "title": "Pythagore",
            "skill_id": "pythagore",
            "curriculum_ref": "Toán 8",
            "summary": "Tổng bình phương hai cạnh góc vuông",
        },
        {
            "chunk_id": "c3",
            "content": "Số nguyên tố và hợp số tự nhiên",
            "title": "Số nguyên tố",
            "skill_id": "primes",
            "curriculum_ref": "Toán 6",
            "summary": "Khái niệm số nguyên tố",
        },
    ]
    # Node tiên quyết không có card tương ứng và có title/summary = None
    raw_graph = nx.DiGraph()
    raw_graph.add_node("arith", title=None, summary=None)
    raw_graph.add_node("linear_eq", title=None, summary=None)
    raw_graph.add_edge("arith", "linear_eq")
    graph = adapt_prerequisite_graph(raw_graph)

    retriever = CurriculumRAGRetriever(cards, graph=graph)
    out = curriculum_rag_retriever(
        {
            "query": "phương trình bậc nhất",
            "skill_id": "linear_eq",
            "mode": "remediate_step",
            "include_prerequisites": True,
        },
        retriever,
    )
    validated = RetrieverResponse(**out)
    assert len(validated.retrieved_chunks) == 1
    chunk = validated.retrieved_chunks[0]
    assert chunk.chunk_id == "c1"
    assert chunk.title == ""
    assert chunk.curriculum_ref == ""
    assert "None" not in (chunk.title, chunk.curriculum_ref, chunk.content)

    # Skill tiên quyết không có card tương ứng: title fallback về skill_id, summary về ""
    assert validated.prerequisite_concepts == [
        {"skill_id": "arith", "title": "arith", "summary": ""}
    ] or (
        len(validated.prerequisite_concepts) == 1
        and validated.prerequisite_concepts[0].skill_id == "arith"
        and validated.prerequisite_concepts[0].title == "arith"
        and validated.prerequisite_concepts[0].summary == ""
    )


def test_api_without_graph_and_without_prerequisites():
    cards = [
        {"id": "c1", "skill_id": "s2", "title": "T2", "content": "Nội dung mẫu toán học"},
        {"id": "c2", "skill_id": "s3", "title": "T3", "content": "Hình học đường tròn và góc nội tiếp"},
        {"id": "c3", "skill_id": "s4", "title": "T4", "content": "Số nguyên tố và bội chung nhỏ nhất"},
    ]
    raw_graph = nx.DiGraph()
    raw_graph.add_node("s1", title="Tiên quyết 1", summary="Tóm tắt 1")
    raw_graph.add_node("s2", title="Kỹ năng 2", summary="Tóm tắt 2")
    raw_graph.add_edge("s1", "s2")
    graph = adapt_prerequisite_graph(raw_graph)

    # Không có graph
    out_no_graph = curriculum_rag_retriever(
        {
            "query": "nội dung mẫu",
            "skill_id": "s2",
            "mode": "concept_lookup",
            "include_prerequisites": True,
        },
        CurriculumRAGRetriever(cards, graph=None),
    )
    assert out_no_graph["prerequisite_concepts"] == []
    assert len(out_no_graph["retrieved_chunks"]) >= 1
    assert out_no_graph["retrieved_chunks"][0]["chunk_id"] == "c1"

    # Có graph nhưng include_prerequisites=False
    out_disabled = curriculum_rag_retriever(
        {
            "query": "nội dung mẫu",
            "skill_id": "s2",
            "mode": "attempt_switch",
            "include_prerequisites": False,
        },
        CurriculumRAGRetriever(cards, graph=graph),
    )
    assert out_disabled["prerequisite_concepts"] == []

    # Có graph và include_prerequisites=True (skill s1 không có card -> lấy từ graph node)
    out_enabled = curriculum_rag_retriever(
        {
            "query": "nội dung mẫu",
            "skill_id": "s2",
            "mode": "attempt_switch",
            "include_prerequisites": True,
        },
        CurriculumRAGRetriever(cards, graph=graph),
    )
    assert out_enabled["prerequisite_concepts"] == [
        {"skill_id": "s1", "title": "Tiên quyết 1", "summary": "Tóm tắt 1"}
    ]
