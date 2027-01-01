"""Test PrerequisiteGraphExpander và đồ thị tiên quyết mẫu Toán THCS."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from src.adapters import load_prerequisite_graph
from src.graph.prerequisite_expansion import PrerequisiteGraphExpander
from src.retriever_api import (
    CurriculumRAGRetriever,
    RetrieverResponse,
    curriculum_rag_retriever,
    load_knowledge_cards,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CARDS_PATH = REPO_ROOT / "data" / "sample" / "sample_knowledge_cards.json"
SAMPLE_GRAPH_PATH = REPO_ROOT / "data" / "sample" / "sample_math_kg.graphml"

# a -> b -> c -> d ; x -> c ; chu trình: d -> c
EDGES = [("a", "b"), ("b", "c"), ("c", "d"), ("x", "c"), ("d", "c")]


def ids(res):
    return [r["skill_id"] for r in res]


def make():
    return PrerequisiteGraphExpander.from_edges(EDGES)


def test_depth_one():
    assert ids(make().get_prerequisites("d", depth=1)) == ["c"]


def test_depth_two_with_depth_labels():
    res = make().get_prerequisites("c", depth=2)
    assert ids(res) == ["b", "d", "x", "a"]
    assert {r["skill_id"]: r["depth"] for r in res} == {"b": 1, "d": 1, "x": 1, "a": 2}


def test_cycle_no_self_no_duplicates():
    res = ids(make().get_prerequisites("c", depth=2))
    assert "c" not in res and len(res) == len(set(res))


def test_max_nodes_limit():
    assert len(make().get_prerequisites("c", depth=2, max_nodes=2)) == 2
    assert make().get_prerequisites("c", depth=2, max_nodes=0) == []


def test_unknown_skill_and_empty_graph():
    assert make().get_prerequisites("nope") == []
    assert PrerequisiteGraphExpander().get_prerequisites("a") == []


def test_no_prerequisites():
    assert make().get_prerequisites("a", depth=2) == []


@pytest.mark.parametrize("depth", [0, 3, -1])
def test_invalid_depth(depth):
    with pytest.raises(ValueError):
        make().get_prerequisites("c", depth=depth)


def test_invalid_max_nodes():
    with pytest.raises(ValueError):
        make().get_prerequisites("c", max_nodes=-1)


def test_get_node_attr_handles_none_and_missing():
    g = nx.DiGraph()
    g.add_node("skill_a", title=None, summary=None)
    g.add_node("skill_b", title="Định lý Pythagore")
    expander = PrerequisiteGraphExpander(g)

    assert expander.get_node_attr("skill_a", "title") == ""
    assert expander.get_node_attr("skill_a", "title", default="fallback") == "fallback"
    assert expander.get_node_attr("skill_a", "summary") == ""
    assert expander.get_node_attr("skill_a", "title") != "None"

    assert expander.get_node_attr("skill_b", "title") == "Định lý Pythagore"
    assert expander.get_node_attr("skill_b", "summary", default="chưa có") == "chưa có"
    assert expander.get_node_attr("missing_skill", "title", default="unknown") == "unknown"


def test_from_graphml_round_trip(tmp_path: Path):
    g = nx.DiGraph()
    g.add_node("s1", title="Số hữu tỉ", summary="Phân số a/b")
    g.add_node("s2", title="Phương trình bậc nhất", summary="Giải ax + b = 0")
    g.add_node("s3", title="Phương trình bậc hai", summary="Giải ax^2 + bx + c = 0")
    g.add_edges_from([("s1", "s2"), ("s2", "s3")])

    graphml_path = tmp_path / "round_trip.graphml"
    nx.write_graphml(g, graphml_path, encoding="utf-8")

    loaded = PrerequisiteGraphExpander.from_graphml(str(graphml_path))
    assert loaded.get_prerequisites("s3", depth=1) == [{"skill_id": "s2", "depth": 1}]
    assert loaded.get_prerequisites("s3", depth=2) == [
        {"skill_id": "s2", "depth": 1},
        {"skill_id": "s1", "depth": 2},
    ]
    assert loaded.get_node_attr("s1", "title") == "Số hữu tỉ"
    assert loaded.get_node_attr("s1", "summary") == "Phân số a/b"
    assert loaded.get_node_attr("s2", "missing_attr", default="N/A") == "N/A"


def test_from_graphml_rejects_undirected_graph(tmp_path: Path):
    undirected = nx.Graph()
    undirected.add_node("s1", title="Kỹ năng 1", summary="Tóm tắt 1")
    undirected.add_node("s2", title="Kỹ năng 2", summary="Tóm tắt 2")
    undirected.add_edge("s1", "s2")

    undirected_path = tmp_path / "undirected.graphml"
    nx.write_graphml(undirected, undirected_path, encoding="utf-8")

    with pytest.raises(ValueError, match="có hướng|directed"):
        PrerequisiteGraphExpander.from_graphml(str(undirected_path))


def test_sample_math_kg_valid_dag_and_full_skill_coverage():
    assert SAMPLE_GRAPH_PATH.exists(), f"Thiếu file đồ thị mẫu: {SAMPLE_GRAPH_PATH}"
    with SAMPLE_CARDS_PATH.open(encoding="utf-8") as f:
        sample_cards = json.load(f)
    expected_skills = {card["skill_id"] for card in sample_cards}
    assert len(expected_skills) == 22

    direct_expander = PrerequisiteGraphExpander.from_graphml(str(SAMPLE_GRAPH_PATH))
    adapted_expander = load_prerequisite_graph(str(SAMPLE_GRAPH_PATH))

    for expander in (direct_expander, adapted_expander):
        assert nx.is_directed(expander.graph)
        assert nx.is_directed_acyclic_graph(expander.graph)
        assert set(expander.graph.nodes) == expected_skills

        for sid in expected_skills:
            title = expander.get_node_attr(sid, "title")
            summary = expander.get_node_attr(sid, "summary")
            assert isinstance(title, str) and title.strip() and title != "None"
            assert isinstance(summary, str) and summary.strip() and summary != "None"


def test_sample_math_kg_depth_1_and_depth_2_traversal():
    expander = PrerequisiteGraphExpander.from_graphml(str(SAMPLE_GRAPH_PATH))

    # Gốc chương trình không có tiên quyết trong phạm vi mẫu
    assert expander.get_prerequisites("arithmetic.prime_numbers", depth=2) == []

    # Depth 1 & Depth 2 cho Định lý Viète
    viete_d1 = expander.get_prerequisites("equations.viete_theorem", depth=1)
    assert viete_d1 == [{"skill_id": "equations.quadratic_one_var", "depth": 1}]

    viete_d2 = expander.get_prerequisites("equations.viete_theorem", depth=2)
    assert viete_d2 == [
        {"skill_id": "equations.quadratic_one_var", "depth": 1},
        {"skill_id": "algebra.factoring_polynomials", "depth": 2},
        {"skill_id": "arithmetic.square_root", "depth": 2},
        {"skill_id": "equations.linear_one_var", "depth": 2},
    ]

    # Depth 1 & Depth 2 cho Tỉ số lượng giác của góc nhọn
    trig_d1 = expander.get_prerequisites("geometry.trigonometric_ratios", depth=1)
    assert trig_d1 == [
        {"skill_id": "geometry.pythagorean_theorem", "depth": 1},
        {"skill_id": "geometry.similar_triangles", "depth": 1},
    ]
    trig_d2 = expander.get_prerequisites("geometry.trigonometric_ratios", depth=2)
    assert trig_d2 == [
        {"skill_id": "geometry.pythagorean_theorem", "depth": 1},
        {"skill_id": "geometry.similar_triangles", "depth": 1},
        {"skill_id": "arithmetic.exponents", "depth": 2},
        {"skill_id": "geometry.thales_theorem", "depth": 2},
    ]


def test_sample_math_kg_end_to_end_with_retriever_api():
    cards = load_knowledge_cards(str(SAMPLE_CARDS_PATH))
    graph = load_prerequisite_graph(str(SAMPLE_GRAPH_PATH))
    retriever = CurriculumRAGRetriever(cards, graph=graph, graph_depth=2, max_prerequisites=5)

    out = curriculum_rag_retriever(
        {
            "query": "định lý viète tổng tích hai nghiệm phương trình bậc hai",
            "skill_id": "equations.viete_theorem",
            "mode": "remediate_step",
            "include_prerequisites": True,
        },
        retriever,
    )
    validated = RetrieverResponse(**out)
    assert len(validated.retrieved_chunks) > 0
    assert validated.retrieved_chunks[0].chunk_id == "sample_eq_05"

    prereq_ids = [item.skill_id for item in validated.prerequisite_concepts]
    assert prereq_ids == [
        "equations.quadratic_one_var",
        "algebra.factoring_polynomials",
        "arithmetic.square_root",
        "equations.linear_one_var",
    ]
    for item in validated.prerequisite_concepts:
        assert item.title and item.title != "None"
        assert item.summary and item.summary != "None"

    out_no_prereqs = curriculum_rag_retriever(
        {
            "query": "định lý viète tổng tích hai nghiệm phương trình bậc hai",
            "skill_id": "equations.viete_theorem",
            "mode": "concept_lookup",
            "include_prerequisites": False,
        },
        retriever,
    )
    assert out_no_prereqs["prerequisite_concepts"] == []
