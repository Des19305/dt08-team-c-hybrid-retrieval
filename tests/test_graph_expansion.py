"""Test PrerequisiteGraphExpander."""

import pytest

from src.graph.prerequisite_expansion import PrerequisiteGraphExpander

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
