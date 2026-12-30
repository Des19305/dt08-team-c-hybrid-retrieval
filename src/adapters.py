"""Adapters chuyển đổi dữ liệu nguồn (External Schema) sang Canonical Internal Schema của Tiểu nhóm C.

Kiến trúc 3 tầng (Level 1):
- External Data (từ Nhóm A / Nhóm B): schema thực tế do nhóm nguồn quyết định.
- Adapter / Normalizer (module này): kiểm tra, ánh xạ và chuẩn hoá về schema nội bộ.
- Canonical Internal Schema: schema thống nhất dùng trong BM25, Dense, RRF, Graph Expansion và Retriever API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence

import networkx as nx

from .graph.prerequisite_expansion import PrerequisiteGraphExpander

CANONICAL_OPTIONAL_FIELDS = ("title", "skill_id", "curriculum_ref", "summary")
EdgeDirection = Literal["prerequisite_to_target", "target_to_prerequisite"]


def _normalize_id_value(value: Any, field_name: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"Trường '{field_name}' phải là chuỗi (hoặc số nguyên) không rỗng.")
    cleaned = str(value).strip()
    if not cleaned:
        raise ValueError(f"Trường '{field_name}' không được rỗng hoặc chỉ chứa khoảng trắng.")
    return cleaned


def _normalize_optional_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_knowledge_card(raw_card: Mapping[str, Any]) -> Dict[str, Any]:
    """Chuyển một knowledge card nguồn về Canonical Document Schema của Nhóm C.

    Canonical Document Schema:
        {
            "chunk_id": str,        # bắt buộc, không rỗng
            "content": str,         # bắt buộc, chuỗi không rỗng/không chỉ khoảng trắng
            "title": str,           # tuỳ chọn -> "" nếu thiếu hoặc None
            "skill_id": str,        # tuỳ chọn -> "" nếu thiếu hoặc None
            "curriculum_ref": str,  # tuỳ chọn -> "" nếu thiếu hoặc None
            "summary": str,         # tuỳ chọn -> "" nếu thiếu hoặc None
            ...                     # bảo toàn metadata mở rộng khác
        }

    Quy ước tương thích định danh của Nhóm C:
        - Trường chuẩn là ``chunk_id``.
        - Hỗ trợ alias tương thích ``id`` khi không có ``chunk_id``.
        - Nếu cả ``chunk_id`` và ``id`` cùng tồn tại (khác ``None``) nhưng khác giá trị -> raise ``ValueError``.
    """
    if not isinstance(raw_card, Mapping):
        raise ValueError("Knowledge card phải là một mapping/dict.")

    raw_chunk_id = raw_card.get("chunk_id")
    raw_id = raw_card.get("id")

    has_chunk_id = raw_chunk_id is not None
    has_id = raw_id is not None

    if not has_chunk_id and not has_id:
        raise ValueError("Mỗi knowledge card phải có định danh 'chunk_id' (hoặc alias 'id').")

    chunk_id = _normalize_id_value(raw_chunk_id, "chunk_id") if has_chunk_id else ""
    alias_id = _normalize_id_value(raw_id, "id") if has_id else ""

    if has_chunk_id and has_id and chunk_id != alias_id:
        raise ValueError(
            f"Xung đột định danh giữa 'chunk_id' ({chunk_id!r}) và 'id' ({alias_id!r})."
        )
    canonical_id = chunk_id if has_chunk_id else alias_id

    raw_content = raw_card.get("content")
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise ValueError(
            f"Knowledge card {canonical_id!r} phải có trường 'content' là chuỗi không rỗng."
        )

    canonical: Dict[str, Any] = {
        "chunk_id": canonical_id,
        "content": raw_content,
    }
    for field_name in CANONICAL_OPTIONAL_FIELDS:
        canonical[field_name] = _normalize_optional_str(raw_card.get(field_name))

    reserved = {"chunk_id", "id", "content", *CANONICAL_OPTIONAL_FIELDS}
    for key, val in raw_card.items():
        if key not in reserved:
            canonical[key] = val

    return canonical


def normalize_knowledge_cards(raw_cards: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Chuẩn hoá danh sách knowledge cards nguồn và kiểm tra trùng ``chunk_id``."""
    docs: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_cards:
        doc = normalize_knowledge_card(raw)
        cid = doc["chunk_id"]
        if cid in seen:
            raise ValueError(f"Trùng định danh 'chunk_id' trong corpus: {cid!r}.")
        seen.add(cid)
        docs.append(doc)
    return docs


def adapt_prerequisite_graph(
    raw_graph: nx.DiGraph,
    *,
    skill_id_attr: Optional[str] = None,
    title_attr: Optional[str] = "title",
    summary_attr: Optional[str] = "summary",
    edge_direction: EdgeDirection = "prerequisite_to_target",
) -> PrerequisiteGraphExpander:
    """Chuyển đổi đồ thị nguồn sang Canonical Prerequisite Graph của Nhóm C.

    Canonical Node Schema:
        {"skill_id": str, "title": str, "summary": str}

    Canonical Edge Convention:
        ``prerequisite_skill -> target_skill``

    Args:
        raw_graph: Đồ thị có hướng từ nguồn ngoài (ví dụ đọc từ GraphML).
        skill_id_attr: Tên thuộc tính node chứa ``skill_id``. Nếu ``None``, dùng chính node ID nguồn.
        title_attr: Tên thuộc tính node chứa tiêu đề (nếu ``None`` hoặc thiếu -> ``""``).
        summary_attr: Tên thuộc tính node chứa tóm tắt (nếu ``None`` hoặc thiếu -> ``""``).
        edge_direction: Chiều cạnh của đồ thị nguồn:
            - ``"prerequisite_to_target"``: giữ nguyên ``u -> v``.
            - ``"target_to_prerequisite"``: đảo thành ``v -> u`` để khớp quy ước nội bộ.

    Raises:
        ValueError: nếu ``edge_direction`` không hợp lệ, thiếu ``skill_id``, hoặc trùng ``skill_id``.
    """
    if edge_direction not in ("prerequisite_to_target", "target_to_prerequisite"):
        raise ValueError(
            "edge_direction phải là 'prerequisite_to_target' hoặc 'target_to_prerequisite'."
        )

    canonical_graph = nx.DiGraph()
    node_id_map: Dict[Any, str] = {}
    seen_skills: set[str] = set()

    for raw_node_id, attrs in raw_graph.nodes(data=True):
        if skill_id_attr is not None:
            raw_sid = attrs.get(skill_id_attr)
            if raw_sid is None:
                raise ValueError(
                    f"Node {raw_node_id!r} thiếu thuộc tính skill_id {skill_id_attr!r}."
                )
            sid = _normalize_id_value(raw_sid, skill_id_attr)
        else:
            sid = _normalize_id_value(raw_node_id, "node_id")

        if sid in seen_skills:
            raise ValueError(f"Trùng 'skill_id' sau khi ánh xạ đồ thị: {sid!r}.")
        seen_skills.add(sid)
        node_id_map[raw_node_id] = sid

        title = _normalize_optional_str(attrs.get(title_attr)) if title_attr else ""
        summary = _normalize_optional_str(attrs.get(summary_attr)) if summary_attr else ""
        canonical_graph.add_node(sid, skill_id=sid, title=title, summary=summary)

    for u, v in raw_graph.edges():
        cu = node_id_map[u]
        cv = node_id_map[v]
        if edge_direction == "prerequisite_to_target":
            canonical_graph.add_edge(cu, cv)
        else:
            canonical_graph.add_edge(cv, cu)

    return PrerequisiteGraphExpander(canonical_graph)


def load_prerequisite_graph(
    path: str,
    *,
    skill_id_attr: Optional[str] = None,
    title_attr: Optional[str] = "title",
    summary_attr: Optional[str] = "summary",
    edge_direction: EdgeDirection = "prerequisite_to_target",
) -> PrerequisiteGraphExpander:
    """Nạp file GraphML nguồn và chuẩn hoá qua ``adapt_prerequisite_graph``."""
    raw_graph = nx.DiGraph(nx.read_graphml(path))
    return adapt_prerequisite_graph(
        raw_graph,
        skill_id_attr=skill_id_attr,
        title_attr=title_attr,
        summary_attr=summary_attr,
        edge_direction=edge_direction,
    )
