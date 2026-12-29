"""Mở rộng đồ thị tiên quyết 1–2 bước (Prerequisite Graph Expansion).

Quy ước cạnh: ``A -> B`` nghĩa là "A là kỹ năng tiên quyết của B".
Nạp ``vn_math_kg.graphml`` (nhóm B) được hỗ trợ qua ``from_graphml`` nhưng chưa được kiểm thử
với dữ liệu thật vì file chưa được bàn giao; schema thuộc tính node (ví dụ ``title``) cần thống nhất với nhóm B.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx

MAX_DEPTH = 2


class PrerequisiteGraphExpander:
    """Tìm các kỹ năng tiên quyết theo BFS, giới hạn độ sâu và số node."""

    def __init__(self, graph: Optional[nx.DiGraph] = None) -> None:
        self.graph: nx.DiGraph = graph if graph is not None else nx.DiGraph()

    @classmethod
    def from_edges(cls, edges: Iterable[Tuple[str, str]]) -> "PrerequisiteGraphExpander":
        """Tạo từ danh sách cặp ``(tiên_quyết, kỹ_năng)``."""
        g = nx.DiGraph()
        g.add_edges_from((str(a), str(b)) for a, b in edges)
        return cls(g)

    @classmethod
    def from_graphml(cls, path: str) -> "PrerequisiteGraphExpander":
        """Nạp đồ thị từ file GraphML (ví dụ ``vn_math_kg.graphml``)."""
        return cls(nx.DiGraph(nx.read_graphml(path)))

    def get_prerequisites(
        self, skill_id: str, depth: int = 1, max_nodes: Optional[int] = None
    ) -> List[Dict[str, object]]:
        """Trả về các tiên quyết của ``skill_id`` dạng ``[{"skill_id", "depth"}, ...]``.

        Thứ tự: gần trước (depth 1 rồi depth 2), ổn định theo tên. Không lặp node,
        không bao gồm chính ``skill_id`` (kể cả khi đồ thị có chu trình).
        Skill không tồn tại trong đồ thị -> danh sách rỗng.

        Raises:
            ValueError: ``depth`` ngoài [1, 2] hoặc ``max_nodes`` < 0.
        """
        if not 1 <= depth <= MAX_DEPTH:
            raise ValueError(f"depth phải nằm trong [1, {MAX_DEPTH}].")
        if max_nodes is not None and max_nodes < 0:
            raise ValueError("max_nodes phải >= 0.")
        skill_id = str(skill_id)
        if skill_id not in self.graph:
            return []

        visited = {skill_id}
        result: List[Dict[str, object]] = []
        queue = deque([(skill_id, 0)])
        while queue:
            node, d = queue.popleft()
            if d == depth:
                continue
            for pre in sorted(self.graph.predecessors(node), key=str):
                if pre in visited:
                    continue
                if max_nodes is not None and len(result) >= max_nodes:
                    return result
                visited.add(pre)
                result.append({"skill_id": pre, "depth": d + 1})
                queue.append((pre, d + 1))
        return result

    def get_node_attr(self, skill_id: str, attr: str, default: str = "") -> str:
        """Lấy thuộc tính chuỗi của node (ví dụ ``title``, ``summary``)."""
        if skill_id not in self.graph:
            return default
        return str(self.graph.nodes[skill_id].get(attr, default))
