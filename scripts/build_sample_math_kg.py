"""Sinh đồ thị tiên quyết mẫu cho Toán THCS theo Canonical Prerequisite Graph Schema.

Đồ thị kết quả (`data/sample/sample_math_kg.graphml`) là một DAG có hướng (`nx.DiGraph`),
phủ đủ toàn bộ 22 `skill_id` duy nhất có trong `data/sample/sample_knowledge_cards.json`.

Quy ước Canonical Schema:
- Node ID: `skill_id` (khớp 1-1 với `sample_knowledge_cards.json`).
- Thuộc tính node: `title` (str), `summary` (str) — không rỗng, không `"None"`.
- Chiều cạnh: `prerequisite_skill -> target_skill`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CARDS_PATH = REPO_ROOT / "data" / "sample" / "sample_knowledge_cards.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "sample" / "sample_math_kg.graphml"

SKILLS: Dict[str, Dict[str, str]] = {
    # Số học (5)
    "arithmetic.prime_numbers": {
        "title": "Số nguyên tố và hợp số",
        "summary": "Số nguyên tố là số tự nhiên lớn hơn 1 chỉ có ước là 1 và chính nó; hợp số có nhiều hơn hai ước.",
    },
    "arithmetic.gcd_lcm": {
        "title": "Ước chung lớn nhất và Bội chung nhỏ nhất",
        "summary": "Tìm ƯCLN, BCNN bằng phân tích thừa số nguyên tố và hệ thức ƯCLN(a, b) * BCNN(a, b) = a * b.",
    },
    "arithmetic.rational_numbers": {
        "title": "Số hữu tỉ",
        "summary": "Số biểu diễn được dưới dạng phân số a/b với a, b là số nguyên và b khác 0.",
    },
    "arithmetic.exponents": {
        "title": "Lũy thừa với số mũ tự nhiên của số hữu tỉ",
        "summary": "Các quy tắc nhân, chia hai lũy thừa cùng cơ số, lũy thừa của lũy thừa, lũy thừa của tích và x^0 = 1.",
    },
    "arithmetic.square_root": {
        "title": "Căn bậc hai số học và hằng đẳng thức căn bậc hai",
        "summary": "Định nghĩa căn bậc hai số học của số không âm và hằng đẳng thức sqrt(A^2) = |A|.",
    },
    # Đại số (7)
    "algebra.polynomials": {
        "title": "Đa thức một biến và bậc của đa thức",
        "summary": "Đa thức một biến là tổng các đơn thức cùng biến; bậc là số mũ lớn nhất của biến sau khi thu gọn.",
    },
    "algebra.identities_square": {
        "title": "Hằng đẳng thức bình phương và hiệu hai bình phương",
        "summary": "Ba hằng đẳng thức bậc hai: bình phương của một tổng, bình phương của một hiệu và hiệu hai bình phương.",
    },
    "algebra.identities_cube": {
        "title": "Hằng đẳng thức lập phương, tổng và hiệu hai lập phương",
        "summary": "Bốn hằng đẳng thức bậc ba cho (A + B)^3, (A - B)^3, A^3 + B^3 và A^3 - B^3.",
    },
    "algebra.factoring_polynomials": {
        "title": "Phân tích đa thức thành nhân tử",
        "summary": "Biến đổi đa thức thành tích các đa thức bằng đặt nhân tử chung, nhóm hạng tử và hằng đẳng thức.",
    },
    "algebra.algebraic_fractions": {
        "title": "Phân thức đại số và điều kiện xác định",
        "summary": "Biểu thức dạng A/B với A, B là đa thức, điều kiện xác định B khác 0 và tính chất cơ bản của phân thức.",
    },
    "algebra.linear_function": {
        "title": "Hàm số bậc nhất và đồ thị đường thẳng",
        "summary": "Hàm số y = ax + b (a khác 0) có đồ thị là đường thẳng cắt trục tung tại (0; b) với hệ số góc a.",
    },
    "algebra.radical_simplification": {
        "title": "Rút gọn biểu thức chứa căn bậc hai",
        "summary": "Biến đổi, phân tích nhân tử và rút gọn biểu thức chứa căn bậc hai kèm điều kiện xác định.",
    },
    # Phương trình và bất phương trình (5)
    "equations.linear_one_var": {
        "title": "Phương trình bậc nhất một ẩn",
        "summary": "Phương trình ax + b = 0 (a khác 0) có nghiệm duy nhất x = -b/a, giải bằng quy tắc chuyển vế và nhân/chia.",
    },
    "equations.linear_inequality": {
        "title": "Bất phương trình bậc nhất một ẩn",
        "summary": "Giải bất phương trình bậc nhất bằng quy tắc chuyển vế và quy tắc nhân/chia (đổi chiều khi nhân/chia số âm).",
    },
    "equations.linear_system": {
        "title": "Hệ phương trình bậc nhất hai ẩn",
        "summary": "Giải hệ hai phương trình bậc nhất hai ẩn bằng phương pháp thế hoặc phương pháp cộng đại số.",
    },
    "equations.quadratic_one_var": {
        "title": "Phương trình bậc hai một ẩn",
        "summary": "Giải phương trình ax^2 + bx + c = 0 (a khác 0) bằng biệt thức Delta = b^2 - 4ac và công thức nghiệm.",
    },
    "equations.viete_theorem": {
        "title": "Định lý Viète cho phương trình bậc hai một ẩn",
        "summary": "Hệ thức tổng và tích hai nghiệm x1 + x2 = -b/a, x1 * x2 = c/a cùng ứng dụng nhẩm nghiệm và biểu thức đối xứng.",
    },
    # Hình học (5)
    "geometry.thales_theorem": {
        "title": "Định lý Thalès trong tam giác",
        "summary": "Đường thẳng song song với một cạnh của tam giác định ra trên hai cạnh còn lại các đoạn thẳng tương ứng tỉ lệ.",
    },
    "geometry.similar_triangles": {
        "title": "Tam giác đồng dạng",
        "summary": "Ba trường hợp đồng dạng (c.c.c, c.g.c, g.g) và tính chất tỉ số chu vi k, tỉ số diện tích k^2.",
    },
    "geometry.pythagorean_theorem": {
        "title": "Định lý Pythagore và định lý Pythagore đảo",
        "summary": "Trong tam giác vuông có cạnh huyền c và hai cạnh góc vuông a, b thì a^2 + b^2 = c^2 và chiều đảo.",
    },
    "geometry.trigonometric_ratios": {
        "title": "Tỉ số lượng giác của góc nhọn",
        "summary": "Định nghĩa sin, cos, tan, cot của góc nhọn trong tam giác vuông và các hệ thức lượng giác cơ bản.",
    },
    "geometry.inscribed_angle": {
        "title": "Góc nội tiếp trong đường tròn",
        "summary": "Số đo góc nội tiếp bằng nửa số đo cung bị chắn; góc nội tiếp chắn nửa đường tròn là góc vuông 90 độ.",
    },
}

# Quy ước cạnh: (prerequisite_skill, target_skill) theo tiến trình sư phạm Toán THCS (lớp 6 -> 9).
PREREQUISITE_EDGES: List[Tuple[str, str]] = [
    # Số học
    ("arithmetic.prime_numbers", "arithmetic.gcd_lcm"),
    ("arithmetic.gcd_lcm", "arithmetic.rational_numbers"),
    ("arithmetic.rational_numbers", "arithmetic.exponents"),
    ("arithmetic.exponents", "arithmetic.square_root"),
    # Đại số
    ("arithmetic.exponents", "algebra.polynomials"),
    ("algebra.polynomials", "algebra.identities_square"),
    ("algebra.polynomials", "algebra.identities_cube"),
    ("algebra.identities_square", "algebra.identities_cube"),
    ("algebra.identities_square", "algebra.factoring_polynomials"),
    ("algebra.identities_cube", "algebra.factoring_polynomials"),
    ("algebra.polynomials", "algebra.algebraic_fractions"),
    ("algebra.factoring_polynomials", "algebra.algebraic_fractions"),
    ("arithmetic.rational_numbers", "algebra.linear_function"),
    ("equations.linear_one_var", "algebra.linear_function"),
    ("arithmetic.square_root", "algebra.radical_simplification"),
    ("algebra.factoring_polynomials", "algebra.radical_simplification"),
    ("algebra.algebraic_fractions", "algebra.radical_simplification"),
    # Phương trình và bất phương trình
    ("arithmetic.rational_numbers", "equations.linear_one_var"),
    ("algebra.polynomials", "equations.linear_one_var"),
    ("equations.linear_one_var", "equations.linear_inequality"),
    ("equations.linear_one_var", "equations.linear_system"),
    ("algebra.linear_function", "equations.linear_system"),
    ("equations.linear_one_var", "equations.quadratic_one_var"),
    ("algebra.factoring_polynomials", "equations.quadratic_one_var"),
    ("arithmetic.square_root", "equations.quadratic_one_var"),
    ("equations.quadratic_one_var", "equations.viete_theorem"),
    # Hình học
    ("arithmetic.rational_numbers", "geometry.thales_theorem"),
    ("geometry.thales_theorem", "geometry.similar_triangles"),
    ("arithmetic.exponents", "geometry.pythagorean_theorem"),
    ("geometry.pythagorean_theorem", "geometry.trigonometric_ratios"),
    ("geometry.similar_triangles", "geometry.trigonometric_ratios"),
    ("geometry.pythagorean_theorem", "geometry.inscribed_angle"),
]


def build_sample_math_kg(cards_path: Path = SAMPLE_CARDS_PATH) -> nx.DiGraph:
    """Tạo và kiểm tra tính hợp lệ của đồ thị tiên quyết mẫu Toán THCS."""
    graph = nx.DiGraph()

    for skill_id in sorted(SKILLS):
        meta = SKILLS[skill_id]
        title = meta["title"].strip()
        summary = meta["summary"].strip()
        if not title or title == "None" or not summary or summary == "None":
            raise ValueError(f"Thuộc tính node không hợp lệ cho skill {skill_id!r}.")
        graph.add_node(skill_id, title=title, summary=summary)

    for pre, target in PREREQUISITE_EDGES:
        if pre not in SKILLS or target not in SKILLS:
            raise ValueError(f"Cạnh chứa skill chưa khai báo: ({pre!r}, {target!r}).")
        if pre == target:
            raise ValueError(f"Không cho phép self-loop tại {pre!r}.")
        graph.add_edge(pre, target)

    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Đồ thị tiên quyết mẫu chứa chu trình (không phải DAG).")

    if cards_path.exists():
        with cards_path.open(encoding="utf-8") as f:
            cards = json.load(f)
        card_skills = {card["skill_id"] for card in cards}
        graph_skills = set(graph.nodes)
        if card_skills != graph_skills:
            missing = sorted(card_skills - graph_skills)
            extra = sorted(graph_skills - card_skills)
            raise ValueError(
                f"Tập skill_id không khớp với {cards_path.name}: thiếu={missing}, thừa={extra}."
            )

    return graph


def write_sample_math_kg(output_path: Path = DEFAULT_OUTPUT_PATH) -> nx.DiGraph:
    """Sinh đồ thị và xuất ra file GraphML chuẩn UTF-8."""
    graph = build_sample_math_kg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, output_path, encoding="utf-8", prettyprint=True)
    return graph


if __name__ == "__main__":
    g = write_sample_math_kg()
    print(
        f"Đã sinh {DEFAULT_OUTPUT_PATH} thành công: "
        f"{g.number_of_nodes()} nodes, {g.number_of_edges()} edges, DAG={nx.is_directed_acyclic_graph(g)}"
    )
