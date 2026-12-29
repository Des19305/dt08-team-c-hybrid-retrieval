"""Reciprocal Rank Fusion (RRF).

    RRF(d) = Σ_i 1 / (k + rank_i(d))      (rank bắt đầu từ 1)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from .types import Document, ScoredDocument


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[ScoredDocument]],
    k: int = 60,
    top_k: Optional[int] = None,
) -> List[ScoredDocument]:
    """Hợp nhất nhiều danh sách đã xếp hạng.

    Mỗi danh sách được coi là đã sắp xếp theo thứ hạng (phần tử đầu = hạng 1);
    điểm gốc bị bỏ qua. Document xuất hiện ở nhiều danh sách sẽ được cộng dồn điểm;
    thông tin document (``document``) được giữ từ lần xuất hiện đầu tiên.
    Hoà điểm được phá bằng thứ tự xuất hiện đầu tiên để kết quả ổn định.

    Raises:
        ValueError: ``k`` < 0 hoặc ``top_k`` <= 0.
    """
    if k < 0:
        raise ValueError("k phải >= 0.")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k phải > 0.")

    scores: Dict[str, float] = {}
    docs: Dict[str, Document] = {}
    first_seen: Dict[str, int] = {}
    for ranked in ranked_lists:
        seen_in_list = set()
        for rank, item in enumerate(ranked, start=1):
            if item.doc_id in seen_in_list:  # bỏ trùng trong cùng một danh sách
                continue
            seen_in_list.add(item.doc_id)
            scores[item.doc_id] = scores.get(item.doc_id, 0.0) + 1.0 / (k + rank)
            docs.setdefault(item.doc_id, item.document)
            first_seen.setdefault(item.doc_id, len(first_seen))

    order = sorted(scores, key=lambda d: (-scores[d], first_seen[d]))
    if top_k is not None:
        order = order[:top_k]
    return [ScoredDocument(d, scores[d], docs[d]) for d in order]
