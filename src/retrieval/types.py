"""Kiểu dữ liệu dùng chung cho các retriever.

Document là một ``dict`` tối thiểu gồm khoá ``id`` và ``content``; các khoá khác
(``title``, ``curriculum_ref``, ``skill_id``...) được giữ nguyên và truyền xuyên suốt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence

Document = Dict[str, Any]


@dataclass(frozen=True)
class ScoredDocument:
    """Một document kèm điểm số do một retriever (hoặc RRF) tính ra."""

    doc_id: str
    score: float
    document: Document = field(default_factory=dict)


def validate_corpus(corpus: Sequence[Mapping[str, Any]]) -> List[Document]:
    """Kiểm tra và chuẩn hoá corpus.

    Raises:
        ValueError: nếu document thiếu ``id``/``content`` hoặc ``id`` bị trùng.
    """
    docs: List[Document] = []
    seen: set = set()
    for i, doc in enumerate(corpus):
        if "id" not in doc or "content" not in doc:
            raise ValueError(f"Document #{i} phải có khoá 'id' và 'content'.")
        doc_id = str(doc["id"])
        if doc_id in seen:
            raise ValueError(f"Document id bị trùng: {doc_id!r}.")
        seen.add(doc_id)
        docs.append({**doc, "id": doc_id, "content": str(doc["content"])})
    return docs
