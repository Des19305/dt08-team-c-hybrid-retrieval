"""Retriever API – đầu mối tích hợp của Tiểu nhóm C (``curriculum_rag_retriever``).

Có thể gọi độc lập, không phụ thuộc Tutor Agent. Dữ liệu (knowledge cards, đồ thị)
được truyền vào qua tham số/hàm nạp, không đọc gì khi import module.

Trạng thái Level 1: pipeline BM25 (+ Dense nếu có embedder) -> RRF -> mở rộng tiên quyết
đã nối đầu-cuối ở mức cơ bản; ``mode`` mới chỉ được kiểm tra hợp lệ, CHƯA ảnh hưởng hành vi truy hồi.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, Field, field_validator

from .adapters import (
    adapt_prerequisite_graph,
    load_prerequisite_graph,
    normalize_knowledge_card,
    normalize_knowledge_cards,
)
from .graph.prerequisite_expansion import PrerequisiteGraphExpander
from .retrieval.bm25_retriever import BM25Retriever
from .retrieval.dense_retriever import DenseRetriever, Embedder
from .retrieval.rrf_fusion import reciprocal_rank_fusion
from .retrieval.types import ScoredDocument

Mode = Literal["remediate_step", "attempt_switch", "concept_lookup"]


class RetrieverRequest(BaseModel):
    """Input Contract."""

    query: str
    skill_id: str
    mode: Mode
    include_prerequisites: bool = False

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query không được rỗng")
        return v


class RetrievedChunk(BaseModel):
    chunk_id: str
    title: str
    content: str
    curriculum_ref: str
    relevance_score: float


class PrerequisiteConcept(BaseModel):
    skill_id: str
    title: str
    summary: str


class RetrieverResponse(BaseModel):
    """Output Contract."""

    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    prerequisite_concepts: List[PrerequisiteConcept] = Field(default_factory=list)


def load_knowledge_cards(path: str) -> List[Dict[str, Any]]:
    """Nạp file JSON knowledge cards nguồn và chuẩn hoá về Canonical Document Schema.

    Adapter chịu trách nhiệm validate trường bắt buộc (``chunk_id`` hoặc alias ``id``,
    ``content``) và chuẩn hoá các trường tuỳ chọn bị thiếu/``None`` về chuỗi rỗng ``""``.
    Không giả định schema chính thức của Nhóm A đã cố định.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("knowledge_cards.json phải là một danh sách.")
    return normalize_knowledge_cards(data)


class CurriculumRAGRetriever:
    """Pipeline truy hồi lai: BM25 (+ Dense) -> RRF -> mở rộng tiên quyết."""

    def __init__(
        self,
        cards: Sequence[Mapping[str, Any]],
        graph: Optional[PrerequisiteGraphExpander] = None,
        embedder: Optional[Embedder] = None,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
        graph_depth: int = 1,
        max_prerequisites: int = 5,
    ) -> None:
        """Nếu ``embedder`` là None, chỉ dùng BM25 (không tải model embedding)."""
        self.top_k, self.candidate_k, self.rrf_k = top_k, candidate_k, rrf_k
        self.graph_depth, self.max_prerequisites = graph_depth, max_prerequisites
        self.graph = graph

        canonical_docs = normalize_knowledge_cards(cards)
        # Gắn thêm khoá nội bộ "id" đồng bộ với "chunk_id" để tương thích BM25Retriever/DenseRetriever hiện tại
        self._docs: List[Dict[str, Any]] = [
            {**doc, "id": doc["chunk_id"]} for doc in canonical_docs
        ]

        self._bm25 = BM25Retriever()
        self._bm25.index(self._docs)
        self._dense: Optional[DenseRetriever] = None
        if embedder is not None:
            self._dense = DenseRetriever(embedder=embedder)
            self._dense.index(self._docs)

    def retrieve(self, request: RetrieverRequest) -> RetrieverResponse:
        """Thực hiện truy hồi theo Input Contract và trả về Output Contract."""
        lists: List[List[ScoredDocument]] = [self._bm25.search(request.query, self.candidate_k)]
        if self._dense is not None:
            lists.append(self._dense.search(request.query, self.candidate_k))
        fused = reciprocal_rank_fusion(lists, k=self.rrf_k, top_k=self.top_k)

        chunks = [
            RetrievedChunk(
                chunk_id=r.doc_id,
                title=r.document.get("title") or "",
                content=r.document.get("content") or "",
                curriculum_ref=r.document.get("curriculum_ref") or "",
                relevance_score=float(r.score),
            )
            for r in fused
        ]
        return RetrieverResponse(
            retrieved_chunks=chunks,
            prerequisite_concepts=self._prerequisites(request) if request.include_prerequisites else [],
        )

    def _safe_graph_attr(self, skill_id: str, attr: str) -> str:
        if self.graph is None:
            return ""
        nx_graph = getattr(self.graph, "graph", None)
        if nx_graph is not None and skill_id in nx_graph:
            raw = nx_graph.nodes[skill_id].get(attr)
            return "" if raw is None else str(raw).strip()
        raw = self.graph.get_node_attr(skill_id, attr, "")
        return "" if raw is None else str(raw).strip()

    def _prerequisites(self, request: RetrieverRequest) -> List[PrerequisiteConcept]:
        if self.graph is None:
            return []
        found = self.graph.get_prerequisites(
            request.skill_id, depth=self.graph_depth, max_nodes=self.max_prerequisites
        )
        out: List[PrerequisiteConcept] = []
        for item in found:
            sid = str(item["skill_id"])
            card = next((d for d in self._docs if d.get("skill_id") == sid), None)
            title = (card or {}).get("title") or self._safe_graph_attr(sid, "title") or sid
            summary = (
                (card or {}).get("summary")
                or (card or {}).get("content")
                or self._safe_graph_attr(sid, "summary")
                or ""
            )
            out.append(PrerequisiteConcept(skill_id=sid, title=title, summary=summary))
        return out


def curriculum_rag_retriever(
    request: Mapping[str, Any], retriever: CurriculumRAGRetriever
) -> Dict[str, Any]:
    """Hàm gọi độc lập: nhận dict theo Input Contract, trả dict theo Output Contract.

    Raises:
        pydantic.ValidationError: nếu input không hợp lệ.
    """
    return retriever.retrieve(RetrieverRequest(**request)).model_dump()
