"""Kiểm thử bộ dữ liệu mẫu Toán THCS và các quy tắc Document schema đề xuất (Giai đoạn 1)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from src.graph.prerequisite_expansion import PrerequisiteGraphExpander
from src.retriever_api import (
    CurriculumRAGRetriever,
    RetrieverResponse,
    curriculum_rag_retriever,
    load_knowledge_cards,
)

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_knowledge_cards.json"
SKILL_ID_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")


class ProposedDocumentSchema(BaseModel):
    """Mô phỏng Document schema đề xuất trong docs/interface_alignment.md để kiểm thử."""

    model_config = ConfigDict(extra="allow")

    chunk_id: str
    content: str
    title: Optional[str] = None
    skill_id: Optional[str] = None
    curriculum_ref: Optional[str] = None
    summary: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_id(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        has_chunk = "chunk_id" in out and out["chunk_id"] is not None
        has_id = "id" in out and out["id"] is not None
        if has_chunk and has_id and str(out["chunk_id"]).strip() != str(out["id"]).strip():
            raise ValueError("chunk_id và id không khớp nhau.")
        if not has_chunk and has_id:
            out["chunk_id"] = str(out["id"]).strip()
        elif has_chunk:
            out["chunk_id"] = str(out["chunk_id"]).strip()
        return out

    @field_validator("chunk_id")
    @classmethod
    def _chunk_id_not_blank(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("chunk_id không được rỗng.")
        return v.strip()

    @field_validator("content")
    @classmethod
    def _content_not_blank(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("content không được rỗng.")
        return v


def _load_sample_cards():
    assert SAMPLE_PATH.exists(), f"Thiếu file dữ liệu mẫu: {SAMPLE_PATH}"
    with SAMPLE_PATH.open(encoding="utf-8") as f:
        data = json.load(f)
    return data


def test_sample_json_valid_and_count_in_range():
    cards = _load_sample_cards()
    assert isinstance(cards, list)
    assert 15 <= len(cards) <= 30


def test_sample_unique_ids_and_required_fields():
    cards = _load_sample_cards()
    required_str_fields = ("chunk_id", "skill_id", "title", "content", "curriculum_ref", "summary")
    seen_ids = set()

    for idx, card in enumerate(cards):
        assert isinstance(card, dict), f"Card #{idx} phải là dict"
        for field_name in required_str_fields:
            val = card.get(field_name)
            assert isinstance(val, str) and val.strip(), f"Card #{idx} thiếu hoặc rỗng trường {field_name}"

        cid = card["chunk_id"]
        assert cid not in seen_ids, f"Trùng chunk_id: {cid}"
        seen_ids.add(cid)

        # Kiểm tra khớp Document schema đề xuất và bảo toàn metadata bổ sung
        parsed = ProposedDocumentSchema(**card)
        assert parsed.chunk_id == cid
        assert getattr(parsed, "is_sample", False) is True
        assert 6 <= card["grade"] <= 9


def test_sample_skill_id_format_consistent():
    cards = _load_sample_cards()
    for card in cards:
        sid = card["skill_id"]
        assert SKILL_ID_RE.match(sid), f"skill_id không đúng định dạng chuẩn: {sid!r}"


def test_sample_topic_and_card_type_distribution():
    cards = _load_sample_cards()
    topic_counts = Counter(card["topic"] for card in cards)
    type_counts = Counter(card["card_type"] for card in cards)

    assert 6 <= topic_counts["Đại số"] <= 8
    assert 5 <= topic_counts["Hình học"] <= 7
    assert 4 <= topic_counts["Số học"] <= 6
    assert 3 <= topic_counts["Phương trình và bất phương trình"] <= 5

    for expected_type in ("definition", "theorem", "formula", "example"):
        assert type_counts[expected_type] >= 3, f"Thiếu loại nội dung {expected_type}"


def test_proposed_document_schema_edge_cases():
    # Chấp nhận id thay cho chunk_id và giữ extra metadata
    doc = ProposedDocumentSchema(id="c1", content="Nội dung Toán", topic="Đại số", grade=8)
    assert doc.chunk_id == "c1"
    assert doc.title is None
    assert doc.topic == "Đại số"

    # Chấp nhận trường tùy chọn = None
    doc_none = ProposedDocumentSchema(
        chunk_id="c2", content="Nội dung", title=None, summary=None, skill_id=None, curriculum_ref=None
    )
    assert doc_none.title is None

    # Chặn content rỗng / whitespace / None
    for bad_content in ("", "   ", None):
        with pytest.raises(ValidationError):
            ProposedDocumentSchema(chunk_id="c3", content=bad_content)

    # Chặn chunk_id và id mâu thuẫn nhau
    with pytest.raises(ValidationError):
        ProposedDocumentSchema(chunk_id="c1", id="c2", content="Nội dung")


def test_sample_dataset_works_with_current_retriever_api():
    cards = load_knowledge_cards(str(SAMPLE_PATH))
    graph = PrerequisiteGraphExpander.from_edges(
        [
            ("arithmetic.rational_numbers", "equations.linear_one_var"),
            ("equations.linear_one_var", "equations.quadratic_one_var"),
        ]
    )
    retriever = CurriculumRAGRetriever(cards, graph=graph, graph_depth=2)
    result = curriculum_rag_retriever(
        {
            "query": "công thức nghiệm phương trình bậc hai",
            "skill_id": "equations.quadratic_one_var",
            "mode": "concept_lookup",
            "include_prerequisites": True,
        },
        retriever,
    )
    validated = RetrieverResponse(**result)
    assert len(validated.retrieved_chunks) > 0
    assert validated.retrieved_chunks[0].chunk_id == "sample_eq_04"
    prereq_ids = [p.skill_id for p in validated.prerequisite_concepts]
    assert prereq_ids == ["equations.linear_one_var", "arithmetic.rational_numbers"]
