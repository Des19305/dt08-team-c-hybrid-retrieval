"""Kiểm thử cấu trúc, nguồn gốc, tương thích tokenizer và qrels cho corpus BM25 (Giai đoạn 3).

Lưu ý: Bộ test này chỉ kiểm định dữ liệu corpus, schema, nguồn gốc và tương thích tokenizer;
KHÔNG triển khai hay dùng BM25 để chấm điểm qrels trong giai đoạn chuẩn bị dữ liệu.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from scripts.validate_bm25_corpus import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_QRELS_PATH,
    run_tokenizer_probes,
    validate_bm25_corpus,
    validate_qrels_if_exists,
)
from src.retrieval.types import validate_corpus
from src.retriever_api import load_knowledge_cards
from src.utils.text_processing import tokenize


def test_bm25_corpus_file_and_validation_pass():
    assert DEFAULT_CORPUS_PATH.exists(), f"Thiếu file corpus: {DEFAULT_CORPUS_PATH}"
    report = validate_bm25_corpus(DEFAULT_CORPUS_PATH)
    assert report["errors"] == [], f"Phát hiện lỗi kiểm định corpus: {report['errors']}"
    assert report["warnings"] == []
    assert 40 <= report["total_cards"] <= 60
    assert report["near_duplicates"] == []
    assert len(report["by_topic"]) == 10
    assert report["by_source_type"]["adapted_open_source"] >= 25
    assert report["by_source_type"]["original_authored"] >= 15


def test_bm25_corpus_compatible_with_repo_loader_and_types():
    cards = load_knowledge_cards(str(DEFAULT_CORPUS_PATH))
    assert len(cards) == 50
    docs = validate_corpus([{**c, "id": c["chunk_id"]} for c in cards])
    assert len(docs) == 50
    for doc in docs:
        assert doc["id"] == doc["chunk_id"]
        assert doc["title"].strip()
        assert doc["content"].strip()
        assert doc["is_official_team_a_data"] is False


def test_bm25_corpus_tokenizer_compatibility_basics():
    probe_result = run_tokenizer_probes()
    probes = probe_result["probes"]
    assert probes["unicode_nfc_nfd"][0]["nfc_equals_nfd_tokens"] is True

    # Mọi card đều sinh token không rỗng và đồng nhất NFC/NFD
    raw_cards = json.loads(DEFAULT_CORPUS_PATH.read_text(encoding="utf-8"))
    for card in raw_cards:
        text = f"{card['title']} {card['content']}"
        tokens_nfc = tokenize(text)
        tokens_nfd = tokenize(unicodedata.normalize("NFD", text))
        assert len(tokens_nfc) > 10
        assert tokens_nfc == tokens_nfd


def test_bm25_queries_qrels_separated_and_valid():
    assert DEFAULT_QRELS_PATH.exists(), f"Thiếu file qrels: {DEFAULT_QRELS_PATH}"
    qrels_data = json.loads(DEFAULT_QRELS_PATH.read_text(encoding="utf-8"))
    assert qrels_data["metadata"]["status"] == "provisional"
    assert qrels_data["metadata"]["is_final_benchmark"] is False
    assert qrels_data["metadata"]["is_official_team_a_data"] is False

    qrels_report = validate_qrels_if_exists(DEFAULT_CORPUS_PATH, DEFAULT_QRELS_PATH)
    assert qrels_report["exists"] is True
    assert qrels_report["errors"] == []
    assert 20 <= qrels_report["total_queries"] <= 30
    expected_types = {
        "exact_term",
        "synonym_paraphrase",
        "short_query",
        "long_query",
        "compound_math_term",
        "formula_symbol",
    }
    assert expected_types.issubset(set(qrels_report["by_query_type"].keys()))
