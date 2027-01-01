"""Kiểm định schema, chất lượng, nguồn gốc và tương thích tokenizer cho BM25 corpus (Giai đoạn 3).

Script chạy 100% offline bằng Python standard library + các module hiện có trong repo.
KHÔNG triển khai hay gọi BM25 để chấm điểm hay sinh qrels.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters import normalize_knowledge_cards
from src.retrieval.types import validate_corpus
from src.retriever_api import load_knowledge_cards
from src.utils import text_processing
from src.utils.text_processing import tokenize

MATH_COMPOUND_TERMS = getattr(text_processing, "MATH_COMPOUND_TERMS", ())

DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "bm25_corpus" / "vn_math_bm25_corpus.json"
DEFAULT_QRELS_PATH = REPO_ROOT / "data" / "bm25_corpus" / "bm25_queries_qrels.json"

SKILL_ID_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")
FORMULA_RE = re.compile(
    r"(\$.*?\$|\\[a-zA-Z]+|[=<>^√π≤≥≠≈±×÷°△∠∈∉⊂⊃∪∩∞]|\d+/\d+|\d+[.,]\d+)"
)
ALLOWED_SOURCE_TYPES = {"adapted_open_source", "extracted_open_source", "original_authored"}
ALLOWED_CARD_TYPES = {"definition", "theorem", "formula", "example", "reference"}


def check_balanced_latex_dollars(text: str) -> bool:
    """Kiểm tra số dấu $ không escape trong văn bản có chẵn không."""
    unescaped = re.findall(r"(?<!\\)\$", text)
    return len(unescaped) % 2 == 0


def jaccard_similarity(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    set_a, set_b = set(tokens_a), set(tokens_b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def validate_bm25_corpus(corpus_path: Path = DEFAULT_CORPUS_PATH) -> Dict[str, Any]:
    """Chạy toàn bộ kiểm định cấu trúc, nội dung, nguồn gốc và thống kê chất lượng."""
    errors: List[str] = []
    warnings: List[str] = []

    raw_cards = json.loads(corpus_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cards, list):
        raise ValueError("Corpus JSON phải là một danh sách (list).")

    # 1. Kiểm tra tương thích adapter và types.validate_corpus
    canonical_via_loader = load_knowledge_cards(str(corpus_path))
    canonical_via_adapter = normalize_knowledge_cards(raw_cards)
    if len(canonical_via_loader) != len(canonical_via_adapter):
        errors.append("Số lượng card giữa load_knowledge_cards và normalize_knowledge_cards không khớp.")

    docs_with_id = [{**doc, "id": doc["chunk_id"]} for doc in canonical_via_loader]
    validated_docs = validate_corpus(docs_with_id)
    if len(validated_docs) != len(raw_cards):
        errors.append("validate_corpus trả về số lượng document không khớp.")

    if not (40 <= len(raw_cards) <= 60):
        errors.append(f"Tổng số cards ({len(raw_cards)}) nằm ngoài khoảng mục tiêu 40–60.")

    seen_ids = set()
    seen_titles = set()
    topic_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    grade_counts: Counter[int] = Counter()

    formula_cards = 0
    compound_cards = 0
    tokenized_contents: List[Tuple[str, List[str]]] = []

    for idx, card in enumerate(raw_cards):
        cid = card.get("chunk_id", f"<index:{idx}>")
        for req_field in ("chunk_id", "skill_id", "title", "content", "curriculum_ref", "summary", "topic"):
            val = card.get(req_field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"Card {cid}: thiếu hoặc rỗng trường bắt buộc '{req_field}'.")

        if cid in seen_ids:
            errors.append(f"Trùng chunk_id: {cid}")
        seen_ids.add(cid)

        title = card.get("title", "")
        if title in seen_titles:
            errors.append(f"Trùng title: {title!r}")
        seen_titles.add(title)

        sid = card.get("skill_id", "")
        if not SKILL_ID_RE.match(sid):
            errors.append(f"Card {cid}: skill_id không hợp lệ: {sid!r}")

        grade = card.get("grade")
        if not isinstance(grade, int) or isinstance(grade, bool) or not (6 <= grade <= 9):
            errors.append(f"Card {cid}: grade phải là số nguyên 6..9, nhận {grade!r}")
        else:
            grade_counts[grade] += 1

        ctype = card.get("card_type")
        if ctype not in ALLOWED_CARD_TYPES:
            errors.append(f"Card {cid}: card_type không hợp lệ: {ctype!r}")
        else:
            type_counts[ctype] += 1

        # Kiểm tra nguồn gốc & giấy phép
        stype = card.get("source_type")
        if stype not in ALLOWED_SOURCE_TYPES:
            errors.append(f"Card {cid}: source_type không hợp lệ: {stype!r}")
        else:
            source_counts[stype] += 1

        for prov_field in ("source_name", "source_url", "license", "attribution_authors", "adaptation_note"):
            pval = card.get(prov_field)
            if not isinstance(pval, str) or not pval.strip():
                errors.append(f"Card {cid}: thiếu trường nguồn gốc/attribution '{prov_field}'.")

        if card.get("is_official_team_a_data") is not False:
            errors.append(f"Card {cid}: is_official_team_a_data phải là False.")

        if stype == "adapted_open_source":
            if not card.get("source_page_id") or not card.get("source_revision_id"):
                errors.append(f"Card {cid}: adapted_open_source thiếu source_page_id hoặc source_revision_id.")
            for cc_field in ("source_permalink", "license_url", "retrieved_date"):
                cc_val = card.get(cc_field)
                if not isinstance(cc_val, str) or not cc_val.strip():
                    errors.append(f"Card {cid}: adapted_open_source thiếu trường CC BY-SA '{cc_field}'.")

        license_counts[card.get("license", "")] += 1
        topic_counts[card.get("topic", "")] += 1

        # Kiểm tra nội dung, mã hóa NFC và LaTeX
        content = card.get("content", "")
        if len(content) < 150:
            warnings.append(f"Card {cid}: nội dung hơi ngắn ({len(content)} ký tự).")
        if unicodedata.normalize("NFC", content) != content or unicodedata.normalize("NFC", title) != title:
            errors.append(f"Card {cid}: chứa văn bản chưa chuẩn hóa Unicode NFC.")
        if not check_balanced_latex_dollars(content):
            errors.append(f"Card {cid}: dấu '$' LaTeX trong content không cân bằng.")
        if not check_balanced_latex_dollars(card.get("summary", "")):
            errors.append(f"Card {cid}: dấu '$' LaTeX trong summary không cân bằng.")

        if FORMULA_RE.search(content):
            formula_cards += 1

        tokens = tokenize(f"{title} {content}")
        tokenized_contents.append((cid, tokens))
        if any("_" in tok for tok in tokens):
            compound_cards += 1

    # 2. Kiểm tra near-duplicate (Jaccard >= 0.65)
    near_duplicates: List[Tuple[str, str, float]] = []
    for i in range(len(tokenized_contents)):
        cid_i, tok_i = tokenized_contents[i]
        for j in range(i + 1, len(tokenized_contents)):
            cid_j, tok_j = tokenized_contents[j]
            sim = jaccard_similarity(tok_i, tok_j)
            if sim >= 0.65:
                near_duplicates.append((cid_i, cid_j, round(sim, 4)))
                errors.append(f"Near-duplicate phát hiện giữa {cid_i} và {cid_j} (Jaccard={sim:.3f}).")

    return {
        "total_cards": len(raw_cards),
        "errors": errors,
        "warnings": warnings,
        "near_duplicates": near_duplicates,
        "by_topic": dict(topic_counts),
        "by_source_type": dict(source_counts),
        "by_license": dict(license_counts),
        "by_card_type": dict(type_counts),
        "by_grade": dict(sorted(grade_counts.items())),
        "cards_with_formulas_or_symbols": formula_cards,
        "cards_with_compound_math_terms": compound_cards,
        "min_content_len": min(len(c["content"]) for c in raw_cards),
        "max_content_len": max(len(c["content"]) for c in raw_cards),
        "avg_content_len": round(sum(len(c["content"]) for c in raw_cards) / len(raw_cards), 1),
    }


def run_tokenizer_probes() -> Dict[str, Any]:
    """Chạy bộ kiểm tra tương thích với src/utils/text_processing.tokenize (KHÔNG sửa tokenizer)."""
    probes: Dict[str, List[Dict[str, Any]]] = {}

    # 1. Từ ghép Toán THCS 2-3 âm tiết (đã hỗ trợ vs chưa có trong MATH_COMPOUND_TERMS)
    compound_samples = [
        "phương trình bậc nhất một ẩn",
        "bất phương trình bậc nhất",
        "hằng đẳng thức đáng nhớ",
        "căn bậc hai và căn bậc ba",
        "định lý Pythagore trong tam giác vuông",
        "giá trị tuyệt đối của số thực",
        "số trung bình cộng và trung vị",
        "tần số tương đối và biểu đồ hình quạt tròn",
        "xác suất thực nghiệm và không gian mẫu",
        "tứ giác nội tiếp và tiếp tuyến đường tròn",
        "đường trung tuyến và trọng tâm tam giác",
        "hình bình hành và hình thang cân",
        "góc so le trong và góc đồng vị",
        "tỉ số lượng giác của góc nhọn",
    ]
    probes["compound_terms"] = [
        {"input": s, "tokens": tokenize(s)} for s in compound_samples
    ]

    # 2. Biến thể dấu thanh & chính tả tiếng Việt (kiểu cũ/mới, i/y)
    tone_pairs = [
        ("hoà tan", "hòa tan"),
        ("thuỷ lực", "thủy lực"),
        ("hoá học", "hóa học"),
        ("định lý Pythagore", "định lí Pythagore"),
        ("tỉ số lượng giác", "tỷ số lượng giác"),
        ("tỉ lệ thức", "tỷ lệ thức"),
        ("số hữu tỉ", "số hữu tỷ"),
        ("lũy thừa", "luỹ thừa"),
    ]
    probes["vietnamese_variants"] = [
        {
            "a": a,
            "b": b,
            "tokens_a": tokenize(a),
            "tokens_b": tokenize(b),
            "exact_match": tokenize(a) == tokenize(b),
        }
        for a, b in tone_pairs
    ]

    # 3. Unicode NFC vs NFD
    nfc_text = "Phương trình bậc hai, ước chung lớn nhất và số thập phân"
    nfd_text = unicodedata.normalize("NFD", nfc_text)
    probes["unicode_nfc_nfd"] = [
        {
            "nfc_equals_nfd_tokens": tokenize(nfc_text) == tokenize(nfd_text),
            "tokens": tokenize(nfc_text),
        }
    ]

    # 4. Số thập phân, phân số, chu kỳ
    number_samples = ["3,5", "3.5", "0,25", "1/2 + 3/4 = 5/4", "0,(3)", "11/60 ≈ 0,183"]
    probes["numbers_and_fractions"] = [
        {"input": s, "tokens": tokenize(s)} for s in number_samples
    ]

    # 5. Biểu thức đại số
    algebra_samples = [
        "ax + b = 0",
        "ax^2 + bx + c = 0",
        "(A + B)^2 = A^2 + 2AB + B^2",
        "2x - 3 = 5",
        "|x| <= a",
        "y = ax^2",
    ]
    probes["algebraic_expressions"] = [
        {"input": s, "tokens": tokenize(s)} for s in algebra_samples
    ]

    # 6. Ký hiệu Toán Unicode
    unicode_symbol_samples = [
        "√2 ≈ 1,414",
        "C = 2πR, S = πR^2",
        "a ≤ b, c ≥ d, x ≠ 0, x ± y",
        "△ABC, ∠A = 90°",
        "x ∈ ℤ, ℕ ⊂ ℤ ⊂ ℚ, ℚ ∪ 𝕀 = ℝ, A ∩ B, y ∉ A",
    ]
    probes["unicode_symbols"] = [
        {"input": s, "tokens": tokenize(s)} for s in unicode_symbol_samples
    ]

    # 7. Lệnh LaTeX trong corpus
    latex_samples = [
        r"\frac{-b \pm \sqrt{\Delta}}{2a}",
        r"\sqrt{A^2} = |A|",
        r"\sqrt[3]{a}",
        r"MN \parallel BC, a \perp OH, \triangle ABC \sim \triangle A'B'C'",
        r"180^\circ, \angle A + \angle B = 180^\circ",
        r"\mathbb{Z}, \mathbb{Q}, \text{ƯCLN}(a, b), \bar{x}",
    ]
    probes["latex_commands"] = [
        {"input": s, "tokens": tokenize(s)} for s in latex_samples
    ]

    return {
        "math_compound_terms_count": len(MATH_COMPOUND_TERMS),
        "probes": probes,
    }


def validate_qrels_if_exists(
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    qrels_path: Path = DEFAULT_QRELS_PATH,
) -> Dict[str, Any]:
    """Kiểm tra tính nhất quán giữa bộ queries/qrels và corpus (nếu file tồn tại)."""
    if not qrels_path.exists():
        return {"exists": False}

    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    valid_ids = {c["chunk_id"] for c in corpus}
    data = json.loads(qrels_path.read_text(encoding="utf-8"))
    meta = data.get("metadata", {})
    queries = data.get("queries", [])

    errors: List[str] = []
    if meta.get("status") != "provisional":
        errors.append(f"Qrels metadata.status phải là 'provisional', nhận {meta.get('status')!r}.")
    if meta.get("is_final_benchmark") is not False:
        errors.append("Qrels metadata.is_final_benchmark phải là False khi chưa cross-review.")
    seen_qids = set()
    category_counts: Counter[str] = Counter()

    for q in queries:
        qid = q.get("query_id")
        if not qid or qid in seen_qids:
            errors.append(f"query_id thiếu hoặc trùng: {qid!r}")
        seen_qids.add(qid)
        if not isinstance(q.get("query"), str) or not q["query"].strip():
            errors.append(f"Query {qid}: chuỗi truy vấn rỗng.")
        if not isinstance(q.get("intent"), str) or not q["intent"].strip():
            errors.append(f"Query {qid}: thiếu intent.")
        cat = q.get("query_type", "unknown")
        category_counts[cat] += 1

        rel_docs = q.get("relevant_docs", [])
        if not rel_docs:
            errors.append(f"Query {qid}: không có relevant_docs.")
        seen_rel = set()
        for rel in rel_docs:
            did = rel.get("doc_id")
            grade = rel.get("relevance")
            if did not in valid_ids:
                errors.append(f"Query {qid}: doc_id {did!r} không tồn tại trong corpus.")
            if did in seen_rel:
                errors.append(f"Query {qid}: trùng doc_id {did!r} trong relevant_docs.")
            seen_rel.add(did)
            if grade not in (1, 2):
                errors.append(f"Query {qid}: mức độ relevance không hợp lệ ({grade!r}), kỳ vọng 1 hoặc 2.")

    return {
        "exists": True,
        "total_queries": len(queries),
        "by_query_type": dict(category_counts),
        "errors": errors,
    }


def main() -> None:
    report = validate_bm25_corpus()
    tokenizer_report = run_tokenizer_probes()
    qrels_report = validate_qrels_if_exists()

    output = {
        "corpus_validation": report,
        "tokenizer_probes": tokenizer_report,
        "qrels_validation": qrels_report,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))

    if report["errors"] or qrels_report.get("errors"):
        sys.exit(1)


if __name__ == "__main__":
    main()
