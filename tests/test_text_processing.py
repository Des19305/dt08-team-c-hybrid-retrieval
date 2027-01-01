"""Unit tests cho module xử lý văn bản và Vietnamese Tokenization Toán THCS.

Toàn bộ test chạy hoàn toàn offline, không phụ thuộc internet hay model bên ngoài.
"""

from __future__ import annotations

import unicodedata

import pytest

from src.utils.text_processing import (
    merge_math_compounds,
    normalize_text,
    normalize_vietnamese_tones,
    normalize_whitespace,
    preprocess_query,
    tokenize,
)


# ---------------------------------------------------------------------------
# 1. Unicode NFC / NFD & chuẩn hóa dấu thanh tiếng Việt
# ---------------------------------------------------------------------------
def test_unicode_nfc_and_nfd_produce_identical_tokens():
    sample = "Phương trình bậc nhất và hằng đẳng thức"
    nfc = unicodedata.normalize("NFC", sample)
    nfd = unicodedata.normalize("NFD", sample)
    assert nfc != nfd
    assert tokenize(nfc) == tokenize(nfd)
    assert normalize_text(nfc) == normalize_text(nfd)


@pytest.mark.parametrize(
    "old_style,new_style",
    [
        ("hoà", "hòa"),
        ("thuỷ", "thủy"),
        ("hoá học", "hóa học"),
        ("khoá học", "khóa học"),
        ("HOÀ", "HÒA"),
        ("THUỶ", "THỦY"),
    ],
)
def test_vietnamese_tone_variants_produce_identical_tokens(old_style: str, new_style: str):
    assert tokenize(old_style) == tokenize(new_style)


def test_normalize_vietnamese_tones_helper():
    assert normalize_vietnamese_tones("hoà và thuỷ") == "hòa và thủy"


# ---------------------------------------------------------------------------
# 2. Chuẩn hóa khoảng trắng
# ---------------------------------------------------------------------------
def test_whitespace_normalization_in_tokenize_and_helpers():
    messy = "  Giải\tphương   trình\n\nbậc  nhất \r\n "
    clean = "Giải phương trình bậc nhất"
    assert normalize_whitespace(messy) == clean
    assert normalize_text(messy) == clean
    assert tokenize(messy) == tokenize(clean)


# ---------------------------------------------------------------------------
# 3. Từ ghép tiếng Việt & thuật ngữ Toán THCS
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text,expected_tokens",
    [
        ("phương trình bậc nhất", ["phương_trình", "bậc_nhất"]),
        ("hệ phương trình", ["hệ_phương_trình"]),
        ("tam giác vuông", ["tam_giác", "vuông"]),
        ("hằng đẳng thức", ["hằng_đẳng_thức"]),
        ("phân thức đại số", ["phân_thức", "đại_số"]),
        ("ước chung lớn nhất", ["ước_chung", "lớn_nhất"]),
        ("bội chung nhỏ nhất", ["bội_chung", "nhỏ_nhất"]),
        ("định lý Pythagore", ["định_lý", "pythagore"]),
    ],
)
def test_math_thcs_compound_terms(text: str, expected_tokens: list[str]):
    assert tokenize(text) == expected_tokens


def test_compound_segmentation_prevents_false_syllable_overlap():
    # "bình phương" và "phương trình" không dùng chung token đơn âm tiết "phương"
    t_square = set(tokenize("bình phương của một tổng"))
    t_eq = set(tokenize("phương trình bậc nhất"))
    assert "bình_phương" in t_square
    assert "phương_trình" in t_eq
    assert "phương" not in t_square
    assert "phương" not in t_eq


def test_compositional_sub_query_tokens_preserved():
    doc_tokens = set(tokenize("Phương trình bậc nhất một ẩn ax + b = 0"))
    assert "phương_trình" in doc_tokens
    assert "bậc_nhất" in doc_tokens
    assert set(tokenize("phương trình")).issubset(doc_tokens)
    assert set(tokenize("bậc nhất")).issubset(doc_tokens)


# ---------------------------------------------------------------------------
# 4. Biểu thức đại số
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "expr,expected",
    [
        ("ax + b = 0", ["ax", "+", "b", "=", "0"]),
        ("(a + b)^2", ["(", "a", "+", "b", ")", "^", "2"]),
        ("(a+b)^2", ["(", "a", "+", "b", ")", "^", "2"]),
        ("2x - 5 = 3", ["2x", "-", "5", "=", "3"]),
        ("x² + 2x + 1", ["x²", "+", "2x", "+", "1"]),
    ],
)
def test_algebraic_expressions_preserved(expr: str, expected: list[str]):
    assert tokenize(expr) == expected


def test_expression_spacing_invariance():
    assert tokenize("(a + b)^2") == tokenize("(a+b)^2")
    assert tokenize("ax+b=0") == tokenize("ax + b = 0")


# ---------------------------------------------------------------------------
# 5. Số thập phân và phân số
# ---------------------------------------------------------------------------
def test_decimals_and_fractions_preserved():
    assert tokenize("3,5 và 3.5") == ["3,5", "và", "3.5"]
    assert tokenize("Phân số 1/2 và 3/4") == ["phân_số", "1/2", "và", "3/4"]


# ---------------------------------------------------------------------------
# 6. Ký hiệu toán học Unicode
# ---------------------------------------------------------------------------
def test_unicode_math_symbols_preserved():
    tokens = tokenize("√2 + π ≤ 5 và a ≥ b ≠ 0")
    for sym in ("√", "π", "≤", "≥", "≠", "+", "2", "5", "0"):
        assert sym in tokens


def test_geometry_unicode_symbols_preserved():
    assert tokenize("△ABC") == ["△", "abc"]
    assert tokenize("∠A = 90°") == ["∠", "a", "=", "90", "°"]


def test_multiplication_and_division_unicode_signs_not_glued_to_numbers():
    assert tokenize("2×3 = 6÷1") == ["2", "×", "3", "=", "6", "÷", "1"]


# ---------------------------------------------------------------------------
# 7. LaTeX
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "latex,expected",
    [
        ("$x^2 + 2x + 1$", ["x", "^", "2", "+", "2x", "+", "1"]),
        (r"\frac{a}{b}", [r"\frac", "a", "b"]),
        (r"\sqrt{x}", [r"\sqrt", "x"]),
        (r"\Delta", [r"\delta"]),
        (r"\pm", [r"\pm"]),
        (
            r"x = \frac{-b \pm \sqrt{\Delta}}{2a}",
            ["x", "=", r"\frac", "-", "b", r"\pm", r"\sqrt", r"\delta", "2a"],
        ),
    ],
)
def test_latex_expressions_preserved(latex: str, expected: list[str]):
    assert tokenize(latex) == expected


def test_inline_dollar_latex_matches_plain_expression():
    assert tokenize("$x^2 + 2x + 1$") == tokenize("x^2 + 2x + 1")


# ---------------------------------------------------------------------------
# 8. Chuỗi rỗng, toàn khoảng trắng, chữ hoa/thường và tính deterministic
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("empty", ["", "   ", "\t\n\r  "])
def test_empty_and_whitespace_only_strings(empty: str):
    assert tokenize(empty) == []


def test_lowercase_flag_behavior():
    text = "Định lý Pythagore và \\Delta"
    assert tokenize(text, lowercase=True) == ["định_lý", "pythagore", "và", r"\delta"]
    assert tokenize(text, lowercase=False) == ["Định_lý", "Pythagore", "và", r"\Delta"]


def test_tokenize_is_deterministic():
    sample = "Giải hệ phương trình $ax + b = 0$ với √2 ≤ π và 3,5 ≠ 1/2"
    first = tokenize(sample)
    for _ in range(10):
        assert tokenize(sample) == first


def test_merge_math_compounds_empty():
    assert merge_math_compounds([]) == []


# ---------------------------------------------------------------------------
# 9. Backward compatibility của preprocess_query và normalize_text
# ---------------------------------------------------------------------------
def test_normalize_text_backward_compatibility():
    # Giữ nguyên chữ hoa/thường, ký hiệu toán, dấu thanh gốc, chỉ chuẩn hóa NFC + whitespace
    nfd = unicodedata.normalize("NFD", "  Phương   Trình  (A+B)^2\t\n ")
    res = normalize_text(nfd)
    assert res == unicodedata.normalize("NFC", "Phương Trình (A+B)^2")
    # Không tự ý đổi dấu thanh hay lowercase trong normalize_text
    assert normalize_text("Hoà và Thuỷ") == "Hoà và Thuỷ"


def test_preprocess_query_backward_compatibility():
    # Giữ nguyên chữ hoa/thường và ký hiệu toán cho Dense Retrieval
    nfd = unicodedata.normalize("NFD", "  Định lý Pythagore: a^2 + b^2 = c^2 \n")
    res = preprocess_query(nfd)
    assert res == unicodedata.normalize("NFC", "Định lý Pythagore: a^2 + b^2 = c^2")


@pytest.mark.parametrize("bad", ["", "   ", "\t\n", None, 123, ["query"]])
def test_preprocess_query_rejects_invalid_inputs(bad: object):
    with pytest.raises(ValueError):
        preprocess_query(bad)
