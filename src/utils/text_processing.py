"""Xử lý văn bản cơ bản cho BM25 và Dense Retrieval.

Lưu ý: KHÔNG loại bỏ ký hiệu toán học quan trọng (``+ - * / = ^ < > ( ) √ π ...``)
vì chúng mang ý nghĩa trong bài toán THCS.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

# Một token là: chuỗi chữ/số (kể cả tiếng Việt, số thập phân) HOẶC một ký hiệu không phải khoảng trắng.
_TOKEN_RE = re.compile(r"\w+(?:[.,]\w+)*|[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    """Gộp mọi chuỗi khoảng trắng (kể cả xuống dòng, tab) thành một dấu cách và cắt hai đầu."""
    return _WS_RE.sub(" ", text).strip()


def normalize_text(text: str) -> str:
    """Chuẩn hoá Unicode (NFC) và khoảng trắng. Giữ nguyên chữ hoa/thường và ký hiệu."""
    return normalize_whitespace(unicodedata.normalize("NFC", text))


def preprocess_query(query: object) -> str:
    """Xử lý query đầu vào.

    Raises:
        ValueError: nếu query không phải chuỗi hoặc rỗng sau khi chuẩn hoá.
    """
    if not isinstance(query, str):
        raise ValueError("Query phải là chuỗi (str).")
    cleaned = normalize_text(query)
    if not cleaned:
        raise ValueError("Query không được rỗng.")
    return cleaned


def tokenize(text: str, lowercase: bool = True) -> List[str]:
    """Tách token đơn giản (theo từ/số/ký hiệu), dùng cho BM25.

    TODO (Level 1+): thay bằng tokenizer tiếng Việt (ví dụ underthesea/pyvi) nếu cần.
    """
    text = normalize_text(text)
    if lowercase:
        text = text.lower()
    return _TOKEN_RE.findall(text)
