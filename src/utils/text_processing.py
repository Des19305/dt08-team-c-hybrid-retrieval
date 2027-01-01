"""Xử lý văn bản và tokenization tiếng Việt cho miền Toán THCS.

Lưu ý kiến trúc:
- ``normalize_whitespace``, ``normalize_text`` và ``preprocess_query`` được dùng chung
  giữa BM25 và Dense Retrieval — giữ nguyên chữ ký và hành vi tương thích ngược.
- ``tokenize`` và các helper riêng (``normalize_vietnamese_tones``,
  ``merge_math_compounds``) chỉ phục vụ BM25 Sparse Retrieval, không ảnh hưởng Dense.
- KHÔNG loại bỏ ký hiệu toán học quan trọng (``+ - * / = ^ < > ( ) √ π ≤ ≥ ≠ ...``)
  và lệnh LaTeX cơ bản (``\\frac``, ``\\sqrt``, ``\\Delta``, ``\\pm``...) vì chúng
  mang ý nghĩa trực tiếp trong bài toán THCS.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Sequence, Tuple

_WS_RE = re.compile(r"\s+")

# Quy tắc chuẩn hóa vị trí dấu thanh tiếng Việt (kiểu cũ -> kiểu mới) cho BM25.
# Ví dụ: "hoà" -> "hòa", "thuỷ" -> "thủy", "hoá" -> "hóa", "khoá" -> "khóa".
_VIETNAMESE_TONE_MAP: Tuple[Tuple[str, str], ...] = (
    ("oà", "òa"), ("oá", "óa"), ("oả", "ỏa"), ("oã", "õa"), ("oạ", "ọa"),
    ("oè", "òe"), ("oé", "óe"), ("oẻ", "ỏe"), ("oẽ", "õe"), ("oẹ", "ọe"),
    ("uỳ", "ùy"), ("uý", "úy"), ("uỷ", "ủy"), ("uỹ", "ũy"), ("uỵ", "ụy"),
    ("Oà", "Òa"), ("Oá", "Óa"), ("Oả", "Ỏa"), ("Oã", "Õa"), ("Oạ", "Ọa"),
    ("Oè", "Òe"), ("Oé", "Óe"), ("Oẻ", "Ỏe"), ("Oẽ", "Õe"), ("Oẹ", "Ọe"),
    ("Uỳ", "Ùy"), ("Uý", "Úy"), ("Uỷ", "Ủy"), ("Uỹ", "Ũy"), ("Uỵ", "Ụy"),
    ("OÀ", "ÒA"), ("OÁ", "ÓA"), ("OẢ", "ỎA"), ("OÃ", "ÕA"), ("OẠ", "ỌA"),
    ("OÈ", "ÒE"), ("OÉ", "ÓE"), ("OẺ", "ỎE"), ("OẼ", "ÕE"), ("OẸ", "ỌE"),
    ("UỲ", "ÙY"), ("UÝ", "ÚY"), ("UỶ", "ỦY"), ("UỸ", "ŨY"), ("UỴ", "ỤY"),
)

# Từ điển thuật ngữ và từ ghép cốt lõi của chương trình Toán THCS (2-3 âm tiết).
# Thiết kế ở mức đơn vị từ vựng nguyên tử (atomic lexical units) thay vì ghép cụm
# quá dài (4+ âm tiết) để BM25 vẫn khớp được các truy vấn thành phần như
# "phương trình", "bậc nhất", "tam giác", "phân thức", "ước chung".
MATH_COMPOUND_TERMS: Tuple[str, ...] = (
    # Cụm 3 âm tiết không tách rời
    "bất phương trình",
    "hệ phương trình",
    "hằng đẳng thức",
    "bất đẳng thức",
    "căn bậc hai",
    "căn bậc ba",
    "số nguyên tố",
    "góc nội tiếp",
    "cạnh góc vuông",
    "hệ số góc",
    "số hữu tỉ",
    "số vô tỉ",
    "số tự nhiên",
    "điều kiện xác định",
    # Từ ghép Toán THCS 2 âm tiết cốt lõi
    "phương trình",
    "bậc nhất",
    "bậc hai",
    "bậc ba",
    "tam giác",
    "định lý",
    "định lí",
    "hệ quả",
    "đẳng thức",
    "phân thức",
    "đại số",
    "đa thức",
    "đơn thức",
    "biểu thức",
    "hàm số",
    "đồ thị",
    "đường thẳng",
    "đường tròn",
    "đoạn thẳng",
    "hình học",
    "số học",
    "cạnh huyền",
    "cạnh đối",
    "cạnh kề",
    "góc vuông",
    "góc nhọn",
    "góc tù",
    "góc bẹt",
    "song song",
    "vuông góc",
    "đồng dạng",
    "tỉ số",
    "tỉ lệ",
    "chu vi",
    "diện tích",
    "bình phương",
    "lập phương",
    "lũy thừa",
    "số mũ",
    "cơ số",
    "nhân tử",
    "hạng tử",
    "tử thức",
    "mẫu thức",
    "hệ số",
    "biệt thức",
    "nghiệm kép",
    "vô nghiệm",
    "hữu tỉ",
    "vô tỉ",
    "số thực",
    "số nguyên",
    "hợp số",
    "phân số",
    "thập phân",
    "ước chung",
    "bội chung",
    "lớn nhất",
    "nhỏ nhất",
    "thừa số",
    "nguyên tố",
    "rút gọn",
    "chuyển vế",
    "đổi dấu",
    "đồng biến",
    "nghịch biến",
    "trục tung",
    "trục hoành",
    "lượng giác",
    "xác định",
    "điều kiện",
)

# Token regex cho văn bản Toán THCS tiếng Việt:
# 1. Lệnh LaTeX (ví dụ: \frac, \sqrt, \Delta, \pm, \neq, \ge)
# 2. Phân số dạng số nguyên (ví dụ: 1/2, 3/4)
# 3. Số thập phân dấu chấm hoặc dấu phẩy (ví dụ: 3.5, 3,5)
# 4. Chuỗi chữ/số Unicode (tiếng Việt, biến/hạng tử như 2x, ax, chữ Hy Lạp π, Δ, α)
# 5. Ký hiệu toán học quan trọng (bỏ qua dấu câu thuần túy và dấu bọc LaTeX như $, {, })
_BM25_TOKEN_RE = re.compile(
    r"\\[a-zA-Z]+"
    r"|\d+/\d+"
    r"|\d+[.,]\d+"
    r"|\w+"
    r"|[+\-*/=^<>()|\[\]√π≤≥≠≈±×÷°△∠∈∉⊂⊃∪∩∞·]",
    re.UNICODE,
)


def normalize_whitespace(text: str) -> str:
    """Gộp mọi chuỗi khoảng trắng (kể cả xuống dòng, tab) thành một dấu cách và cắt hai đầu."""
    return _WS_RE.sub(" ", text).strip()


def normalize_text(text: str) -> str:
    """Chuẩn hoá Unicode (NFC) và khoảng trắng. Giữ nguyên chữ hoa/thường và ký hiệu."""
    return normalize_whitespace(unicodedata.normalize("NFC", text))


def preprocess_query(query: object) -> str:
    """Xử lý query đầu vào (dùng chung cho BM25 và Dense Retrieval).

    Raises:
        ValueError: nếu query không phải chuỗi hoặc rỗng sau khi chuẩn hoá.
    """
    if not isinstance(query, str):
        raise ValueError("Query phải là chuỗi (str).")
    cleaned = normalize_text(query)
    if not cleaned:
        raise ValueError("Query không được rỗng.")
    return cleaned


def normalize_vietnamese_tones(text: str) -> str:
    """Chuẩn hoá vị trí dấu thanh tiếng Việt (kiểu cũ -> kiểu mới) cho BM25.

    Ví dụ: ``"hoà"`` -> ``"hòa"``, ``"thuỷ"`` -> ``"thủy"``.
    """
    text = unicodedata.normalize("NFC", text)
    for old, new in _VIETNAMESE_TONE_MAP:
        if old in text:
            text = text.replace(old, new)
    return text


def _build_compound_lookup(
    terms: Sequence[str],
) -> Tuple[Dict[Tuple[str, ...], str], int]:
    """Xây bảng tra cứu từ ghép (chuẩn hoá chữ thường) phục vụ longest-match."""
    lookup: Dict[Tuple[str, ...], str] = {}
    max_len = 1
    for term in terms:
        normalized = normalize_vietnamese_tones(normalize_text(term)).lower()
        parts = tuple(normalized.split())
        if len(parts) >= 2:
            lookup[parts] = "_".join(parts)
            if len(parts) > max_len:
                max_len = len(parts)
    return lookup, max_len


_COMPOUND_LOOKUP, _MAX_COMPOUND_LEN = _build_compound_lookup(MATH_COMPOUND_TERMS)


def merge_math_compounds(tokens: Sequence[str], lowercase: bool = True) -> List[str]:
    """Ghép các từ ghép và thuật ngữ Toán THCS theo chiến lược longest-match.

    Args:
        tokens: Danh sách token thô đã tách.
        lowercase: Nếu True, trả về cụm ghép dạng chữ thường chuẩn hoá;
            nếu False, giữ nguyên chữ hoa/thường gốc của từng token thành phần.
    """
    if not tokens:
        return []
    merged: List[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        matched = False
        max_window = min(_MAX_COMPOUND_LEN, n - i)
        for length in range(max_window, 1, -1):
            key = tuple(tok.lower() for tok in tokens[i : i + length])
            if key in _COMPOUND_LOOKUP:
                if lowercase:
                    merged.append(_COMPOUND_LOOKUP[key])
                else:
                    merged.append("_".join(tokens[i : i + length]))
                i += length
                matched = True
                break
        if not matched:
            merged.append(tokens[i])
            i += 1
    return merged


def tokenize(text: str, lowercase: bool = True) -> List[str]:
    """Tách token tiếng Việt chuyên biệt cho văn bản Toán THCS (dùng cho BM25).

    Quy trình xử lý (Advanced Regex + từ điển thuật ngữ Toán THCS, offline, zero-dependency):
    1. Chuẩn hoá Unicode NFC và khoảng trắng (``normalize_text``).
    2. Chuẩn hoá vị trí dấu thanh tiếng Việt (``hoà``/``hòa``, ``thuỷ``/``thủy``).
    3. Chuyển chữ thường nếu ``lowercase=True``.
    4. Tách token bảo toàn lệnh LaTeX, phân số, số thập phân, biểu thức và ký hiệu toán.
    5. Ghép từ ghép và thuật ngữ Toán THCS theo từ điển ``MATH_COMPOUND_TERMS``.
    """
    if not text:
        return []
    cleaned = normalize_text(text)
    if not cleaned:
        return []
    cleaned = normalize_vietnamese_tones(cleaned)
    if lowercase:
        cleaned = cleaned.lower()
    raw_tokens = _BM25_TOKEN_RE.findall(cleaned)
    return merge_math_compounds(raw_tokens, lowercase=lowercase)
