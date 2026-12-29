"""Dense Retrieval theo cosine similarity.

Embedding được tách thành interface ``Embedder`` để:
- không tải model lớn khi import module;
- test bằng embedder giả lập, không cần internet.

Trạng thái: phần tính cosine + index trong bộ nhớ đã có bản cơ bản.
CHƯA làm: lưu/nạp index xuống đĩa, FAISS/ANN, chọn & đánh giá model embedding tiếng Việt.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Protocol, Sequence

import numpy as np

from ..utils.text_processing import preprocess_query
from .types import Document, ScoredDocument, validate_corpus

# Model mặc định chỉ là gợi ý; nhóm cần đánh giá lại cho tiếng Việt.
DEFAULT_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    """Interface embedding: nhận danh sách chuỗi, trả về ma trận (n, dim)."""

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Embedder dùng sentence-transformers; model chỉ được tải ở lần ``encode`` đầu tiên."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: Optional[Any] = None

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return np.asarray(self._model.encode(list(texts), convert_to_numpy=True))


def _l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1.0, norms)


class DenseRetriever:
    """Truy hồi dense bằng cosine similarity trên vector đã chuẩn hoá."""

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder(model_name)
        self._docs: List[Document] = []
        self._matrix: Optional[np.ndarray] = None

    def index(self, corpus: Sequence[Mapping[str, Any]]) -> None:
        """Embed toàn bộ corpus và giữ ma trận trong bộ nhớ. Corpus rỗng được chấp nhận."""
        self._docs = validate_corpus(corpus)
        if not self._docs:
            self._matrix = None
            return
        emb = np.asarray(self.embedder.encode([d["content"] for d in self._docs]), dtype=float)
        if emb.ndim != 2 or emb.shape[0] != len(self._docs):
            raise ValueError("Embedder phải trả về ma trận shape (n_docs, dim).")
        self._matrix = _l2_normalize(emb)

    def load_index(self, matrix: np.ndarray, corpus: Sequence[Mapping[str, Any]]) -> None:
        """Nạp vector đã tính sẵn (khớp thứ tự với corpus)."""
        docs = validate_corpus(corpus)
        matrix = np.asarray(matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != len(docs):
            raise ValueError("matrix phải có shape (n_docs, dim) khớp với corpus.")
        self._docs = docs
        self._matrix = _l2_normalize(matrix) if len(docs) else None

    def search(self, query: str, top_k: int = 10) -> List[ScoredDocument]:
        """Trả về top-k document theo cosine similarity giảm dần.

        Raises:
            ValueError: query không hợp lệ hoặc ``top_k`` <= 0.
        """
        query = preprocess_query(query)
        if top_k <= 0:
            raise ValueError("top_k phải > 0.")
        if self._matrix is None:
            return []
        q = np.asarray(self.embedder.encode([query]), dtype=float)
        if q.ndim != 2 or q.shape[1] != self._matrix.shape[1]:
            raise ValueError("Số chiều embedding của query không khớp với index.")
        sims = self._matrix @ _l2_normalize(q)[0]
        order = sorted(range(len(self._docs)), key=lambda i: (-sims[i], i))
        return [
            ScoredDocument(self._docs[i]["id"], float(sims[i]), self._docs[i])
            for i in order[:top_k]
        ]
