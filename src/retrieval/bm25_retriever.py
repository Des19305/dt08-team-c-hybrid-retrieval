"""BM25 Sparse Retrieval (triển khai cơ bản dựa trên ``rank_bm25``)."""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence

from ..utils.text_processing import preprocess_query, tokenize
from .types import Document, ScoredDocument, validate_corpus


class BM25Retriever:
    """Truy hồi thưa bằng BM25Okapi.

    Ví dụ:
        >>> r = BM25Retriever(k1=1.5, b=0.75)
        >>> r.index([{"id": "a", "content": "phương trình bậc nhất"}])
        >>> r.search("bậc nhất", top_k=3)
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: List[Document] = []
        self._bm25: Optional[Any] = None

    def index(self, corpus: Sequence[Mapping[str, Any]]) -> None:
        """Xây chỉ mục từ corpus (mỗi document cần ``id`` và ``content``).

        Corpus rỗng được chấp nhận: ``search`` sẽ trả về danh sách rỗng.
        """
        from rank_bm25 import BM25Okapi  # import muộn để module nhẹ khi import

        self._docs = validate_corpus(corpus)
        if not self._docs:
            self._bm25 = None
            return
        tokenized = [tokenize(d["content"]) or ["<empty>"] for d in self._docs]
        self._bm25 = BM25Okapi(tokenized, k1=self.k1, b=self.b)

    def search(self, query: str, top_k: int = 10) -> List[ScoredDocument]:
        """Trả về tối đa ``top_k`` document có điểm > 0, sắp xếp giảm dần.

        Raises:
            ValueError: query không hợp lệ hoặc ``top_k`` <= 0.
        """
        query = preprocess_query(query)
        if top_k <= 0:
            raise ValueError("top_k phải > 0.")
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(self._docs)), key=lambda i: (-scores[i], i))
        return [
            ScoredDocument(self._docs[i]["id"], float(scores[i]), self._docs[i])
            for i in order[:top_k]
            if scores[i] > 0
        ]
