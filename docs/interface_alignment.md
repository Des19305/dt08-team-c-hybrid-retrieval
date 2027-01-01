# Thống nhất Interface và Kế hoạch Phối hợp — Giai đoạn 1 (Tiểu nhóm C)

- **Repository:** `dt08-team-c-hybrid-retrieval`
- **Phạm vi:** Level 1 (hạn 14/01/2027) — Giai đoạn 1 (30/12/2026 – 01/01/2027)
- **Người lập:** Nguyễn Trọng Hiển Long (BM25, RRF, Pipeline & Retriever API)
- **Người review / phối hợp chính:** Nguyễn Chí Hoàng Tú (Dense Retrieval, Prerequisite Graph Expansion)
- **Trạng thái chung:** `PROPOSED` / `PENDING` (chờ xác nhận từ Hoàng Tú và thông tin thực tế từ các Tiểu nhóm A, B, D)

### Nguyên tắc kiến trúc 3 tầng (Cập nhật)

Vì các tiểu nhóm A, B, C, D phát triển song song và không có cơ chế bắt buộc bàn giao schema trước, Tiểu nhóm C áp dụng kiến trúc 3 tầng:

```text
External Data (Nhóm A / Nhóm B) -> Adapter / Normalizer (src/adapters.py) -> Canonical Internal Schema (Nhóm C)
```

- Nhóm C sở hữu **Canonical Internal Schema** cho Document (`chunk_id`, `content`, `title`, `skill_id`, `curriculum_ref`, `summary`) và Prerequisite Graph (node `{"skill_id", "title", "summary"}`, cạnh `prerequisite_skill -> target_skill`).
- **Adapter** chịu trách nhiệm ánh xạ, validate và chuẩn hoá dữ liệu nguồn; BM25, Dense, RRF và Retriever API chỉ làm việc trên schema nội bộ ổn định.
- Không yêu cầu Nhóm A/B sửa schema nguồn và không tự suy đoán schema thực tế của A/B khi chưa có bằng chứng.

### Tóm tắt quyết định nội bộ của Nhóm C và phương án Fallback

| Vấn đề | Quyết định nội bộ của C | Thông tin cần xác minh | Fallback | Trạng thái |
|---|---|---|---|---|
| **Card ID** | Canonical dùng `chunk_id` | Schema thực tế A | Hỗ trợ `id` là alias tương thích trong adapter (`normalize_knowledge_card`) | `PROPOSED` / `PENDING` (A) |
| **Card metadata** | Schema chuẩn của C (`title`, `skill_id`, `curriculum_ref`, `summary` tuỳ chọn) | Trường thực tế A | Chuẩn hoá trường thiếu/`None` thành `""`; bảo toàn metadata mở rộng | `PROPOSED` / `PENDING` (A) |
| **Graph node ID** | Canonical dùng `skill_id` | Node ID thực tế B | Adapter mapping tường minh (`skill_id_attr` trong `adapt_prerequisite_graph`) | `PROPOSED` / `PENDING` (B) |
| **Graph edge** | Canonical `prerequisite_skill -> target_skill` | Chiều cạnh thực tế B | Không đoán chiều; cấu hình tường minh qua `edge_direction` | `PROPOSED` / `PENDING` (B) |
| **Tutor mode** | Validate enum (`remediate_step`, `attempt_switch`, `concept_lookup`) | Hành vi từ D | Chưa thay đổi retrieval behavior ở Level 1 | `PROPOSED` / `PENDING` (D) |

---

## 1. Kết quả Audit Codebase hiện tại

### 1.1. Chức năng và Interface hiện tại của các module

| Module | Thành phần chính | Interface hiện tại | Ghi chú |
|---|---|---|---|
| `src/retrieval/types.py` | `Document`, `ScoredDocument`, `validate_corpus` | `Document = Dict[str, Any]`<br>`ScoredDocument(doc_id: str, score: float, document: Document = {})` (frozen dataclass)<br>`validate_corpus(corpus) -> List[Document]` | Dùng chung cho BM25 và Dense. Hiện chỉ kiểm tra khóa `"id"` và `"content"`. |
| `src/retrieval/bm25_retriever.py` | `BM25Retriever` | `__init__(k1=1.5, b=0.75)`<br>`index(corpus) -> None`<br>`search(query: str, top_k: int = 10) -> List[ScoredDocument]` | Chỉ index `d["content"]`; lọc `scores[i] > 0`; gọi `preprocess_query` và `tokenize`. |
| `src/retrieval/dense_retriever.py` | `Embedder`, `SentenceTransformerEmbedder`, `DenseRetriever` | `DenseRetriever(embedder=None, model_name=DEFAULT_MODEL_NAME)`<br>`index(corpus) -> None`<br>`load_index(matrix: np.ndarray, corpus) -> None`<br>`search(query: str, top_k: int = 10) -> List[ScoredDocument]` | Lazy-load model khi `encode()`. Chỉ encode `d["content"]`; trả đủ `top_k` (kể cả `score <= 0`); gọi `preprocess_query`. Chưa có `save_index`/nạp từ đĩa. |
| `src/retrieval/rrf_fusion.py` | `reciprocal_rank_fusion` | `reciprocal_rank_fusion(ranked_lists, k=60, top_k=None) -> List[ScoredDocument]` | Cộng dồn `1 / (k + rank)`, khử trùng trong cùng list, tie-breaking bằng `first_seen`, giữ `document` bằng `setdefault`. |
| `src/graph/prerequisite_expansion.py` | `PrerequisiteGraphExpander` | `__init__(graph=None)`, `from_edges(edges)`, `from_graphml(path)`<br>`get_prerequisites(skill_id, depth=1, max_nodes=None) -> List[Dict[str, object]]`<br>`get_node_attr(skill_id, attr, default="") -> str` | BFS ngược theo `predecessors` (`A -> B` nghĩa là A là tiên quyết của B), `depth` trong `[1, 2]`, chống cycle, skill không có trong graph trả về `[]`. |
| `src/retriever_api.py` | `RetrieverRequest`, `RetrievedChunk`, `PrerequisiteConcept`, `RetrieverResponse`, `CurriculumRAGRetriever`, `curriculum_rag_retriever`, `load_knowledge_cards` | `CurriculumRAGRetriever(cards, graph=None, embedder=None, top_k=5, candidate_k=20, rrf_k=60, graph_depth=1, max_prerequisites=5)`<br>`retrieve(request: RetrieverRequest) -> RetrieverResponse`<br>`curriculum_rag_retriever(request: Mapping, retriever) -> Dict[str, Any]` | Tự chuyển `chunk_id` -> `id`, tự khởi tạo `BM25Retriever()` và `DenseRetriever(embedder=embedder)` nếu có `embedder`. `mode` chỉ validate, chưa đổi hành vi. |
| `src/utils/text_processing.py` | `normalize_whitespace`, `normalize_text`, `preprocess_query`, `tokenize` | `preprocess_query(query: object) -> str`<br>`tokenize(text: str, lowercase: bool = True) -> List[str]` | `preprocess_query` dùng chung cho cả BM25 và Dense; `tokenize` chỉ BM25 dùng. |
| `configs/retrieval_config.yaml` | Cấu hình mặc định | YAML (`top_k`, `candidate_k`, `bm25`, `dense`, `rrf`, `graph_expansion`, `data`) | Chưa được code tự động nạp. |

### 1.2. Luồng dữ liệu và Dependency hiện tại

```text
Request dict
  -> RetrieverRequest (Pydantic validation)
  -> CurriculumRAGRetriever.retrieve()
       ├── BM25Retriever.search(query, candidate_k)
       │     └── text_processing.preprocess_query() + text_processing.tokenize()
       ├── DenseRetriever.search(query, candidate_k)   [tuỳ chọn nếu có embedder]
       │     └── text_processing.preprocess_query() + Embedder.encode()
       ├── reciprocal_rank_fusion([bm25_list, dense_list], k=rrf_k, top_k=top_k)
       └── PrerequisiteGraphExpander.get_prerequisites(skill_id, depth, max_nodes) [nếu include_prerequisites=True]
             └── ánh xạ skill_id -> knowledge card trong self._docs (fallback sang graph node attrs)
  -> RetrieverResponse (Pydantic) -> dict
```

### 1.3. Điểm không nhất quán và vấn đề phát hiện

1. **Không nhất quán tên trường định danh (`id` vs `chunk_id`):**
   - `types.py`, `bm25_retriever.py`, `dense_retriever.py`, `tests/test_bm25.py`, `tests/test_dense.py` yêu cầu khóa `"id"`.
   - `docs/api_contract.md`, `README.md`, `RetrievedChunk`, `tests/test_retriever_api.py` dùng khóa `"chunk_id"`.
   - Hiện chỉ có `CurriculumRAGRetriever.__init__` làm cầu nối (`cid = c.get("chunk_id", c.get("id"))`). Nếu gọi trực tiếp `BM25Retriever.index(cards)` hoặc `DenseRetriever.index(cards)` trên dữ liệu từ `load_knowledge_cards()` chỉ có `chunk_id` thì sẽ raise `ValueError`.
2. **Xử lý `None` và chuỗi rỗng chưa chặt:**
   - `validate_corpus` ép `str(doc["content"])` và `str(doc["id"])`: nếu `content=None` sẽ trở thành `"None"`, nếu `content="   "` vẫn qua được kiểm tra.
   - `CurriculumRAGRetriever.retrieve()` dùng `str(r.document.get("title", ""))` và `str(r.document.get("curriculum_ref", ""))`: nếu giá trị là `None` thì sẽ xuất ra chuỗi `"None"` trong `RetrievedChunk`.
   - `PrerequisiteGraphExpander.get_node_attr()` nếu thuộc tính node có giá trị `None` cũng bị ép thành `"None"`.
3. **Khởi tạo `CurriculumRAGRetriever` chưa cho phép inject retriever đã khởi tạo sẵn:**
   - Hiện chỉ nhận `embedder=...` và luôn tự tạo mới `DenseRetriever` + chạy `index(self._docs)`. Không thể tái sử dụng `DenseRetriever` đã nạp vector index sẵn (`load_index`) hoặc truyền `BM25Retriever` có cấu hình `k1`, `b`, `tokenizer` tùy biến.
4. **RRF có 2 điểm biên cần lưu ý (sẽ xử lý ở Giai đoạn 4 sau khi chốt contract):**
   - Khi có document trùng trong **cùng một danh sách**, `enumerate(ranked, start=1)` vẫn tăng `rank` dù phần tử trùng bị bỏ qua, làm dịch thứ hạng phần tử đứng sau.
   - `docs.setdefault(item.doc_id, item.document)`: nếu danh sách đầu có `document={}` (rỗng) còn danh sách sau có metadata đầy đủ thì metadata bị mất.
5. **Khác biệt giữa BM25 và Dense về trường văn bản và ngưỡng điểm:**
   - Cả hai hiện chỉ dùng `d["content"]` (bỏ qua `title`). Cần thống nhất ở Giai đoạn 3 xem cả hai có dùng chung chiến lược ghép `title + content` hay không.
   - BM25 chỉ trả về `score > 0`, còn Dense trả đủ `top_k` (kể cả `score <= 0`). RRF vẫn hoạt động bình thường nhưng cần ghi rõ trong contract.
6. **Nguy cơ conflict khi phát triển song song (Long & Tú):**
   - `src/retrieval/types.py`: cả `BM25Retriever` và `DenseRetriever` đều dùng `ScoredDocument` và `validate_corpus`.
   - `src/utils/text_processing.py`: cả hai đều dùng `preprocess_query`.
   - `src/retriever_api.py`: Long là đầu mối tích hợp nhưng gọi trực tiếp `DenseRetriever` và `PrerequisiteGraphExpander` của Tú.

---

## 2. Đề xuất chuẩn hóa Document Schema

### 2.1. Quyết định kỹ thuật cho các câu hỏi thiết kế

| # | Câu hỏi | Phương án đề xuất | Lý do | Cần Tú xác nhận |
|---|---|---|---|---|
| 1 | Dùng `id` hay `chunk_id` làm định danh chuẩn? | Dùng `chunk_id` làm tên trường chuẩn ở tầng dữ liệu ngoài (`knowledge_cards.json`, API `RetrievedChunk`). Ở tầng nội bộ retriever (`Document` / `validate_corpus`), chấp nhận **cả `chunk_id` và `id`** và chuẩn hoá thành định danh thống nhất (`doc_id: str` trong `ScoredDocument`, giữ cả `"id"` và `"chunk_id"` đồng bộ trong dict nội bộ nếu cần). | Tương thích 100% với `docs/api_contract.md` (Nhóm A & D dùng `chunk_id`) mà không phá vỡ code/test hiện tại của `BM25Retriever` và `DenseRetriever` (đang dùng `id`). | Có |
| 2 | Input có `id` nhưng Dense/API dùng `chunk_id` (hoặc ngược lại)? | Hàm chuẩn hoá lấy `chunk_id` nếu có, ngược lại lấy `id`. Nếu **cả hai cùng xuất hiện nhưng khác giá trị** -> raise `ValueError` để tránh lệch ID giữa BM25 và Dense khi fusion bằng RRF. | Đảm bảo một document luôn có đúng 1 `doc_id` duy nhất xuyên suốt BM25, Dense và RRF. | Có |
| 3 | Thiếu `title`, `summary`, `skill_id`, `curriculum_ref`? | Tất cả là trường tùy chọn ở tầng retriever nội bộ (mặc định `""` hoặc `None`). Khi map sang `RetrievedChunk`, trường thiếu được điền `""`. Nếu thiếu `skill_id`, document vẫn được index/retrieve bình thường nhưng không ánh xạ vào Graph Expansion. | Không làm crash pipeline khi dữ liệu mẫu hoặc một số card từ Nhóm A thiếu trường không bắt buộc. | Có |
| 4 | Trường tùy chọn có giá trị `None`? | Pydantic chuẩn hoá hoặc helper đọc field chuyển `None` -> `""` khi xuất ra `RetrievedChunk` / `PrerequisiteConcept`. Không dùng `str(val)` trực tiếp lên `None`. | Tránh lỗi chuỗi `"None"` xuất hiện trong output gửi sang Tutor Agent. | Có |
| 5 | `content` thiếu, là `None`, không phải `str`, hoặc chỉ có khoảng trắng? | Raise `ValueError` / `ValidationError` ngay tại bước validate corpus. Tương tự với `id`/`chunk_id` bị thiếu, là `None`, hoặc chuỗi trắng. | Ngăn `str(None) -> "None"` và ngăn dữ liệu rác làm sai lệch IDF/embedding. | Có |
| 6 | Có giữ metadata bổ sung ngoài danh sách chuẩn không? | **Có.** Cấu hình Pydantic `extra="allow"` (hoặc giữ nguyên các khóa bổ sung trong `dict`). | Bảo toàn các trường mở rộng như `topic`, `card_type`, `grade`, `is_sample` hoặc metadata riêng từ Nhóm A mà không cần sửa schema liên tục. | Có |
| 7 | `ScoredDocument` có giữ nguyên metadata gốc không? | **Có.** `ScoredDocument.document` giữ nguyên toàn bộ metadata gốc của document (không cắt bỏ trường tùy chọn hay trường bổ sung). | Đảm bảo tầng API và đánh giá sau RRF vẫn đọc được đầy đủ `title`, `curriculum_ref`, `skill_id`, `summary`, v.v. | Có |

### 2.2. Đề xuất Interface cho `Document` và `ScoredDocument`

> **Lưu ý triển khai:** Ở Giai đoạn 1, tài liệu này đề xuất contract để thống nhất trước với Hoàng Tú. Không tự ý thay đổi kiểu dữ liệu trong `src/retrieval/types.py` khi chưa có xác nhận để tránh conflict với nhánh Dense/Graph.

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class DocumentModel(BaseModel):
    """Schema Pydantic đề xuất cho một knowledge card / document chuẩn."""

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
            raise ValueError("Document có cả 'chunk_id' và 'id' nhưng không khớp nhau.")
        if not has_chunk and has_id:
            out["chunk_id"] = str(out["id"]).strip()
        elif has_chunk:
            out["chunk_id"] = str(out["chunk_id"]).strip()
        return out

    @field_validator("chunk_id")
    @classmethod
    def _chunk_id_not_blank(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("chunk_id/id phải là chuỗi không rỗng.")
        return v.strip()

    @field_validator("content")
    @classmethod
    def _content_not_blank(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("content phải là chuỗi không rỗng.")
        return v


# Kiểu tương thích ngược cho BM25Retriever / DenseRetriever / RRF:
Document = Dict[str, Any]


@dataclass(frozen=True)
class ScoredDocument:
    """Một document kèm điểm số do retriever hoặc RRF tính ra."""

    doc_id: str
    score: float
    document: Document = field(default_factory=dict)
```

---

## 3. Đề xuất thống nhất Retriever Interfaces

### 3.1. Khởi tạo `CurriculumRAGRetriever`: So sánh phương án

| Tiêu chí | Phương án A (`embedder=...`) | Phương án B (`bm25_retriever=...`, `dense_retriever=...`) | **Phương án Kết hợp (Đề xuất)** |
|---|---|---|---|
| Tái sử dụng retriever đã khởi tạo | Không (luôn tạo mới và re-index) | Có | **Có** |
| Nạp vector index từ đĩa (`load_index`) | Không trực tiếp | Có | **Có** |
| Chạy BM25-only khi Dense chưa sẵn sàng | Có (`embedder=None`) | Có (`dense_retriever=None`) | **Có** (mặc định BM25-only) |
| Tránh khởi tạo lại embedding model | Không nếu tạo nhiều retriever | Có | **Có** |
| Giữ quá trình `import` nhẹ | Có (lazy import) | Có | **Có** |
| Test bằng `FakeEmbedder` & Mock `DenseRetriever` | Dễ với `FakeEmbedder` | Dễ với Mock `DenseRetriever` | **Hỗ trợ cả hai** |
| Tương thích ngược với code & test hiện tại | 100% | Phá vỡ signature cũ nếu bỏ `embedder` | **100% tương thích ngược** |

**Chữ ký đề xuất cho `CurriculumRAGRetriever.__init__`:**

```python
class CurriculumRAGRetriever:
    def __init__(
        self,
        cards: Sequence[Mapping[str, Any]],
        graph: Optional[PrerequisiteGraphExpander] = None,
        embedder: Optional[Embedder] = None,
        *,
        bm25_retriever: Optional[BM25Retriever] = None,
        dense_retriever: Optional[DenseRetriever] = None,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
        graph_depth: int = 1,
        max_prerequisites: int = 5,
    ) -> None:
        ...
```

**Quy tắc khởi tạo đề xuất:**
1. Nếu truyền `bm25_retriever`: sử dụng trực tiếp (cho phép inject `BM25Retriever` đã index hoặc tùy biến `k1`, `b`, `tokenizer`); nếu `None`, tự tạo `BM25Retriever()` và gọi `.index(self._docs)`.
2. Nếu truyền `dense_retriever` và `embedder` cùng lúc: raise `ValueError` để tránh mơ hồ.
3. Nếu truyền `dense_retriever`: sử dụng trực tiếp (ví dụ đã nạp sẵn index từ đĩa, không re-embed).
4. Nếu không truyền `dense_retriever` nhưng truyền `embedder`: tự tạo `DenseRetriever(embedder=embedder)` và gọi `.index(self._docs)`.
5. Nếu cả `dense_retriever` và `embedder` đều `None`: chạy chế độ **BM25-only**.

### 3.2. Interface `DenseRetriever` cần chốt với Hoàng Tú

Giữ nguyên phương thức hiện có trong `src/retrieval/dense_retriever.py` và đề xuất mở rộng nhẹ nếu Hoàng Tú triển khai lưu đĩa:

```python
class DenseRetriever:
    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None: ...

    def index(self, corpus: Sequence[Mapping[str, Any]]) -> None: ...

    def search(self, query: str, top_k: int = 10) -> List[ScoredDocument]: ...

    # Hiện có (nạp ma trận vector trong bộ nhớ):
    def load_index(self, matrix: np.ndarray, corpus: Sequence[Mapping[str, Any]]) -> None: ...

    # Tùy chọn (chỉ bổ sung vào contract chính thức nếu Tú triển khai lưu/nạp index đĩa ở Level 1):
    # def save_index(self, path: str) -> None: ...
    # @classmethod
    # def from_disk(cls, path: str, embedder: Optional[Embedder] = None) -> "DenseRetriever": ...
```

**Yêu cầu contract cho `DenseRetriever.search()`:**
- Trả về `List[ScoredDocument]` đã sắp xếp giảm dần theo `score` (cosine similarity).
- `ScoredDocument.doc_id` phải là `str` khớp 100% với `BM25Retriever` (`chunk_id`/`id`).
- `ScoredDocument.document` giữ nguyên toàn bộ metadata gốc.
- Không tải model nặng khi `__init__` hoặc `import`.

### 3.3. Interface `PrerequisiteGraphExpander` cần chốt với Hoàng Tú

Giữ tương thích với triển khai hiện có trong `src/graph/prerequisite_expansion.py`:

```python
class PrerequisiteGraphExpander:
    def __init__(self, graph: Optional[nx.DiGraph] = None) -> None: ...

    @classmethod
    def from_edges(cls, edges: Iterable[Tuple[str, str]]) -> "PrerequisiteGraphExpander": ...

    @classmethod
    def from_graphml(cls, path: str) -> "PrerequisiteGraphExpander": ...

    def get_prerequisites(
        self,
        skill_id: str,
        depth: int = 1,
        max_nodes: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        """Trả về [{"skill_id": str, "depth": int}, ...], sắp xếp gần trước (depth 1 -> 2)."""
        ...

    def get_node_attr(self, skill_id: str, attr: str, default: str = "") -> str: ...
```

**Quy ước hành vi cần chốt:**
- **Chiều cạnh:** `A -> B` nghĩa là `A` là tiên quyết của `B` (dùng `graph.predecessors(node)`).
- **Depth:** chỉ chấp nhận `1 <= depth <= 2`; ngoài khoảng raise `ValueError`.
- **Chống lặp & chu trình:** không lặp node, không chứa chính `skill_id`.
- **Skill không tồn tại trong graph:** trả về `[]` (không raise lỗi), `retrieved_chunks` vẫn hoạt động bình thường.
- **Skill có trong graph nhưng không có knowledge card tương ứng:** fallback sang `get_node_attr(sid, "title", sid)` và `get_node_attr(sid, "summary", "")` (không để `None` thành `"None"`).

### 3.4. Interface `reciprocal_rank_fusion`

```python
def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[ScoredDocument]],
    k: int = 60,
    top_k: Optional[int] = None,
) -> List[ScoredDocument]:
    ...
```

**Quy ước hành vi:**
- **Input:** danh sách các danh sách `ScoredDocument` đã xếp hạng giảm dần (hạng bắt đầu từ 1). Bỏ qua điểm gốc của từng retriever.
- **Output:** `List[ScoredDocument]` với `score = sum(1.0 / (k + rank_i))`, sắp xếp giảm dần, tối đa `top_k` phần tử (nếu `top_k is not None`).
- **Validation:** `k >= 0`, `top_k > 0` (nếu không `None`), sai raise `ValueError`.
- **Document trùng trong cùng 1 danh sách:** chỉ tính lần xuất hiện đầu tiên; **đề xuất ở Giai đoạn 4** sử dụng bộ đếm `effective_rank` riêng (tăng khi không trùng) thay vì `enumerate` để tránh dịch hạng phần tử đứng sau.
- **Document trùng giữa nhiều danh sách:** cộng dồn điểm RRF.
- **Giữ metadata:** ưu tiên giữ `document` từ lần xuất hiện đầu tiên có metadata không rỗng (nếu bản đầu `document == {}` mà bản sau có metadata đầy đủ thì bổ sung).
- **Tie-breaking:** sắp xếp ổn định theo `(-score, first_seen)` để kết quả hoàn toàn xác định.

### 3.5. Contract `src/utils/text_processing.py`

- `preprocess_query(query: object) -> str`: **dùng chung giữa BM25 và Dense**. Chỉ thực hiện kiểm tra kiểu `str`, chuẩn hoá Unicode NFC, gộp khoảng trắng và chặn chuỗi rỗng. **Không** lowercase, **không** tách từ, **không** xóa ký hiệu Toán học trong `preprocess_query` để không làm ảnh hưởng đến embedding của Dense Retrieval.
- `tokenize(text: str, lowercase: bool = True) -> List[str]`: chỉ dùng cho BM25 (sẽ nâng cấp tiếng Việt ở Giai đoạn 2, không ảnh hưởng Dense).

---

## 4. Danh sách vấn đề cần xác nhận với các nhóm và Hoàng Tú

> **Quy ước trạng thái:**
> - `PROPOSED`: đề xuất nội bộ của Nhóm C (đã có hướng triển khai/adapter nội bộ).
> - `CONFIRMED`: chỉ dùng khi đã có xác nhận thực tế từ người hoặc nhóm có trách nhiệm.
> - `PENDING`: chưa có thông tin xác nhận thực tế.
> - `BLOCKED`: không thể tiếp tục nếu thiếu quyết định hoặc dữ liệu cần thiết.
>
> Không tự chuyển trạng thái `PENDING` sang `CONFIRMED` khi chưa có xác nhận thực tế.

### Thay đổi đề xuất liên quan tới file Hoàng Tú phụ trách (chưa tự ý chỉnh sửa)

Để tránh conflict và tôn trọng phạm vi sở hữu module của Hoàng Tú (`dense_retriever.py`, `prerequisite_expansion.py`, và phần dùng chung `types.py`):
- **Cần thiết (để đồng bộ hoàn toàn tầng nội bộ sau khi Tú đồng ý):**
  1. `src/retrieval/types.py` (`validate_corpus`): chấp nhận `chunk_id` (ngoài `id`) và chặn `content=None`/khoảng trắng thay vì `str(doc["content"])` -> `"None"`. Hiện tại `CurriculumRAGRetriever` đã dùng adapter `normalize_knowledge_cards` và cầu nối `"id": doc["chunk_id"]` nên không bị chặn.
- **Tùy chọn (khuyến nghị sửa nhẹ để tránh lỗi khi không đi qua Graph Adapter):**
  2. `src/graph/prerequisite_expansion.py` (`get_node_attr`): trả `default` khi thuộc tính node là `None` thay vì `str(None) -> "None"`. Hiện `adapt_prerequisite_graph` và `CurriculumRAGRetriever._safe_graph_attr` đã chủ động phòng vệ trường hợp này.

### A. Câu hỏi dành cho Nhóm A — Knowledge Cards (`knowledge_cards.json`)

| ID | Nội dung cần xác nhận | Phương án đề xuất | Phương án fallback nếu chưa phản hồi | Người phụ trách | Trạng thái |
|---|---|---|---|---|---|
| A1 | Schema chính thức của `knowledge_cards.json` (dạng list JSON hay object bọc ngoài?) | Danh sách JSON (`List[dict]`) như giả định trong `load_knowledge_cards`. | Hỗ trợ `List[dict]` mặc định; dùng `data/sample/sample_knowledge_cards.json` để phát triển. | Nhóm A | `PENDING` |
| A2 | Tên trường định danh chính thức: `chunk_id`, `id` hay tên khác? | Dùng `chunk_id` làm tên chuẩn. | Adapter trong `load_knowledge_cards` / `validate_corpus` chấp nhận cả `chunk_id` và `id`. | Nhóm A | `PENDING` |
| A3 | Danh sách trường bắt buộc và trường tùy chọn (`title`, `content`, `skill_id`, `curriculum_ref`, `summary`). | Bắt buộc: `chunk_id`, `content`. Tùy chọn nhưng khuyến nghị: `title`, `skill_id`, `curriculum_ref`, `summary`. | Điền `""` cho các trường hiển thị bị thiếu/`None` ở tầng API. | Nhóm A | `PENDING` |
| A4 | Định dạng công thức Toán học: LaTeX (`$...$`), Unicode (`√`, `≤`, `²`), hay kết hợp? | LaTeX inline `$...$` (hoặc thống nhất rõ để tokenizer BM25 bảo toàn). | Thiết kế bộ dữ liệu mẫu dùng LaTeX `$...$`, tokenizer bảo toàn cả ký hiệu Toán Unicode lẫn cú pháp LaTeX cơ bản. | Nhóm A | `PENDING` |
| A5 | Quy ước đặt tên và cấu trúc của `skill_id` (ví dụ `algebra.linear_eq` hay `MATH8_C3_B1`). | Chuỗi ngắn, duy nhất, không dấu, không khoảng trắng, khớp 1-1 với node ID của Nhóm B. | Xử lý `skill_id` như chuỗi opaque (`str`), không hardcode định dạng. | Nhóm A & B | `PENDING` |
| A6 | Có trường metadata bổ sung nào cần bảo toàn qua pipeline không (ví dụ `grade`, `topic`, `card_type`, `source`)? | Bảo toàn toàn bộ extra metadata trong `ScoredDocument.document`; chỉ lọc theo Output Contract ở `RetrievedChunk`. | Giữ toàn bộ trường phụ qua `extra="allow"` / dict gốc. | Nhóm A | `PENDING` |

### B. Câu hỏi dành cho Nhóm B — Knowledge Graph (`vn_math_kg.graphml`)

| ID | Nội dung cần xác nhận | Phương án đề xuất | Phương án fallback nếu chưa phản hồi | Người phụ trách | Trạng thái |
|---|---|---|---|---|---|
| B1 | Schema thuộc tính của node và edge trong `vn_math_kg.graphml` (ví dụ `title`, `summary`, `label`, `relation`). | Node ID là `skill_id`; thuộc tính node có `title` và `summary` (tùy chọn). | Dùng `get_node_attr(sid, "title", sid)` và fallback sang card tương ứng trong `knowledge_cards.json`. | Nhóm B | `PENDING` |
| B2 | Cách liên kết `skill_id` giữa đồ thị và `knowledge_cards.json` (1-1 hay 1 skill có nhiều cards?). | 1 `skill_id` có thể gắn với 1 hoặc nhiều card; khi tạo `PrerequisiteConcept` lấy card đại diện đầu tiên hoặc thuộc tính node. | Giữ cơ chế tìm card đầu tiên khớp `skill_id`, fallback sang node graph. | Nhóm B & A | `PENDING` |
| B3 | Hướng của cạnh prerequisite trong GraphML. | `A -> B` nghĩa là `A` là kỹ năng tiên quyết của `B` (khớp `PrerequisiteGraphExpander` hiện tại). | Nếu Nhóm B bàn giao chiều ngược `B -> A`, thêm tùy chọn `reverse=True` trong `from_graphml` (phần Hoàng Tú). | Nhóm B | `PENDING` |
| B4 | Định dạng file graph bàn giao (`.graphml` chuẩn NetworkX hay JSON/CSV?). | `.graphml` tương thích `nx.read_graphml`. | Dùng `from_edges` trên đồ thị mẫu trong test khi chưa có file thật. | Nhóm B | `PENDING` |
| B5 | Cách xử lý khi `skill_id` từ request không có trong đồ thị. | Trả về `prerequisite_concepts: []` (không lỗi), vẫn trả `retrieved_chunks` bình thường. | Đã cài sẵn hành vi trả về `[]` trong `PrerequisiteGraphExpander`. | Nhóm B & D | `PENDING` |

### C. Câu hỏi dành cho Nhóm D — Tutor Agent (Hành vi `mode` ở Level 1)

| ID | Nội dung cần xác nhận | Phương án đề xuất | Phương án fallback nếu chưa phản hồi | Người phụ trách | Trạng thái |
|---|---|---|---|---|---|
| C1 | Trường `mode` (`remediate_step`, `attempt_switch`, `concept_lookup`) ở Level 1 chỉ cần validate enum hay cần thay đổi logic truy hồi? | Ở Level 1 chỉ validate enum (đúng như `docs/api_contract.md` hiện tại), không tự suy diễn logic phức tạp. | Giữ validate enum và ghi rõ trong `api_contract.md`. | Nhóm D | `PENDING` |
| C2 | Có yêu cầu thay đổi `top_k` theo từng `mode` không? | Giữ `top_k` mặc định (5) cho mọi mode ở Level 1, trừ khi Nhóm D nêu cụ thể. | Giữ nguyên `top_k=5`. | Nhóm D | `PENDING` |
| C3 | Có yêu cầu tự động bật/tắt `include_prerequisites` theo `mode` không, hay luôn tuân theo cờ `include_prerequisites` trong request? | Luôn tuân theo cờ `include_prerequisites` tường minh trong request để hành vi dễ dự đoán. | Tuân theo `request.include_prerequisites`. | Nhóm D | `PENDING` |
| C4 | Output schema (`retrieved_chunks`, `prerequisite_concepts`) có khác nhau giữa các `mode` không? | Giữ duy nhất 1 schema `RetrieverResponse` thống nhất cho cả 3 mode. | Giữ nguyên `RetrieverResponse` hiện tại. | Nhóm D | `PENDING` |

### D. Câu hỏi dành cho Nguyễn Chí Hoàng Tú (Nội bộ Tiểu nhóm C)

| ID | Nội dung cần xác nhận | Phương án đề xuất | Phương án fallback nếu chưa phản hồi | Người phụ trách | Trạng thái |
|---|---|---|---|---|---|
| D1 | Document schema chuẩn và định danh `chunk_id` / `id` (mục 2). | Chấp nhận cả `chunk_id` và `id`, chuẩn hoá về cùng `doc_id`, chặn `content` rỗng/`None`, giữ extra metadata. | Giữ tương thích ngược với `id` hiện có trong `types.py` cho đến khi Tú xác nhận. | Nguyễn Chí Hoàng Tú | `PENDING` |
| D2 | Interface `DenseRetriever.search()` (trả về `List[ScoredDocument]` sắp xếp giảm dần, cùng `doc_id` với BM25). | Giữ nguyên chữ ký hiện tại, cam kết khớp `doc_id` và giữ metadata đầy đủ. | Đang khớp với `src/retrieval/dense_retriever.py` hiện tại. | Nguyễn Chí Hoàng Tú | `PENDING` |
| D3 | Cấu trúc `ScoredDocument` (frozen dataclass `doc_id`, `score`, `document`). | Giữ nguyên dataclass `ScoredDocument` trong `src/retrieval/types.py`. | Không thay đổi `ScoredDocument` khi chưa thống nhất. | Nguyễn Chí Hoàng Tú | `PENDING` |
| D4 | Cơ chế lưu và nạp vector index đĩa của `DenseRetriever` (có cần `save_index` / `from_disk` ở Level 1 không?). | Giữ `load_index(matrix, corpus)` in-memory là bắt buộc; `save_index`/nạp từ file là tùy chọn nếu Tú triển khai. | `CurriculumRAGRetriever` cho phép inject `dense_retriever` đã nạp sẵn index theo bất kỳ cách nào Tú chọn. | Nguyễn Chí Hoàng Tú | `PENDING` |
| D5 | Interface `PrerequisiteGraphExpander` và cách xử lý skill thiếu card / không có trong graph. | Giữ nguyên chữ ký `get_prerequisites(skill_id, depth=1, max_nodes=None)` và `get_node_attr(...)`; không để `None` biến thành `"None"`. | Giữ nguyên interface hiện có trong `prerequisite_expansion.py`. | Nguyễn Chí Hoàng Tú | `PENDING` |
| D6 | Cách sử dụng `skill_id` (lọc hay chỉ dùng cho Graph Expansion? Dense có encode `title + content` cùng BM25 không?). | Ở Level 1, `skill_id` dùng cho Graph Expansion (không lọc cứng retrieval); thống nhất ở Giai đoạn 3 việc ghép `title + content`. | Giữ `skill_id` chỉ dùng cho Graph Expansion như hiện tại. | Nguyễn Chí Hoàng Tú | `PENDING` |
| D7 | Phạm vi thay đổi `src/utils/text_processing.py` (Long nâng cấp `tokenize` cho tiếng Việt ở Giai đoạn 2). | Long chỉ thay đổi `tokenize` và các helper riêng cho BM25; không tự ý đổi hành vi `preprocess_query` khi chưa trao đổi. | Giữ nguyên `preprocess_query` như hiện tại. | Nguyễn Chí Hoàng Tú | `PENDING` |
| D8 | Việc sử dụng chung `preprocess_query` giữa BM25 và Dense, và phương án khởi tạo kết hợp của `CurriculumRAGRetriever` (mục 3.1). | Dùng chung `preprocess_query` (chỉ NFC + chuẩn hoá khoảng trắng + chặn rỗng); `CurriculumRAGRetriever` hỗ trợ cả `embedder=...` lẫn `bm25_retriever=...`/`dense_retriever=...`. | Giữ constructor hiện tại cho đến khi Tú đồng ý mở rộng. | Nguyễn Chí Hoàng Tú | `PENDING` |
