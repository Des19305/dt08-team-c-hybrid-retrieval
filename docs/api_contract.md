# Hợp đồng API – `curriculum_rag_retriever`

Schema cài đặt bằng Pydantic trong [`src/retriever_api.py`](../src/retriever_api.py).

## Input Contract

```python
{
    "query": str,
    "skill_id": str,
    "mode": Literal["remediate_step", "attempt_switch", "concept_lookup"],
    "include_prerequisites": bool
}
```

| Trường | Kiểu | Bắt buộc | Ghi chú |
|---|---|---|---|
| `query` | str | Có | Không rỗng/chỉ khoảng trắng |
| `skill_id` | str | Có | Node trong đồ thị kiến thức, dùng để mở rộng tiên quyết |
| `mode` | enum | Có | Một trong 3 giá trị; hiện chỉ được kiểm tra hợp lệ, chưa đổi hành vi |
| `include_prerequisites` | bool | Không (mặc định `False`) | Bật mở rộng đồ thị |

## Output Contract

```python
{
    "retrieved_chunks": [
        {"chunk_id": str, "title": str, "content": str,
         "curriculum_ref": str, "relevance_score": float}
    ],
    "prerequisite_concepts": [
        {"skill_id": str, "title": str, "summary": str}
    ]
}
```

- `retrieved_chunks` sắp xếp giảm dần theo `relevance_score` (điểm RRF).
- `prerequisite_concepts` rỗng nếu `include_prerequisites=False`, chưa có đồ thị, hoặc skill không có tiên quyết.
- Corpus rỗng hoặc không khớp -> danh sách rỗng (không lỗi).
- Input sai schema -> `pydantic.ValidationError`.

## Ví dụ

```python
from src.retriever_api import CurriculumRAGRetriever, curriculum_rag_retriever, load_knowledge_cards
from src.graph.prerequisite_expansion import PrerequisiteGraphExpander

cards = load_knowledge_cards("data/knowledge_cards.json")      # nhóm A
graph = PrerequisiteGraphExpander.from_graphml("data/vn_math_kg.graphml")  # nhóm B
retriever = CurriculumRAGRetriever(cards, graph=graph)  # thêm embedder=... để bật Dense

result = curriculum_rag_retriever(
    {"query": "cách giải phương trình bậc nhất", "skill_id": "linear_eq",
     "mode": "concept_lookup", "include_prerequisites": True},
    retriever,
)
```

## Data Integration and Schema Normalization

1. **API Contract là hợp đồng tích hợp của Nhóm C:** Mọi client bên ngoài (bao gồm Tutor Agent của Nhóm D) chỉ gọi `curriculum_rag_retriever(...)` theo Input/Output Contract ở trên và không phụ thuộc vào BM25, Dense, RRF hay chi tiết adapter nội bộ.
2. **Tách biệt External Schema và Canonical Internal Schema:**
   - **External Schema:** cấu trúc dữ liệu nguồn thực tế do Nhóm A (`knowledge_cards.json`) và Nhóm B (`vn_math_kg.graphml`) bàn giao. Nhóm C **không** yêu cầu Nhóm A/B đổi schema và **không** coi các giả định hiện tại là schema đã được xác nhận.
   - **Canonical Internal Schema (do Nhóm C sở hữu):**
     - **Canonical Document:** `{"chunk_id": str, "content": str, "title": str, "skill_id": str, "curriculum_ref": str, "summary": str}` (có thể kèm metadata mở rộng).
     - **Canonical Prerequisite Graph:** node mang `{"skill_id": str, "title": str, "summary": str}`, cạnh có hướng chuẩn `prerequisite_skill -> target_skill`.
3. **Vai trò của Adapter (`src/adapters.py`):**
   - **Knowledge Card Adapter** (`normalize_knowledge_card`, `load_knowledge_cards`): tiếp nhận dữ liệu nguồn, chuẩn hoá alias tương thích đã đăng ký (`id` -> `chunk_id`), kiểm tra trường bắt buộc và chuẩn hoá trường tuỳ chọn về Canonical Document trước khi đưa vào BM25/Dense/RRF.
   - **Graph Adapter** (`adapt_prerequisite_graph`, `load_prerequisite_graph`): ánh xạ node ID, thuộc tính `title`/`summary` và chiều cạnh nguồn theo cấu hình tường minh về Canonical Prerequisite Graph trước khi đưa vào `PrerequisiteGraphExpander`.
4. **Quy tắc xử lý dữ liệu lỗi, trường thiếu và metadata tuỳ chọn:**
   - `chunk_id` (hoặc alias `id`): bắt buộc, không rỗng và duy nhất trong corpus. Nếu cả `chunk_id` và `id` cùng tồn tại nhưng khác nhau -> báo lỗi `ValueError`.
   - `content`: bắt buộc, phải là chuỗi không rỗng và không chỉ gồm khoảng trắng (`None`, `""`, `"   "` -> `ValueError`).
   - Trường tuỳ chọn (`title`, `skill_id`, `curriculum_ref`, `summary`) bị thiếu hoặc bằng `None` được chuẩn hoá thành `""` — **không** biến `None` thành `"None"` và **không** tự suy đoán metadata bị thiếu.
   - Metadata mở rộng ngoài danh sách chuẩn được bảo toàn qua tầng retrieval nội bộ; lỗi schema nguồn không làm thay đổi cấu trúc Output Contract.
   - Corpus rỗng hoặc không có kết quả khớp trả về danh sách rỗng; `include_prerequisites=False` luôn trả về `prerequisite_concepts: []`.

> **Lưu ý về dữ liệu mẫu:** Trong thời gian chờ dữ liệu chính thức từ Nhóm A/B, bộ dữ liệu mẫu phát triển Toán THCS nằm tại `data/sample/sample_knowledge_cards.json` (chỉ dùng cho phát triển và kiểm thử nội bộ, **không phải** dữ liệu chính thức của Nhóm A).
> Chi tiết đối chiếu trạng thái phụ thuộc và đề xuất nội bộ xem tại [docs/interface_alignment.md](interface_alignment.md).
