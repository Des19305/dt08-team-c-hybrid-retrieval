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

## Quy ước tích hợp (cần xác nhận với nhóm khác)

**Nhóm A – `knowledge_cards.json`**: danh sách object, mỗi card có `chunk_id` (hoặc `id`), `skill_id`, `title`, `content`, `curriculum_ref`, tuỳ chọn `summary`.

**Nhóm B – `vn_math_kg.graphml`**: cạnh có hướng `tiên_quyết -> kỹ_năng`; node id là `skill_id`; thuộc tính node `title`, `summary` (tuỳ chọn).

**Tutor Agent**: chỉ gọi `curriculum_rag_retriever(...)`; không phụ thuộc nội bộ BM25/Dense/RRF.

> Đây là giả định của nhóm C; schema thật chưa được nhóm A/B bàn giao.
> Chi tiết đề xuất thống nhất Document schema, interface khởi tạo `CurriculumRAGRetriever` và danh sách câu hỏi chờ xác nhận (Nhóm A, B, D và Hoàng Tú) xem tại [docs/interface_alignment.md](interface_alignment.md).
> Trong thời gian chờ dữ liệu chính thức từ Nhóm A, bộ dữ liệu mẫu phát triển Toán THCS nằm tại `data/sample/sample_knowledge_cards.json` (chỉ dùng để phát triển/kiểm thử nội bộ, không phải dữ liệu chính thức).
