# Kiến trúc hệ thống – Tiểu nhóm C

## 1. Vị trí trong ĐT-08

Tiểu nhóm C chịu trách nhiệm tầng **truy hồi (retrieval)** của hệ thống Hybrid RAG:

- Nhóm A cung cấp `knowledge_cards.json` (các chunk kiến thức).
- Nhóm B cung cấp `vn_math_kg.graphml` (đồ thị kiến thức, quan hệ tiên quyết).
- Nhóm C (tài liệu này) cung cấp API `curriculum_rag_retriever`.
- Tutor Agent gọi API để lấy ngữ cảnh sinh giải thích/gợi ý.

## 2. Luồng dữ liệu

```text
Query -> Text Processing -> BM25  ─┐
                         -> Dense ─┴-> RRF -> Prerequisite Expansion -> Response
```

| Thành phần | File | Vai trò | Trạng thái |
|---|---|---|---|
| Text Processing | `src/utils/text_processing.py` | Chuẩn hoá Unicode/khoảng trắng, kiểm tra query, tách token; giữ ký hiệu toán | Cơ bản |
| BM25 | `src/retrieval/bm25_retriever.py` | Truy hồi thưa bằng `rank_bm25` | Cơ bản (chưa tinh chỉnh tokenizer tiếng Việt) |
| Dense | `src/retrieval/dense_retriever.py` | Embedding + cosine similarity, embedder tiêm được, tải model lười | Cơ bản trong bộ nhớ; chưa lưu index, chưa chọn model |
| RRF | `src/retrieval/rrf_fusion.py` | `RRF(d) = Σ 1/(k + rank_i(d))` | Cơ bản |
| Graph Expansion | `src/graph/prerequisite_expansion.py` | BFS ngược 1–2 bước, chống vòng, giới hạn node | Cơ bản; chưa thử với `vn_math_kg.graphml` thật |
| Retriever API | `src/retriever_api.py` | Schema Pydantic + pipeline đầu-cuối | Cơ bản; `mode` chưa ảnh hưởng hành vi |
| Evaluation | `evaluation/evaluate_retrieval.py` | Hàm Recall/MRR/nDCG | Khung, chưa có dữ liệu nhãn |

## 3. Quyết định thiết kế

- **Không tác dụng phụ khi import**: model và dữ liệu chỉ được tải khi gọi.
- **Document** là `dict` với tối thiểu `id` (hoặc `chunk_id` ở tầng API) và `content`; mọi metadata được giữ nguyên qua BM25/Dense/RRF. Đề xuất chuẩn hoá Document schema và cơ chế inject retriever chi tiết xem tại [docs/interface_alignment.md](interface_alignment.md) (trạng thái `PENDING` chờ Hoàng Tú xác nhận).
- **Quy ước cạnh đồ thị**: `A -> B` nghĩa là A là tiên quyết của B.
- **Dense tuỳ chọn trong API**: không truyền `embedder` (hoặc `dense_retriever` theo đề xuất mở rộng) thì chỉ chạy BM25.
- **`relevance_score`** là điểm RRF (khoảng nhỏ, chỉ có ý nghĩa so sánh thứ hạng), không phải xác suất.

## 4. Việc còn mở

- Tokenizer tiếng Việt cho BM25.
- Chọn/đánh giá embedding model; lưu và nạp index.
- Thống nhất schema `knowledge_cards.json` và thuộc tính node GraphML với nhóm A/B.
- Dùng `mode` để điều chỉnh truy hồi; reranking (nếu cần ở Level sau).
- Đánh giá thực nghiệm khi có nhãn thật.
