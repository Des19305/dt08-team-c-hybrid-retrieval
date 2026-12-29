# ĐT-08 – Tiểu nhóm C: Hybrid Retrieval & Reranking

## 1. Giới thiệu đề tài

**ĐT-08: Information Retrieval & RAG – Xây dựng Hệ thống Hybrid RAG Kết hợp Đồ thị Kiến thức Chương trình Toán THCS Hỗ trợ Giải thích và Sinh Gợi ý.**

Repository này chứa phần việc của **Tiểu nhóm C**: tầng truy hồi (retrieval) cho hệ thống gia sư Toán THCS.

## 2. Vai trò và nhiệm vụ của Tiểu nhóm C

1. BM25 Sparse Retrieval (truy hồi thưa theo từ khoá).
2. Dense Retrieval (truy hồi theo vector embedding).
3. Kết hợp kết quả bằng Reciprocal Rank Fusion (RRF).
4. Mở rộng đồ thị tiên quyết 1–2 bước (Prerequisite Graph Expansion).
5. Đóng gói thành API `curriculum_rag_retriever` để tích hợp với Tutor Agent.

## 3. Thành viên thực hiện

- Nguyễn Trọng Hiển Long
- Nguyễn Chí Hoàng Tú

## 4. Mục tiêu Level 1

Hoàn thành pipeline cơ bản chạy được đầu-cuối (BM25 + Dense + RRF + mở rộng tiên quyết) và API đúng hợp đồng, kịp hạn nộp **14/01/2027**. Reranking và các tính năng nâng cao nằm ngoài phạm vi hiện tại.

## 5. Kiến trúc tổng quan

Hệ thống nhận một truy vấn, truy hồi song song bằng BM25 và Dense, hợp nhất bằng RRF, sau đó (tuỳ chọn) bổ sung các khái niệm tiên quyết từ đồ thị kiến thức. Chi tiết: [docs/architecture.md](docs/architecture.md).

## 6. Luồng xử lý

```text
User Query
    |
    v
Text Processing
    |
    +-----------------------+
    |                       |
    v                       v
BM25 Retrieval        Dense Retrieval
    |                       |
    +-----------+-----------+
                |
                v
          RRF Fusion
                |
                v
      Prerequisite Graph
          Expansion
                |
                v
       Retrieved Results
                |
                v
       Retriever API
```

- **Text Processing**: chuẩn hoá Unicode/khoảng trắng, kiểm tra query, giữ nguyên ký hiệu toán học.
- **BM25**: xếp hạng theo độ trùng khớp từ khoá.
- **Dense**: xếp hạng theo độ tương đồng cosine giữa embedding của query và tài liệu.
- **RRF**: `RRF(d) = Σ 1 / (k + rank_i(d))`, mặc định `k = 60`.
- **Graph Expansion**: lấy kỹ năng tiên quyết của `skill_id` trong 1–2 bước, không lặp node, tránh vòng lặp.

## 7. Cấu trúc thư mục

```text
├── README.md, requirements.txt, .gitignore, pytest.ini
├── configs/retrieval_config.yaml     # Tham số mặc định (có chú thích tiếng Việt)
├── data/                             # Dữ liệu (README + sample/ trống)
├── src/
│   ├── retriever_api.py              # API tích hợp + schema Pydantic
│   ├── retrieval/                    # bm25_retriever, dense_retriever, rrf_fusion, types
│   ├── graph/prerequisite_expansion.py
│   └── utils/text_processing.py
├── tests/                            # Unit test (pytest, không cần internet)
├── evaluation/                       # Khung đánh giá Recall/MRR/nDCG; results/ chứa kết quả sinh ra
└── docs/                             # architecture.md, api_contract.md
```

> `src/retrieval/types.py` là file nhỏ bổ sung (kiểu `ScoredDocument`, kiểm tra corpus) để tránh import vòng giữa các retriever; `pytest.ini` cấu hình đường dẫn import cho test.

## 8. Cài đặt môi trường

Yêu cầu Python 3.10+ (đã chạy thử với 3.11).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`sentence-transformers` kéo theo PyTorch (dung lượng lớn). Nếu chỉ chạy test/BM25 có thể tạm bỏ dòng này; Dense Retrieval với model thật cần cài và tải model lần đầu (cần internet).

## 9. Chạy kiểm thử

```bash
pytest
```

Test không cần internet; Dense được test bằng embedder giả lập.

## 10. Sử dụng API ở mức cơ bản

```python
from src.retriever_api import CurriculumRAGRetriever, curriculum_rag_retriever
from src.graph.prerequisite_expansion import PrerequisiteGraphExpander

cards = [{"chunk_id": "c1", "skill_id": "linear_eq", "title": "Phương trình bậc nhất",
          "content": "Giải phương trình bậc nhất một ẩn", "curriculum_ref": "Toán 8"}]
graph = PrerequisiteGraphExpander.from_edges([("arith", "linear_eq")])
retriever = CurriculumRAGRetriever(cards, graph=graph)   # thêm embedder=... để bật Dense

result = curriculum_rag_retriever(
    {"query": "giải phương trình bậc nhất", "skill_id": "linear_eq",
     "mode": "concept_lookup", "include_prerequisites": True},
    retriever,
)
```

Chi tiết hợp đồng: [docs/api_contract.md](docs/api_contract.md). Dữ liệu trong ví dụ chỉ để minh hoạ.

## 11. Tiến độ phát triển

Trạng thái hiện tại: **khung ban đầu với triển khai cơ bản, đã có unit test nhỏ; chưa đánh giá trên dữ liệu thật.**

| Thành phần | Trạng thái |
|---|---|
| Text Processing | Triển khai cơ bản |
| BM25 | Triển khai cơ bản (chưa có tokenizer tiếng Việt, chưa tinh chỉnh) |
| Dense | Interface + cosine trong bộ nhớ; chưa chọn/đánh giá model, chưa lưu index đĩa |
| RRF | Triển khai cơ bản |
| Graph Expansion | Triển khai cơ bản trên đồ thị nhỏ; chưa thử với GraphML thật |
| Retriever API | Nối đầu-cuối cơ bản; `mode` chưa ảnh hưởng hành vi |
| Evaluation | Chỉ có hàm metric; **chưa có kết quả thực nghiệm** |
| Nạp `knowledge_cards.json` / `vn_math_kg.graphml` | Có hàm nạp, chưa thử vì chưa có dữ liệu nhóm A/B |

Chưa làm: tokenizer tiếng Việt, chọn embedding model, lưu index, đánh giá thực nghiệm, thống nhất schema với nhóm A/B, đọc `configs/retrieval_config.yaml` tự động, reranking.

## 12. Repository và giấy phép

- Repository: https://github.com/Des19305/dt08-team-c-hybrid-retrieval
- Giấy phép: **chưa xác định**.
