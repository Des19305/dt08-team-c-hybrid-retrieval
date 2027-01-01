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

### 3.1. Phân công công việc và trách nhiệm thành viên

> **Lưu ý:** Đây là **phương án phân công dự kiến ban đầu**, chưa phải phân công chính thức cuối cùng. Cần hai thành viên thảo luận và xác nhận. Các nhiệm vụ dưới đây mới chỉ được **phân công**, chưa được ghi nhận là đã hoàn thành (xem trạng thái thực tế ở mục 11).

#### Nguyễn Trọng Hiển Long – Phụ trách Sparse Retrieval và Fusion

**A. BM25 Sparse Retrieval**
- Hoàn thiện module [`src/retrieval/bm25_retriever.py`](src/retrieval/bm25_retriever.py).
- Nghiên cứu và lựa chọn phương pháp tokenization phù hợp với tiếng Việt.
- Xử lý corpus kiến thức Toán THCS và truy vấn đầu vào.
- Kiểm thử và đánh giá chất lượng truy hồi BM25.

**B. Reciprocal Rank Fusion (RRF)**
- Hoàn thiện module [`src/retrieval/rrf_fusion.py`](src/retrieval/rrf_fusion.py).
- Kết hợp kết quả từ BM25 và Dense Retrieval.
- Xử lý document xuất hiện trong nhiều danh sách kết quả.
- Nghiên cứu tham số RRF và số lượng kết quả phù hợp.

**C. Tích hợp hệ thống**
- Phụ trách đầu mối tích hợp các thành phần retrieval vào pipeline chung.
- Phối hợp với Hoàng Tú hoàn thiện [`src/retriever_api.py`](src/retriever_api.py).
- Viết unit test cho BM25 và RRF.
- Phối hợp kiểm thử toàn bộ pipeline.

#### Nguyễn Chí Hoàng Tú – Phụ trách Dense Retrieval và Prerequisite Graph Expansion

**A. Dense Retrieval**
- Hoàn thiện module [`src/retrieval/dense_retriever.py`](src/retrieval/dense_retriever.py).
- Nghiên cứu và lựa chọn embedding model phù hợp với tiếng Việt và nội dung Toán THCS.
- Xây dựng cơ chế embedding cho query và documents.
- Triển khai hoặc hoàn thiện tìm kiếm dựa trên cosine similarity.
- Nghiên cứu cơ chế lưu và nạp vector index.
- Viết unit test cho Dense Retrieval.

**B. Prerequisite Graph Expansion**
- Hoàn thiện module [`src/graph/prerequisite_expansion.py`](src/graph/prerequisite_expansion.py).
- Nghiên cứu và xử lý đồ thị tiên quyết từ `vn_math_kg.graphml` do Tiểu nhóm B cung cấp.
- Triển khai mở rộng đồ thị tiên quyết 1–2 bước.
- Xử lý node trùng lặp, vòng lặp và giới hạn số lượng node mở rộng.
- Kiểm thử kết quả mở rộng đồ thị.

**C. Tích hợp hệ thống**
- Phối hợp với Long đưa Dense Retrieval và Graph Expansion vào pipeline chung.
- Phối hợp với Tiểu nhóm B để thống nhất schema và chiều quan hệ của đồ thị tiên quyết.
- Hỗ trợ kiểm thử integration test.

#### Công việc chung của hai thành viên

1. Thống nhất Input/Output Contract giữa các module (xem [docs/api_contract.md](docs/api_contract.md)).
2. Thống nhất định dạng document và dữ liệu đầu vào.
3. Phối hợp tích hợp pipeline theo luồng xử lý:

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

4. Cùng thực hiện integration test.
5. Cùng đánh giá hệ thống bằng Recall@K, MRR@K và nDCG@K.
6. Cùng cập nhật tài liệu kỹ thuật.
7. Cùng phối hợp bàn giao module cho Tiểu nhóm D.

#### Bảng phân công module (dự kiến)

| Module/File | Người phụ trách chính | Trách nhiệm phối hợp |
|---|---|---|
| `bm25_retriever.py` | Nguyễn Trọng Hiển Long | Hoàng Tú |
| `rrf_fusion.py` | Nguyễn Trọng Hiển Long | Hoàng Tú |
| `dense_retriever.py` | Nguyễn Chí Hoàng Tú | Long |
| `prerequisite_expansion.py` | Nguyễn Chí Hoàng Tú | Long |
| `retriever_api.py` | Nguyễn Trọng Hiển Long | Hoàng Tú |
| `text_processing.py` | Cả hai | Cả hai |
| `tests/` | Mỗi người phụ trách module của mình | Cả hai |
| `evaluation/` | Cả hai | Cả hai |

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
├── data/                             # Dữ liệu (README + sample/sample_knowledge_cards.json)
├── src/
│   ├── adapters.py                   # Card Adapter & Graph Adapter (External -> Canonical Schema)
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

### 10.1. Chạy thử với bộ dữ liệu mẫu Toán THCS

Trong thời gian chờ dữ liệu chính thức từ Nhóm A, bạn có thể chạy thử pipeline với bộ dữ liệu mẫu tại `data/sample/sample_knowledge_cards.json` (24 knowledge cards Toán THCS lớp 6–9). **Lưu ý:** đây chỉ là dữ liệu mẫu phục vụ phát triển và kiểm thử nội bộ của Nhóm C, **không phải** dữ liệu chính thức của Nhóm A.

```python
from src.graph.prerequisite_expansion import PrerequisiteGraphExpander
from src.retriever_api import CurriculumRAGRetriever, curriculum_rag_retriever, load_knowledge_cards

cards = load_knowledge_cards("data/sample/sample_knowledge_cards.json")
graph = PrerequisiteGraphExpander.from_edges([
    ("arithmetic.rational_numbers", "equations.linear_one_var"),
    ("equations.linear_one_var", "equations.quadratic_one_var"),
])
retriever = CurriculumRAGRetriever(cards, graph=graph, graph_depth=2)

result = curriculum_rag_retriever(
    {
        "query": "công thức nghiệm phương trình bậc hai",
        "skill_id": "equations.quadratic_one_var",
        "mode": "concept_lookup",
        "include_prerequisites": True,
    },
    retriever,
)
```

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
