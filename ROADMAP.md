# ROADMAP — Phần việc Nguyễn Trọng Hiển Long (Tiểu nhóm C, ĐT-08)

- **Đề tài:** ĐT-08 — Information Retrieval & RAG (Hệ thống Hybrid RAG kết hợp Đồ thị Kiến thức chương trình Toán THCS).
- **Repository:** `dt08-team-c-hybrid-retrieval`
- **Thành viên phụ trách roadmap này:** Nguyễn Trọng Hiển Long (BM25 Sparse Retrieval, Reciprocal Rank Fusion, Tích hợp Pipeline & Retriever API).
- **Thành viên phối hợp:** Nguyễn Chí Hoàng Tú (Dense Retrieval, Prerequisite Graph Expansion).
- **Thời điểm lập kế hoạch:** 30/12/2026 (cập nhật cơ chế làm việc song song độc lập: 01/01/2027).
- **Hạn hoàn thành Level 1:** **14/01/2027** (còn 15 ngày từ mốc lập kế hoạch).

---

## Phần 1. Tổng quan mục tiêu

### 1.1. Mục tiêu cuối cùng của phần việc tôi phụ trách

Hoàn thiện phần **BM25 Sparse Retrieval**, **Reciprocal Rank Fusion (RRF)** và làm đầu mối **tích hợp pipeline** vào `src/retriever_api.py` sao cho đến trước hạn **14/01/2027**:

1. BM25 xử lý tốt văn bản Toán THCS tiếng Việt (từ ghép, thuật ngữ Toán học, số, ký hiệu/công thức) và chạy ổn định trong các trường hợp biên.
2. RRF kết hợp chính xác danh sách kết quả từ BM25 và Dense Retrieval, xử lý trùng lặp và giữ nguyên metadata tài liệu.
3. Pipeline đầu-cuối (`Text Processing -> BM25 + Dense -> RRF -> Prerequisite Graph Expansion -> Retriever API`) hoạt động đúng Input/Output Contract trong `docs/api_contract.md`, có đầy đủ unit test, integration test và kết quả đánh giá thực nghiệm trên bộ query/nhãn phù hợp.

### 1.2. Vai trò của BM25, RRF và tích hợp pipeline trong Hybrid Retrieval

- **BM25 Sparse Retrieval (`src/retrieval/bm25_retriever.py`):** Truy hồi dựa trên khớp từ khóa và trọng số TF-IDF/độ dài văn bản. Trong miền Toán THCS, BM25 đặc biệt quan trọng khi truy vấn chứa tên định lý, thuật ngữ chính xác (ví dụ: *định lý Pythagore*, *hằng đẳng thức*, *phương trình bậc nhất*), số liệu hoặc ký hiệu toán học mà Dense Retrieval có thể bị mờ nghĩa.
- **Reciprocal Rank Fusion (`src/retrieval/rrf_fusion.py`):** Hợp nhất danh sách xếp hạng từ BM25 và Dense Retrieval dựa trên thứ hạng (`rank`) thay vì điểm số thô, vì điểm BM25 và cosine similarity có thang đo hoàn toàn khác nhau. RRF giúp tận dụng đồng thời độ chính xác từ khóa của BM25 và khả năng hiểu ngữ nghĩa của Dense Retrieval.
- **Tích hợp pipeline (`src/retriever_api.py`):** Đóng vai trò lớp điều phối thống nhất, kiểm tra hợp đồng đầu vào/đầu ra bằng Pydantic, nối BM25 + Dense + RRF + Prerequisite Graph Expansion thành một điểm gọi duy nhất (`curriculum_rag_retriever`) tuân thủ Input/Output Contract trong `docs/api_contract.md` để sẵn sàng tương thích với Tiểu nhóm D (Tutor Agent) mà không phụ thuộc chi tiết nội bộ.

### 1.3. Phạm vi Level 1 (và giới hạn không mở rộng sang Level 2)

**Trong phạm vi Level 1:**
- Tokenization phù hợp cho tiếng Việt và văn bản Toán THCS trong `src/utils/text_processing.py`.
- Hoàn thiện `BM25Retriever`, `reciprocal_rank_fusion`, và `CurriculumRAGRetriever` / `curriculum_rag_retriever`.
- Đọc/áp dụng tham số cấu hình rõ ràng (từ constructor và/hoặc `configs/retrieval_config.yaml`).
- Đầy đủ unit test (BM25, tokenization, RRF) và integration test (API + pipeline đầu-cuối).
- Đánh giá định lượng bằng `Recall@K`, `MRR@K`, `nDCG@K` qua `evaluation/evaluate_retrieval.py`.

**Ngoài phạm vi Level 1 (không triển khai trong đợt này):**
- Reranking bằng Cross-Encoder hoặc LLM reranker.
- Query rewriting / query expansion bằng LLM.
- Distributed search engine (Elasticsearch, OpenSearch) hoặc tối ưu hiệu năng quy mô lớn ngoài mức cần thiết cho tập dữ liệu Toán THCS.
- Thay đổi kiến trúc sang học máy có giám sát cho fusion (Learning-to-Rank).

### 1.4. Cơ chế làm việc song song và độc lập giữa các tiểu nhóm (Chính thức)

Theo xác nhận chính thức với người chấm, các tiểu nhóm A, B, C, D làm việc **song song và độc lập**, **không có cơ chế bàn giao file dữ liệu hay file triển khai cho nhau**. Đây là phương pháp tổ chức chính thức của dự án, không phải phương án dự phòng khi chậm tiến độ.

> **Tự chủ dữ liệu & triển khai → Kiểm thử độc lập (Unit Test) → Kiểm thử tích hợp kỹ thuật (Adapter/Mock/Fixture) → Tích hợp qua Contract (khi module thật sẵn sàng) → Đánh giá thực nghiệm độc lập.**

Các quy tắc bắt buộc:
1. **Tự chủ dữ liệu:** Mỗi tiểu nhóm tự xây dựng, tự sinh hoặc tìm kiếm corpus, đồ thị, query và nhãn đánh giá (`qrels`) phục vụ triển khai và đánh giá phần việc của mình. **Không giả định Nhóm A cung cấp `knowledge_cards.json` hay Nhóm B cung cấp `vn_math_kg.graphml`.**
2. **Minh bạch nguồn dữ liệu:** Mọi dữ liệu tự xây dựng/tổng hợp (như `data/sample/sample_knowledge_cards.json` hoặc corpus mở rộng của Tiểu nhóm C) phải ghi rõ nguồn, cách tạo, cấu trúc và phạm vi sử dụng; **tuyệt đối không mô tả là dữ liệu chính thức do Nhóm A/B cung cấp**.
3. **Tự chủ triển khai theo ownership:** Long chủ động triển khai, kiểm thử và đánh giá độc lập toàn bộ phần việc sở hữu (Vietnamese Tokenization, BM25, RRF, Retriever API & Adapters) mà **không phụ thuộc việc Hoàng Tú phải bàn giao trước Dense Retriever hay Prerequisite Graph Expansion**.
4. **Phân biệt rõ Dependency kỹ thuật và Không phải dependency bắt buộc:**
   - **Dependency kỹ thuật (bắt buộc tuân thủ):** tương thích interface và schema, tuân thủ API contract (`docs/api_contract.md`), thống nhất semantics của `doc_id`, `skill_id`, chiều cạnh graph (`prerequisite_skill -> target_skill`), và giữ ổn định các hàm/cấu hình dùng chung (`preprocess_query`, `normalize_text`, khóa config trong `configs/retrieval_config.yaml`).
   - **Không phải dependency bắt buộc:** không chờ file dữ liệu từ nhóm khác, không chờ nhóm khác hoàn thành module mới được phát triển/kiểm thử, và không bắt buộc các nhóm dùng chung một corpus.
5. **Phân biệt Mock/Fixture với Đánh giá thực nghiệm:** Mock/fixture được dùng để kiểm thử tích hợp kỹ thuật và thuật toán, nhưng **phải tách bạch hoàn toàn** với đánh giá thực nghiệm trên dữ liệu độc lập (không dùng mock để tuyên bố BM25 hoặc Hybrid đã được đánh giá thực nghiệm).
6. **Tôn trọng ownership và bảo toàn interface dùng chung:** Không tự ý thay đổi module, schema hoặc interface thuộc ownership của Hoàng Tú (`dense_retriever.py`, `prerequisite_expansion.py`) hay interface dùng chung (`ScoredDocument`, `Document`, `preprocess_query`, `normalize_text`, `docs/api_contract.md`).

---

## Phần 2. Đánh giá trạng thái hiện tại

Kết quả kiểm tra thực tế repository cập nhật đến ngày 01/01/2027:
- **Giai đoạn 1 (PR #1 — Interface Alignment):** Đã được Hoàng Tú review, chấp thuận và **merge vào `main`** (`8e0d910`), bổ sung tầng adapter (`src/adapters.py`), bộ dữ liệu mẫu tự xây dựng 24 cards (`data/sample/sample_knowledge_cards.json`), tài liệu đối chiếu (`docs/interface_alignment.md`), đạt **77/77 passed** trên `main`.
- **Giai đoạn 2 (Vietnamese Tokenization — nhánh `feature/phase-2-vietnamese-tokenization`):** Đã hoàn thành benchmark thực nghiệm 3 phương án (Advanced Regex, PyVi 0.1.1, Underthesea 9.6.0) trong `docs/tokenization_benchmark.md`, triển khai Advanced Regex + chuẩn hóa dấu thanh + từ điển thuật ngữ Toán THCS trong `src/utils/text_processing.py` và 50 unit test trong `tests/test_text_processing.py`, nâng tổng bộ test lên **127/127 passed** (Python 3.11.9, pytest 9.2.0, chạy 100% offline).
- **Dữ liệu tự chủ của Tiểu nhóm C:** Hiện đã có bộ dữ liệu mẫu tự xây dựng `data/sample/sample_knowledge_cards.json` (24 cards lớp 6–9); cần tự xây dựng/mở rộng thêm corpus phù hợp (nếu cần), tập query và `qrels` độc lập cho đánh giá BM25.
- `configs/retrieval_config.yaml` đã khai báo tham số mặc định nhưng **chưa được code tự động nạp**.
- Chưa có dữ liệu nhãn (`qrels`) và chưa có kết quả đánh giá chính thức lưu trong `evaluation/results/`.

| Thành phần | Trạng thái hiện tại | Việc còn thiếu | Mức độ ưu tiên |
|---|---|---|---|
| **BM25 Retriever** (`src/retrieval/bm25_retriever.py`) | Đã có bản cơ bản dùng `rank_bm25.BM25Okapi` (`k1=1.5`, `b=0.75`), trả về `List[ScoredDocument]` lọc `score > 0`, kiểm tra `corpus` qua `validate_corpus`. | - Chỉ index trường `content`, bỏ qua `title` (và các trường giàu từ khóa khác như `curriculum_ref`/`summary`).<br>- Chưa cho phép truyền `tokenizer` tùy biến để thử nghiệm/thay thế.<br>- Chưa kiểm tra hợp lệ `k1`, `b` và kiểu `top_k`.<br>- Chưa xử lý/kiểm chứng trường hợp IDF `<= 0` của `BM25Okapi` trên corpus nhỏ hoặc từ xuất hiện phổ biến.<br>- Chưa đánh giá định lượng (`Recall@K`, `MRR@K`, `nDCG@K`) trên corpus Toán THCS tự xây dựng và tập query/`qrels` độc lập. | **P0** |
| **Vietnamese Tokenization** (`src/utils/text_processing.py`) | **Đã hoàn thành Giai đoạn 2:** Đã benchmark thực tế 3 phương án (`docs/tokenization_benchmark.md`), chọn và triển khai Advanced Regex + chuẩn hóa dấu thanh + từ điển Toán THCS (`tokenize`), giữ nguyên `preprocess_query` và `normalize_text`, pass 50/50 unit test (`tests/test_text_processing.py`). | - Không có hạng mục chặn Level 1.<br>- *(Cải thiện tùy chọn)*: Có thể bổ sung thêm thuật ngữ vào `MATH_COMPOUND_TERMS` nếu mở rộng corpus tự xây dựng ở các giai đoạn sau. | **P0 (Done)** |
| **Corpus và Query Processing** (`src/adapters.py`, `src/retrieval/types.py`, `src/utils/text_processing.py`, `src/retriever_api.py`) | Đã có tầng Adapter (`src/adapters.py`), Canonical Internal Schema, bộ dữ liệu mẫu tự xây dựng 24 cards (`data/sample/sample_knowledge_cards.json`), `preprocess_query` kiểm tra chuỗi không rỗng. | - `validate_corpus` trong `types.py` (dùng chung với Hoàng Tú) vẫn ép `str(doc["content"])` khi gọi trực tiếp không qua adapter.<br>- Chưa có chiến lược ghép trường (ví dụ `title + content`) thống nhất cho BM25.<br>- Cần hoàn thiện bộ corpus + query + `qrels` tự xây dựng (ghi rõ nguồn, cách tạo và quy tắc gán nhãn) phục vụ đánh giá độc lập ở Giai đoạn 6. | **P0** |
| **RRF Fusion** (`src/retrieval/rrf_fusion.py`) | Đã cài công thức `1 / (k + rank)` (`k=60`), cộng dồn điểm giữa nhiều danh sách, khử trùng trong cùng một danh sách, giữ metadata từ lần thấy đầu tiên, tie-breaking ổn định bằng `first_seen`. | - Cần kiểm tra logic đánh số `rank` khi có document trùng trong cùng danh sách (hiện tại `enumerate` vẫn tăng `rank` dù phần tử trùng bị `continue`, làm dịch thứ hạng phần tử sau).<br>- Khi document xuất hiện ở nhiều danh sách mà bản đầu tiên thiếu metadata (dict rỗng), `docs.setdefault` không bổ sung metadata từ danh sách sau.<br>- Chưa kiểm thử có kiểm soát tham số `k` và `candidate_k` trên ranked lists độc lập/fixture.<br>- Chưa thống nhất rõ việc có cần trọng số theo nguồn hay giữ RRF chuẩn cho Level 1. | **P0** |
| **BM25 Unit Tests** (`tests/test_bm25.py`) | Đã có 11 test case cơ bản (all passed) trên corpus 3 câu ngắn: ranking cơ bản, thứ tự điểm giảm dần, corpus rỗng, chưa index, query lỗi, `top_k=0`, corpus thiếu trường/trùng id, không khớp. | - Chưa có test cho tiếng Việt có dấu/tổ hợp Unicode (NFD vs NFC), từ ghép Toán học, ký hiệu/công thức qua `BM25Retriever`.<br>- Chưa có test khi index cả `title` + `content`.<br>- Chưa có test cho tham số `k1`, `b` không hợp lệ và corpus nhỏ (1–2 tài liệu) có từ xuất hiện ở mọi tài liệu.<br>- Chưa có test trên bộ corpus Toán THCS tự xây dựng (`data/sample/sample_knowledge_cards.json`). | **P0** |
| **RRF Unit Tests** (`tests/test_rrf.py`) | Đã có 6 test case cơ bản (all passed): công thức + overlap, giữ metadata, tùy chỉnh `k`/`top_k`, input rỗng, trùng lặp trong cùng danh sách, `k=-1`/`top_k=0`. | - Chưa có test kiểm tra tie-breaking khi điểm RRF bằng nhau.<br>- Chưa có test trường hợp 1 danh sách rỗng + 1 danh sách có dữ liệu (ví dụ một retriever không khớp nhưng retriever còn lại có kết quả).<br>- Chưa có test trùng lặp trong cùng danh sách kèm kiểm tra thứ hạng phần tử kế tiếp.<br>- Chưa có test document chỉ xuất hiện ở 1 danh sách với thứ hạng cao vs document xuất hiện ở cả 2 danh sách với thứ hạng trung bình.<br>- Chưa có test hợp nhất từ `>= 3` danh sách và kiểm tra metadata khi một nguồn thiếu metadata. | **P0** |
| **Retriever API Integration** (`src/retriever_api.py`) | Đã có schema Pydantic (`RetrieverRequest`, `RetrieverResponse`), `CurriculumRAGRetriever`, `curriculum_rag_retriever`, nối adapter; 11 test case trong `tests/test_retriever_api.py` + 23 test case trong `tests/test_adapters.py` đều pass. | - Chưa truyền tham số `k1`, `b`, `tokenizer` vào `BM25Retriever`; chưa nạp cấu hình từ `configs/retrieval_config.yaml`.<br>- Chưa hỗ trợ tiêm trực tiếp instance `DenseRetriever` (hoặc index đã nạp sẵn) vào `CurriculumRAGRetriever`.<br>- Trường `mode` (`remediate_step`, `attempt_switch`, `concept_lookup`) mới chỉ được validate theo contract Level 1, chưa thay đổi hành vi truy hồi. | **P0** |
| **End-to-end Pipeline Testing** (`tests/`, `evaluation/`) | Mới có test dùng `Fake` embedder 2 chiều trên 3 cards trong `tests/test_retriever_api.py`. `evaluation/evaluate_retrieval.py` mới có hàm tính Recall/MRR/nDCG, chưa nối với pipeline. | - Chưa có integration test đầy đủ kiểm chứng luồng `Query -> Text Processing -> BM25 + Dense(mock/real) -> RRF -> Graph Expansion(fixture/real) -> API Output` trên dữ liệu Toán THCS tự chuẩn bị.<br>- Chưa có tập query + ground truth (`qrels`) tự xây dựng để đánh giá thực nghiệm BM25 độc lập.<br>- Chưa có script chạy đánh giá tự động sinh báo cáo vào `evaluation/results/`. | **P1** |

---

## Phần 3. Roadmap thực hiện theo giai đoạn

Lịch trình kéo dài 15 ngày (30/12/2026 – 14/01/2027), sắp xếp theo thứ tự phụ thuộc kỹ thuật nội bộ sao cho mọi module của Long đều có thể triển khai, kiểm thử và đánh giá độc lập theo cơ chế làm việc song song.

---

### Giai đoạn 1 — Khóa interface và chuẩn bị dữ liệu độc lập (30/12/2026 – 01/01/2027 — ĐÃ HOÀN THÀNH)

- **Trạng thái:** Đã hoàn thành và merge PR #1 vào `main` (`8e0d910`, 77/77 test pass).
- **Mục tiêu:**
  - Rà soát codebase thực tế, xây dựng Canonical Internal Schema và tầng Adapter (`src/adapters.py`) để cô lập pipeline khỏi khác biệt schema giữa các nguồn dữ liệu.
  - Tự xây dựng bộ dữ liệu mẫu Toán THCS (`data/sample/sample_knowledge_cards.json`, 24 cards lớp 6–9) phục vụ phát triển và kiểm thử độc lập của Tiểu nhóm C (ghi rõ là dữ liệu tự xây dựng, không phải dữ liệu của Nhóm A).

- **Phân loại phạm vi quyết định và phụ thuộc ở Giai đoạn 1 (đã cập nhật theo cơ chế song song):**

| Nhóm công việc | Nội dung cụ thể | Hành động |
|---|---|---|
| **Long tự chủ triển khai** | Audit codebase; thiết kế Canonical Internal Schema; triển khai `src/adapters.py`; xây dựng `data/sample/sample_knowledge_cards.json` và unit test validation. | **Đã hoàn thành & merge vào `main`.** |
| **Dependency kỹ thuật cần thống nhất với Hoàng Tú** | Đồng bộ semantics `doc_id`/`skill_id`, chiều cạnh graph (`prerequisite_skill -> target_skill`), giữ ổn định `preprocess_query`/`normalize_text` và config keys dùng chung, cơ chế inject `DenseRetriever`. | Thống nhất qua interface & PR review; giữ backward compatibility. |
| **Không phải dependency bắt buộc** | Không chờ Nhóm A bàn giao `knowledge_cards.json`, không chờ Nhóm B bàn giao `vn_math_kg.graphml`, không chờ Nhóm D thay đổi hành vi `mode` ở Level 1. | Tiểu nhóm C tự chủ dữ liệu và kiểm thử; `mode` chỉ validate enum theo `docs/api_contract.md`. |

- **Tiêu chí hoàn thành (Definition of Done):**
  - **[Đạt]:** Hoàn thành `docs/interface_alignment.md`, `src/adapters.py`, `data/sample/sample_knowledge_cards.json` và toàn bộ unit test pass 100%; PR #1 đã được Hoàng Tú review và merge vào `main`.

---

### Giai đoạn 2 — Nghiên cứu và triển khai Vietnamese Tokenization (02/01/2027 – 04/01/2027 — ĐÃ HOÀN THÀNH)

- **Trạng thái:** Đã hoàn thành trên nhánh `feature/phase-2-vietnamese-tokenization` (127/127 test pass, 50 unit test mới trong `tests/test_text_processing.py`).
- **Mục tiêu:**
  - Nghiên cứu, benchmark thực nghiệm 3 phương án tokenization tiếng Việt trên bộ câu mẫu Toán THCS và `data/sample/sample_knowledge_cards.json` tự xây dựng.
  - Bảo đảm chạy 100% offline trên Python 3.11 (Windows/Linux), bảo toàn biểu thức/ký hiệu toán học và giữ tương thích tuyệt đối với `preprocess_query` / `normalize_text` của Dense Retrieval.

- **Kết quả thực nghiệm đã chốt (chi tiết tại `docs/tokenization_benchmark.md`):**
  - Đã benchmark thực tế **3 phương án**: **Phương án A (Advanced Regex + chuẩn hóa dấu thanh + từ điển Toán THCS)**, **Phương án B (`pyvi==0.1.1`)**, **Phương án C (`underthesea==9.6.0`)**.
  - **Phương án được chọn:** **Phương án A (Advanced Regex)** — thuần Python stdlib (0 dependency, import `0 ms`), bảo toàn biểu thức/số thập phân/phân số/ký hiệu Unicode/LaTeX, nhất quán NFC/NFD và dấu thanh cũ/mới (`hoà`/`hòa`, `thuỷ`/`thủy`), đạt `Recall@1 = 1.00`, `MRR = 1.00` trên 14 truy vấn mẫu.

- **File đã chỉnh sửa / tạo mới:**
  - Chỉnh sửa: `src/utils/text_processing.py` (chỉ phạm vi `tokenize` và helper riêng cho BM25).
  - Tạo mới: `tests/test_text_processing.py`, `docs/tokenization_benchmark.md`.

- **Tiêu chí hoàn thành (Definition of Done):**
  - **[Đạt]:** Có kết quả benchmark thực nghiệm 3 phương án; `tokenize` triển khai ổn định; `tests/test_text_processing.py` (50/50) và toàn bộ test hiện có (127/127) pass 100% offline; `preprocess_query` và `normalize_text` giữ nguyên tương thích ngược với `DenseRetriever`.
  - **Lưu ý theo cơ chế tự chủ dữ liệu:** Giai đoạn 2 **đã hoàn thành độc lập, không yêu cầu chờ dữ liệu từ Nhóm A**. Việc mở rộng corpus hoặc bổ sung từ điển thuật ngữ về sau chỉ là hoạt động cải thiện chất lượng, không phải điều kiện chặn Level 1.

---

### Giai đoạn 3 — Hoàn thiện BM25 Sparse Retrieval (Dự kiến: 05/01/2027 – 07/01/2027)

- **Mục tiêu:**
  - Triển khai và kiểm thử hoàn chỉnh `src/retrieval/bm25_retriever.py` một cách **hoàn toàn độc lập** trên corpus Toán THCS tự xây dựng mục tiêu **40–60 knowledge cards** (tận dụng 24 cards hiện có trong `data/sample/sample_knowledge_cards.json` và tự xây dựng thêm cards phù hợp chương trình Toán THCS lớp 6–9, ghi rõ nguồn gốc và phương pháp tạo dữ liệu). Kết thúc giai đoạn này phải có `BM25Retriever` sẵn sàng chạy độc lập và sẵn sàng đánh giá thực nghiệm.

- **Công việc cụ thể:**
  1. Mở rộng corpus Toán THCS tự xây dựng lên **40–60 knowledge cards** dựa trên 24 cards hiện có trong `data/sample/sample_knowledge_cards.json`, ghi rõ nguồn gốc, cách tạo và phạm vi sử dụng (dữ liệu tự xây dựng của Tiểu nhóm C).
  2. Thiết kế và kiểm chứng chiến lược index văn bản cho mỗi document: so sánh chỉ index `content` vs kết hợp `title` + `content` (và cân nhắc `summary`/`curriculum_ref` dựa trên kết quả đo thực tế trên corpus 40–60 cards).
  3. Hỗ trợ truyền `tokenizer: Callable[[str], List[str]]` tùy biến vào `BM25Retriever.__init__` (mặc định dùng `tokenize` từ `src/utils/text_processing.py`).
  4. Bổ sung validation tham số: `k1 >= 0`, `0 <= b <= 1`, `top_k` nguyên dương (loại trừ `bool`).
  5. Xử lý đầy đủ các trường hợp biên:
     - Corpus rỗng `[]`, chưa gọi `index()`, query rỗng/toàn khoảng trắng/sai kiểu.
     - Document có văn bản rỗng sau tokenize.
     - Trường hợp IDF `<= 0` của `rank_bm25.BM25Okapi` trên corpus nhỏ (1–2 tài liệu) hoặc từ xuất hiện ở mọi tài liệu: xác định rõ hành vi, tránh lọc mất kết quả hợp lệ một cách âm thầm và kiểm thử đầy đủ.
  6. Bảo toàn nguyên vẹn toàn bộ metadata gốc trong `ScoredDocument(doc_id, score, document)` với `doc_id: str` nhất quán và tie-breaking ổn định.
  7. Mở rộng bộ unit test trong `tests/test_bm25.py` (bao gồm cả test trên corpus Toán THCS tự xây dựng).

- **File cần chỉnh sửa hoặc tạo:**
  - Chỉnh sửa: `src/retrieval/bm25_retriever.py`, `tests/test_bm25.py`.
  - *(Không tự ý sửa `src/retrieval/types.py` khi chưa thống nhất với Hoàng Tú; dùng adapter/normalization hoặc kiểm tra bổ sung trong `BM25Retriever` để giữ tương thích ngược).*

- **Kết quả đầu ra mong đợi:**
  - `BM25Retriever` hoàn chỉnh, chạy độc lập trên corpus Toán THCS tự xây dựng, tận dụng `title` + `content` và Vietnamese tokenizer đã chọn ở Giai đoạn 2.
  - Bộ unit test `tests/test_bm25.py` bao phủ đầy đủ ranking và edge cases.

- **Tiêu chí hoàn thành (Definition of Done):**
  - **[Cấp 1 — Module Implemented & Cấp 2 — Unit Tested]:** Toàn bộ test mới và cũ trong `tests/test_bm25.py` pass 100% offline; không làm hỏng `test_dense.py`, `test_text_processing.py` và `test_retriever_api.py`.

---

### Giai đoạn 4 — Hoàn thiện RRF Fusion (Dự kiến: 08/01/2027 – 09/01/2027)

- **Mục tiêu:**
  - Hoàn thiện `src/retrieval/rrf_fusion.py` **hoàn toàn độc lập**, kiểm thử thuật toán bằng các ranked lists tạo từ retriever độc lập hoặc fixture có kiểm soát — không phụ thuộc việc có sẵn Dense Retriever thật mới triển khai.

- **Công việc cụ thể:**
  1. Đảm bảo tính chính xác của công thức `RRF(d) = Σ_i 1 / (k + rank_i(d))` và validation tham số (`k >= 0`, `top_k > 0`, loại trừ kiểu không hợp lệ như `bool`).
  2. Hoàn thiện xử lý trùng lặp và hợp nhất metadata:
     - **Trùng trong cùng một danh sách:** chỉ tính điểm 1 lần theo lần xuất hiện đầu tiên và dùng bộ đếm `effective_rank` liên tục để không làm dịch hạng các phần tử đứng sau.
     - **Xuất hiện ở nhiều danh sách:** cộng dồn điểm RRF.
     - **Chỉ xuất hiện ở một danh sách:** vẫn giữ trong kết quả với đúng điểm `1 / (k + rank)`.
     - **Hợp nhất metadata:** nếu bản đầu có `document == {}` nhưng danh sách sau có metadata đầy đủ thì ưu tiên giữ bản có metadata không rỗng.
  3. Đảm bảo tie-breaking hoàn toàn xác định (`(-score, first_seen)`) và hỗ trợ hợp nhất từ 1, 2 hoặc `>= 3` danh sách đầu vào.
  4. Mở rộng bộ unit test trong `tests/test_rrf.py` chứng minh công thức RRF, xử lý rank, trùng lặp, hợp nhất metadata và toàn bộ trường hợp biên.
  5. **Phân biệt minh bạch:** Nếu sử dụng kết quả Dense giả lập/fixture để kiểm thử fusion, phải ghi rõ đó là **kiểm thử thuật toán fusion**, **không phải kết quả Hybrid retrieval thực tế**.

- **File cần chỉnh sửa hoặc tạo:**
  - Chỉnh sửa: `src/retrieval/rrf_fusion.py`, `tests/test_rrf.py`.

- **Kết quả đầu ra mong đợi:**
  - Module `rrf_fusion.py` hoàn chỉnh, docstring rõ ràng, pass 100% unit test độc lập.

- **Tiêu chí hoàn thành (Definition of Done):**
  - **[Cấp 1 — Module Implemented & Cấp 2 — Unit Tested]:** Toàn bộ `tests/test_rrf.py` pass 100% offline bằng ranked lists độc lập / fixture có kiểm soát.
  - **[Kiểm thử tương thích thật — khi tích hợp]:** Kiểm chứng tương thích đầu ra giữa `BM25Retriever.search()` và `DenseRetriever.search()` thật tại Giai đoạn 5 Bước C.

---

### Giai đoạn 5 — Tích hợp pipeline theo contract thống nhất (Dự kiến: 10/01/2027 – 11/01/2027)

- **Mục tiêu:**
  - Hoàn thiện `src/retriever_api.py` làm lớp điều phối thống nhất giao tiếp với các module độc lập qua contract (`docs/api_contract.md`, `ScoredDocument`, `src/adapters.py`).
  - Không đặt điều kiện chờ bàn giao file dữ liệu hay code từ nhóm khác mới bắt đầu công việc; đồng thời **tách bạch rõ** giữa kiểm thử tích hợp kỹ thuật bằng mock/fixture (`Mock/Fixture Integrated`) và tích hợp module thật (`Real Integrated`).

- **Công việc cụ thể (3 bước độc lập theo contract):**

  - **Bước A — Tích hợp độc lập (Long chủ động hoàn thành):**
    1. Nối `BM25Retriever` (truyền được `k1`, `b`, `tokenizer`), `reciprocal_rank_fusion` (`rrf_k`, `candidate_k`, `top_k`) và `src/adapters.py` vào `CurriculumRAGRetriever`.
    2. Hỗ trợ nạp cấu hình từ `configs/retrieval_config.yaml` (ví dụ classmethod `from_config` hoặc helper đọc YAML) trong khi giữ tương thích ngược 100% với constructor hiện tại.
    3. Hỗ trợ tùy chọn inject `bm25_retriever` / `dense_retriever` đã khởi tạo (theo contract đã thống nhất với Hoàng Tú) và giữ tương thích với `embedder=...` cũng như chế độ BM25-only.
    4. Bảo đảm Input/Output Contract Pydantic (`RetrieverRequest`, `RetrieverResponse`) hoạt động chính xác cho mọi trường hợp biên (corpus rỗng, không khớp, `include_prerequisites=False`, metadata `None`).

  - **Bước B — Kiểm thử tích hợp kỹ thuật với Adapter & Mock/Fixture (`Mock/Fixture Integrated`):**
    1. Chạy integration test end-to-end trên corpus Toán THCS tự xây dựng (`data/sample/sample_knowledge_cards.json` hoặc corpus mở rộng của Tiểu nhóm C) kết hợp **Dense Retriever mock (`FakeEmbedder` / mock retriever)** và **Graph Expansion fixture** (đồ thị mẫu tự xây dựng 2 tầng có nhánh & chu trình đi qua `adapt_prerequisite_graph`).
    2. Kiểm tra toàn bộ luồng `Query -> Text Processing -> BM25 + Dense(mock) -> RRF -> Graph Expansion(fixture) -> API Output`.
    3. Kiểm tra các tình huống lỗi và biên (Dense không bật, graph `None`, `skill_id` không có trong graph, node thiếu card tương ứng).

  - **Bước C — Tích hợp module thật qua Contract (`Real Integrated`, khi module tương ứng sẵn sàng):**
    1. Kết nối trực tiếp `DenseRetriever` thật và `PrerequisiteGraphExpander` thật của Hoàng Tú vào `CurriculumRAGRetriever` thông qua contract đã thống nhất (trên dữ liệu corpus và graph tự chuẩn bị của Tiểu nhóm C).
    2. Kiểm tra tính khớp của `doc_id`, `skill_id`, metadata, chiều cạnh graph giữa BM25, Dense, RRF và Graph Expansion; chạy lại toàn bộ integration test.

> **Nguyên tắc nghiệm thu bắt buộc:** Không bao giờ đánh đồng `Mock/Fixture Integrated` (Bước B) với `Real Integrated` (Bước C). Báo cáo tích hợp phải ghi rõ trạng thái thực tế của từng bước.

- **File cần chỉnh sửa hoặc tạo:**
  - Chỉnh sửa: `src/retriever_api.py`, `configs/retrieval_config.yaml` (nếu cần đồng bộ khóa), `tests/test_retriever_api.py`.
  - Tạo mới: `tests/test_pipeline_integration.py` (tách rõ nhóm test mock/fixture và nhóm test real integration).

- **Tiêu chí hoàn thành (Definition of Done):**
  - **[Bước A & B — Bắt buộc (P0)]:** Đạt **Cấp 3 (Mock/Fixture Integrated)** — toàn bộ unit test và mock/fixture integration test pass 100% offline; API tuân thủ tuyệt đối `docs/api_contract.md`.
  - **[Bước C — Khi module thật sẵn sàng (P1)]:** Đạt **Cấp 4 (Real Integrated)** — integration test với `DenseRetriever` và `PrerequisiteGraphExpander` thật pass theo contract.

---

### Giai đoạn 6 — Đánh giá thực nghiệm độc lập và hoàn thiện nộp bài (Dự kiến: 12/01/2027 – 14/01/2027)

- **Mục tiêu:**
  - Hoàn thiện hệ thống đánh giá định lượng (`Recall@K`, `MRR@K`, `nDCG@K` tại `K = 1, 3, 5`), thực hiện **đánh giá thực nghiệm độc lập cho BM25 Baseline** trên corpus và bộ query/`qrels` tự chuẩn bị, phân tích lỗi, sửa lỗi ưu tiên cao và hoàn tất tài liệu trước **23:59 ngày 14/01/2027**.

- **Cơ chế dữ liệu và phân chia 4 nhóm đánh giá (minh bạch, không trộn lẫn):**
  1. **BM25 Evaluation (P0 — Long tự chủ chuẩn bị dữ liệu và đánh giá độc lập):**
     - Sử dụng corpus BM25 mục tiêu **40–60 knowledge cards** đã mở rộng ở Giai đoạn 3 (tận dụng 24 cards trong `data/sample/sample_knowledge_cards.json` và tự xây dựng thêm cards Toán THCS) cùng tập **20–30 evaluation queries ban đầu** (có thể mở rộng đến 50 nếu đủ nguồn lực) và nhãn liên quan (`qrels`).
     - Ghi rõ trong tài liệu đánh giá: **nguồn gốc dữ liệu**, **phương pháp tạo dữ liệu**, **quy tắc gán relevance (`qrels`)**, và ghi rõ đây là dữ liệu tự xây dựng/tổng hợp của Tiểu nhóm C (không phải dữ liệu Nhóm A).
     - Đo `Recall@K`, `MRR@K`, `nDCG@K` (`K = 1, 3, 5`); so sánh cấu hình tokenization và chiến lược index `content` vs `title + content`.
     - **Tuyệt đối không sử dụng mock làm bằng chứng evaluation thực nghiệm.**
  2. **Dense Evaluation (Ownership Hoàng Tú):**
     - Hoàng Tú tự chuẩn bị dữ liệu, query/`qrels` và đánh giá độc lập cho `DenseRetriever`.
  3. **Graph Expansion Evaluation (Ownership Hoàng Tú / dữ liệu graph tự xây dựng):**
     - Đánh giá trên đồ thị kiến thức tự xây dựng hoặc tìm kiếm (kiểm tra độ phủ/tính chính xác của `prerequisite_concepts` ở depth 1–2).
  4. **Hybrid Evaluation (P1 — chỉ thực hiện khi có ranked lists thực tế từ các retriever tích hợp):**
     - Chỉ đánh giá BM25 + Dense + RRF (khảo sát `k` và `candidate_k`) khi có ranked lists thực tế từ cả BM25 và Dense thật.
     - Không bắt buộc các nhóm dùng cùng một corpus; tuy nhiên nếu so sánh trực tiếp chỉ số giữa các module thì **phải nêu rõ giới hạn do khác biệt dữ liệu và `qrels`** (hoặc chạy trên cùng một tập corpus + `qrels` chung nếu hai thành viên thống nhất).

- **Công việc cụ thể:**
  1. Chuẩn bị tập **20–30 evaluation queries ban đầu** và `qrels` trên corpus BM25 40–60 cards tự xây dựng, kèm tài liệu mô tả nguồn gốc dữ liệu, phương pháp tạo dữ liệu và quy tắc gán nhãn relevance.
  2. Hoàn thiện script đánh giá nối với `evaluation/evaluate_retrieval.py` tính `Recall@K`, `MRR@K`, `nDCG@K` (`K = 1, 3, 5`) và xuất báo cáo vào `evaluation/results/`.
  3. Thực hiện đánh giá **BM25 Baseline**, phân tích lỗi truy hồi (error analysis) và sửa lỗi ưu tiên cao.
  4. Nếu đã có ranked lists thực tế từ Dense thật của Hoàng Tú, chạy thêm đánh giá **Hybrid Retrieval (RRF)** trên cùng script và nêu rõ phạm vi dữ liệu đánh giá.
  5. Cập nhật `README.md`, `docs/architecture.md`, `docs/api_contract.md` phản ánh trung thực trạng thái thực tế của từng thành phần trước khi nộp bài.

- **File cần chỉnh sửa hoặc tạo:**
  - Chỉnh sửa / tạo mới: `evaluation/evaluate_retrieval.py` (hoặc thêm `evaluation/run_benchmark.py`), tập corpus/query/`qrels` tự xây dựng, báo cáo kết quả thực tế trong `evaluation/results/`.
  - Cập nhật tài liệu: `README.md`, `docs/architecture.md`, `docs/api_contract.md`.

- **Tiêu chí hoàn thành (Definition of Done):**
  - **[P0 — Bắt buộc trước 14/01]:** 100% unit test & mock/fixture integration test pass; có evaluation script hoàn chỉnh, tập corpus + query/`qrels` tự xây dựng (ghi rõ nguồn và cách gán nhãn) và kết quả thực nghiệm thật cho **BM25 Baseline** (đạt **Cấp 5 — Empirically Evaluated**) lưu trong `evaluation/results/`; tài liệu khớp 100% với code.
  - **[P1 — Khi có ranked lists thực tế từ các retriever tích hợp]:** Có thêm báo cáo đánh giá **Hybrid Retrieval (RRF)** (nêu rõ dữ liệu sử dụng và giới hạn so sánh nếu khác corpus/`qrels`).

---

## Phần 4. Thứ tự ưu tiên

Nguyên tắc sắp xếp: **không bao giờ để P1 hoặc P2 làm chậm P0**. Hoàn thành trọn vẹn P0 đảm bảo phần việc cốt lõi của Long đạt chuẩn Level 1 trước hạn **23:59 ngày 14/01/2027**, hoàn toàn độc lập theo cơ chế làm việc song song.

### P0 — Bắt buộc hoàn thành trước 14/01/2027 (Long tự chủ 100%)

1. **Vietnamese Tokenization (`src/utils/text_processing.py` — Đã xong Giai đoạn 2):** Nghiên cứu, benchmark 3 phương án và triển khai Advanced Regex + từ điển Toán THCS (bảo toàn ký hiệu/công thức toán, không phá vỡ `preprocess_query`/`normalize_text`), kèm `tests/test_text_processing.py` và `docs/tokenization_benchmark.md`.
2. **BM25 Sparse Retrieval (`src/retrieval/bm25_retriever.py`):** Index `title` + `content`, hỗ trợ custom tokenizer, validation tham số, xử lý đầy đủ edge cases (kể cả IDF đặc biệt), bảo toàn metadata, kèm `tests/test_bm25.py`.
3. **Reciprocal Rank Fusion (`src/retrieval/rrf_fusion.py`):** Đúng công thức, xử lý duplicate trong cùng danh sách và giữa các danh sách, hợp nhất metadata, tie-breaking ổn định, kèm `tests/test_rrf.py`.
4. **Retriever API, Adapters & Pydantic Contract (`src/retriever_api.py`, `src/adapters.py`):** Nạp cấu hình `configs/retrieval_config.yaml`, chuẩn hoá dữ liệu qua adapter, tuân thủ 100% Input/Output Contract trong `docs/api_contract.md`.
5. **Integration test kỹ thuật với adapter/mock/fixture (`tests/test_pipeline_integration.py`):** Kiểm chứng toàn bộ luồng đầu-cuối trên corpus Toán THCS tự xây dựng với Dense mock và Graph fixture.
6. **Evaluation script & đánh giá thực nghiệm độc lập cho BM25 (`evaluation/`):** Tự chuẩn bị corpus + tập 20–50 query/`qrels` (ghi rõ nguồn và cách gán nhãn), tính `Recall@K`, `MRR@K`, `nDCG@K` (`K = 1, 3, 5`) và lưu báo cáo thực tế cho **BM25 Baseline** vào `evaluation/results/`.
7. **Tài liệu kỹ thuật & hướng dẫn chạy (`README.md`, `docs/`):** Đồng bộ tài liệu với triển khai thực tế, ghi rõ cơ chế dữ liệu tự xây dựng, cách chạy offline và trạng thái từng thành phần theo 5 cấp độ hoàn thành.

### P1 — Tích hợp & đánh giá mở rộng khi module thật tương thích contract đã sẵn sàng

1. **Tích hợp `DenseRetriever` thật** của Hoàng Tú vào `CurriculumRAGRetriever` qua contract thống nhất (thay thế mock).
2. **Tích hợp `PrerequisiteGraphExpander` thật** của Hoàng Tú vào pipeline qua contract thống nhất (trên dữ liệu graph tự chuẩn bị).
3. **Đánh giá Hybrid Retrieval thực tế** khi có ranked lists thực tế từ cả BM25 và Dense thật (nêu rõ dữ liệu và giới hạn so sánh nếu có).
4. **Kiểm tra tương thích API `curriculum_rag_retriever`** theo `docs/api_contract.md` (bao gồm xác nhận lại yêu cầu `mode` nếu có cập nhật contract từ Tiểu nhóm D).

### P2 — Ngoài phạm vi Level 1 (Dành cho Level 2, KHÔNG triển khai trong đợt này)

1. Cross-Encoder Reranking.
2. LLM Reranking.
3. Query rewriting / query expansion bằng LLM.
4. Learning-to-Rank cho fusion.
5. Tối ưu hiệu năng quy mô lớn (distributed search, ANN quy mô lớn).
6. Các nghiên cứu chuyên sâu mở rộng cho Level 2.

---

## Phần 5. Kế hoạch kiểm thử

Mọi test phải chạy được hoàn toàn offline qua `pytest` (không phụ thuộc internet hay tải model lớn).

| Nhóm kiểm thử | Nội dung (Test cases cụ thể) | File test dự kiến | Tiêu chí đạt |
|---|---|---|---|
| **1. Tokenization** | - Chuẩn hóa Unicode NFC vs NFD (cùng từ tiếng Việt khác mã tổ hợp phải ra cùng token).<br>- Chuẩn hóa khoảng trắng thừa, tab, xuống dòng.<br>- Tách từ ghép tiếng Việt Toán THCS (*phương trình bậc nhất*, *tam giác vuông*, *hằng đẳng thức*).<br>- Bảo toàn ký hiệu và biểu thức toán học: `ax + b = 0`, `(a+b)^2`, `2x - 3 = 5`, `√2`, `π`, `≤`, `≥`, số thập phân `3,5` và `3.5`, phân số `1/2`.<br>- Xử lý chuỗi rỗng, chỉ có khoảng trắng, chữ hoa/thường (`lowercase=True/False`). | `tests/test_text_processing.py` | 100% test case pass; không làm mất ký hiệu toán học cốt lõi; đầu ra ổn định giữa các lần chạy. |
| **2. BM25 ranking** | - Query khớp chính xác thuật ngữ xếp hạng cao hơn tài liệu chỉ khớp một phần.<br>- Tài liệu khớp ở `title` + `content` được truy hồi đúng khi query trùng tiêu đề.<br>- Query chứa biểu thức/ký hiệu toán học (ví dụ `(a+b)^2` hoặc `ax + b = 0`) truy hồi đúng card chứa công thức đó.<br>- Danh sách trả về sắp xếp giảm dần theo `score`, giới hạn đúng `top_k`, giữ nguyên toàn bộ metadata (`title`, `skill_id`, `curriculum_ref`).<br>- Thử nghiệm tiêm custom `tokenizer` hoạt động đúng. | `tests/test_bm25.py` | Tài liệu liên quan đứng top-1 trên các case chuẩn; thứ tự điểm giảm dần nghiêm ngặt hoặc ổn định khi hòa điểm; metadata không bị biến đổi. |
| **3. BM25 edge cases** | - Corpus rỗng `[]` -> `search()` trả về `[]`.<br>- Gọi `search()` trước khi gọi `index()` -> trả về `[]`.<br>- Query rỗng `""`, toàn khoảng trắng `"   "`, `None`, số `123` -> raise `ValueError`.<br>- `top_k <= 0` hoặc kiểu sai -> raise `ValueError`.<br>- Tham số `k1 < 0` hoặc `b < 0` / `b > 1` -> raise `ValueError`.<br>- Corpus thiếu `id` hoặc `content`, `content=None`, hoặc trùng `id` -> raise `ValueError`.<br>- Document có `content` rỗng/toàn khoảng trắng không làm crash khi index.<br>- Corpus rất nhỏ (1–2 document) có từ xuất hiện ở mọi document: kiểm chứng hành vi không crash và kết quả nhất quán.<br>- Query không khớp từ nào trong corpus -> trả về `[]`. | `tests/test_bm25.py` | Không có exception ngoài dự kiến; mọi input sai raise đúng `ValueError`; không trả về điểm `NaN` hay `inf`. |
| **4. RRF score calculation** | - Kiểm chứng công thức chính xác với 2 danh sách: `1/(k+1)`, `1/(k+2)` và tổng `1/(k+r1) + 1/(k+r2)` cho document trùng.<br>- Kiểm chứng với `k = 60`, `k = 1`, `k = 0`.<br>- Kiểm chứng điểm gốc (`score`) từ BM25/Dense không làm lệch điểm RRF (RRF chỉ phụ thuộc `rank`).<br>- Kiểm chứng `k < 0` hoặc `top_k <= 0` raise `ValueError`. | `tests/test_rrf.py` | Sai số số thực nằm trong `pytest.approx`; mọi tham số không hợp lệ bị chặn bằng `ValueError`. |
| **5. RRF duplicate handling** | - Document xuất hiện ở cả 2 danh sách (overlap) được gộp thành 1 kết quả duy nhất và cộng điểm.<br>- Document chỉ xuất hiện ở danh sách 1 hoặc chỉ ở danh sách 2 vẫn xuất hiện trong kết quả cuối với đúng điểm `1/(k+rank)`.<br>- Document bị lặp nhiều lần trong **cùng một danh sách** chỉ được tính điểm 1 lần (và kiểm tra rõ thứ hạng của phần tử đứng sau).<br>- Khi document xuất hiện ở 2 danh sách mà danh sách 1 có `document={}` còn danh sách 2 có metadata đầy đủ -> giữ được metadata đầy đủ. | `tests/test_rrf.py` | Không bao giờ có `doc_id` trùng lặp trong output; không mất metadata khi một nguồn thiếu trường. |
| **6. RRF ranking** | - Document đứng top ở cả 2 danh sách xếp trên document chỉ đứng top ở 1 danh sách.<br>- Kiểm tra cắt đúng `top_k` khi tổng số document lớn hơn `top_k`, và trả đủ khi nhỏ hơn `top_k`.<br>- Kiểm tra tie-breaking xác định (deterministic) khi 2 document có điểm RRF bằng nhau.<br>- Input rỗng `[]`, `[[], []]`, hoặc 1 danh sách rỗng + 1 danh sách có dữ liệu.<br>- Hợp nhất từ 3 danh sách trở lên hoạt động đúng. | `tests/test_rrf.py` | Thứ tự xếp hạng hoàn toàn xác định giữa các lần chạy; độ dài output `<= top_k`. |
| **7. Retriever API integration** | - Đúng Input/Output Contract (`retrieved_chunks`, `prerequisite_concepts`, đủ trường và đúng kiểu dữ liệu theo Pydantic `RetrieverResponse`).<br>- `include_prerequisites=False` -> `prerequisite_concepts == []`; `include_prerequisites=True` với `graph=None` -> `[]`.<br>- Chấp nhận đủ 3 giá trị `mode`; từ chối `mode` sai, `query` rỗng/`None`, thiếu `skill_id` bằng `ValidationError`.<br>- Hoạt động đúng ở chế độ BM25-only (`embedder=None`) và Hybrid (`embedder=FakeEmbedder`).<br>- Nạp cấu hình từ `configs/retrieval_config.yaml` (khi triển khai).<br>- `load_knowledge_cards` xử lý đúng file JSON hợp lệ và báo lỗi file sai định dạng. | `tests/test_retriever_api.py` | 100% tuân thủ `docs/api_contract.md`; mọi lỗi hợp đồng đều raise `ValidationError` hoặc `ValueError` rõ ràng. |
| **8. End-to-end pipeline** | - Chạy toàn bộ luồng `Query -> Text Processing -> BM25 + Dense (giả lập/thật) -> RRF -> Graph Expansion -> API Output` trên tập dữ liệu mẫu Toán THCS (~15–30 cards + đồ thị tiên quyết 2 tầng có nhánh và chu trình).<br>- Kiểm chứng trường hợp BM25 và Dense trả về thứ tự khác nhau -> RRF đưa document phù hợp chung lên đầu.<br>- Kiểm chứng `prerequisite_concepts` trả đúng kỹ năng tiên quyết 1–2 bước, không trùng lặp, không chứa chính `skill_id`.<br>- Kiểm chứng trường hợp `skill_id` không có trong đồ thị nhưng vẫn trả về `retrieved_chunks` bình thường. | `tests/test_pipeline_integration.py` (hoặc bổ sung vào `tests/test_retriever_api.py`) | Pipeline chạy trọn vẹn không lỗi trên dữ liệu mẫu đại diện; kết quả đúng cả phần `retrieved_chunks` lẫn `prerequisite_concepts`. |

---

## Phần 6. Rủi ro và cách xử lý

| STT | Rủi ro | Mức độ ảnh hưởng | Cách giảm thiểu cụ thể |
|---|---|---|---|
| 1 | **Tokenization tiếng Việt làm hỏng thuật ngữ hoặc công thức Toán học** (ví dụ tách sai `ax + b = 0`, mất dấu `^`, `√`, hoặc ghép sai từ chuyên ngành). | Cao | Tách riêng bước bảo toàn ký hiệu/công thức trước hoặc kết hợp luật regex chuyên biệt cho Toán; lập bộ test case đại diện gồm đủ công thức, ký hiệu, từ ghép Toán THCS và so sánh thực nghiệm nhiều phương án trước khi chốt. |
| 2 | **Corpus giữa các nguồn tự chuẩn bị không thống nhất schema** (`chunk_id` vs `id`, thiếu `title`/`summary`, hoặc công thức dùng LaTeX thay vì Unicode). | Cao | Áp dụng tầng Adapter (`src/adapters.py`) chuẩn hoá về Canonical Internal Schema trước khi đưa vào BM25/Dense/API; không giả định cứng các trường tùy chọn; ghi rõ cấu trúc và nguồn dữ liệu tự xây dựng. |
| 3 | **Output giữa BM25 và Dense Retrieval không tương thích** (khác kiểu trả về, chưa sắp xếp giảm dần, hoặc thiếu metadata). | Trung bình | Khóa chặt kiểu dữ liệu dùng chung `ScoredDocument` trong `src/retrieval/types.py`; thống nhất hợp đồng đầu ra với Hoàng Tú và kiểm chứng bằng integration test theo contract. |
| 4 | **Document ID không nhất quán gây lỗi khi RRF fusion** (ví dụ một bên dùng `chunk_id`, bên kia dùng chỉ số mảng hoặc khác kiểu `int` vs `str`). | Cao | Ép kiểu `str` thống nhất cho `doc_id` ngay tại `src/adapters.py`, `validate_corpus` và `CurriculumRAGRetriever`; cả BM25 và Dense đều làm việc trên cùng quy ước `doc_id` khi tích hợp. |
| 5 | **Lệch nhịp phát triển song song giữa BM25 và Dense Retrieval** (một module hoàn thiện trước hoặc thay đổi chi tiết cài đặt nội bộ). | Cao | Thiết kế `CurriculumRAGRetriever` và integration test tách biệt qua contract (`Embedder`, `DenseRetriever`, `ScoredDocument`), hỗ trợ `FakeEmbedder` và chế độ BM25-only để kiểm thử độc lập, và nối module thật qua contract khi cả hai sẵn sàng. |
| 6 | **Thiếu tập corpus, query và ground truth (`qrels`) để đánh giá BM25** khi gần hạn 14/01/2027. | Trung bình | Chủ động tự xây dựng sớm bộ corpus Toán THCS + ~20–50 query và `qrels` độc lập cho BM25 (ghi rõ nguồn dữ liệu và quy tắc gán nhãn), không chờ nhóm khác cung cấp. |
| 7 | **Phụ thuộc thư viện tokenization nặng hoặc khó cài đặt trên Windows/Python 3.11** (lỗi biên dịch C/C++, tải model lớn, xung đột package). | Trung bình | **Đã giải quyết ở Giai đoạn 2:** Benchmark thực tế cho thấy `pyvi` và `underthesea` nặng/khởi động chậm/làm hỏng biểu thức toán; đã chọn phương án Advanced Regex thuần Python (0 dependency, chạy 100% offline). |
| 8 | **Lỗi điểm IDF `<= 0` của `rank_bm25.BM25Okapi` trên corpus nhỏ** làm lọc mất kết quả hợp lệ do điều kiện `if scores[i] > 0`. | Trung bình | Viết test case riêng cho corpus 1–3 tài liệu và từ khóa phổ biến ở Giai đoạn 3; kiểm chứng hành vi của `BM25Okapi` và xử lý rõ ràng (ví dụ kiểm tra điều kiện lọc hoặc cơ chế fallback phù hợp). |
| 9 | **Tiến độ gấp (15 ngày đến 14/01/2027) dễ bị phân tán vào tính năng ngoài phạm vi Level 1.** | Cao | Bám sát phân loại P0 -> P1 -> P2; hoàn thành xong toàn bộ P0 trước ngày 11/01/2027, dành 3 ngày cuối (12–14/01/2027) cho đánh giá, sửa lỗi và hoàn thiện nộp bài. |

---

## Phần 7. Definition of Done và Checklist hoàn thành Level 1

Để theo dõi minh bạch tiến độ và **không đánh đồng mock test với real integration test hay đánh giá thực nghiệm**, mọi hạng mục Level 1 được đánh giá theo **5 cấp độ trạng thái độc lập**:

| Cấp độ hoàn thành | Ý nghĩa và phạm vi chứng minh |
|---|---|
| **1. Module Implemented** | Chứng minh mã nguồn của module đã được triển khai đầy đủ theo thiết kế và contract (kèm adapter/validation cần thiết). |
| **2. Unit Tested** | Chứng minh logic, công thức và các trường hợp biên của module hoạt động đúng qua unit test tự động, pass 100% offline. |
| **3. Mock/Fixture Integrated** | Chứng minh luồng tích hợp kỹ thuật end-to-end qua `CurriculumRAGRetriever` và `src/adapters.py` tuân thủ contract với corpus tự chuẩn bị, Dense mock và Graph fixture (**không** thay thế cho đánh giá chất lượng Hybrid thực tế). |
| **4. Real Integrated** | Chứng minh các module thật (BM25, RRF, `DenseRetriever`, `PrerequisiteGraphExpander`) kết nối trực tiếp và tương thích contract (cùng semantics `doc_id`, `skill_id`, chiều cạnh graph, metadata) trên dữ liệu độc lập tự chuẩn bị. |
| **5. Empirically Evaluated** | Chứng minh hiệu quả truy hồi bằng số liệu thực nghiệm định lượng (`Recall@K`, `MRR@K`, `nDCG@K` tại `K = 1, 3, 5`) trên bộ corpus, query và `qrels` độc lập (không dùng mock), kèm nguồn dữ liệu/quy tắc gán nhãn và báo cáo lưu trong `evaluation/results/`. |

**Tiêu chí bắt buộc Level 1 cho phần việc cốt lõi của Long (trước 23:59 ngày 14/01/2027, hoàn toàn tự chủ theo cơ chế song song):**
- Vietnamese Tokenization, BM25 và RRF đạt tối thiểu **Cấp 1 + Cấp 2**.
- Retriever API (`src/retriever_api.py`, `src/adapters.py`) và Pydantic Input/Output Contract đạt tối thiểu **Cấp 1 + Cấp 2 + Cấp 3**.
- Đánh giá thực nghiệm độc lập cho **BM25 Baseline** đạt **Cấp 5** (trên corpus + 20–50 query/`qrels` tự chuẩn bị, ghi rõ nguồn và cách gán nhãn; không dùng mock làm bằng chứng thực nghiệm).
- Tài liệu kỹ thuật và hướng dẫn chạy được cập nhật đúng thực tế.
- **Cấp 4** và đánh giá **Hybrid Retrieval (RRF)** thực hiện khi các module thật tương ứng đã sẵn sàng và tương thích contract (P1).

*(Trạng thái cập nhật ngày 01/01/2027: Giai đoạn 1 PR #1 đã merge vào `main` — 77/77 passed; Giai đoạn 2 Vietnamese Tokenization đã hoàn thành trên nhánh `feature/phase-2-vietnamese-tokenization` — 127/127 passed).*

### 1. BM25
- [ ] Xác định chiến lược index trường văn bản (`content` vs `title + content`) dựa trên thử nghiệm trên corpus tự xây dựng.
- [ ] Cho phép truyền `tokenizer` tùy biến vào `BM25Retriever.__init__`.
- [ ] Bổ sung validation cho `k1`, `b` và kiểu `top_k`.
- [ ] Kiểm tra và xử lý trường hợp biên IDF `<= 0` trên corpus nhỏ / từ xuất hiện phổ biến.
- [ ] Đảm bảo `BM25Retriever.search()` trả về `List[ScoredDocument]` chuẩn hóa, thứ tự giảm dần, tie-breaking ổn định, giữ nguyên metadata.

### 2. Tokenization và xử lý dữ liệu
- [x] Phân tích đặc thù văn bản Toán THCS tiếng Việt (từ ghép, số, ký hiệu, công thức, LaTeX, Unicode).
- [x] Thử nghiệm và so sánh thực nghiệm 3 phương án tokenization (Advanced Regex, `pyvi==0.1.1`, `underthesea==9.6.0`) tại `docs/tokenization_benchmark.md`.
- [x] Chốt và triển khai phương án Advanced Regex + chuẩn hóa dấu thanh + từ điển Toán THCS trong `src/utils/text_processing.py` (giữ nguyên `preprocess_query` và `normalize_text`).
- [x] Chuẩn bị bộ dữ liệu mẫu Toán THCS tự xây dựng (`data/sample/sample_knowledge_cards.json`, 24 cards) và tầng Adapter (`src/adapters.py`).
- [ ] Rà soát `validate_corpus` trong `src/retrieval/types.py` (phối hợp Hoàng Tú) cho các trường hợp `content` rỗng/`None`.
- [ ] Tự xây dựng mở rộng corpus BM25 lên 40–60 knowledge cards (tận dụng 24 cards trong `data/sample/sample_knowledge_cards.json`) kèm ghi rõ nguồn gốc, phương pháp tạo và cấu trúc dữ liệu.

### 3. RRF
- [ ] Rà soát và xử lý dứt điểm hành vi đánh `rank` khi có document trùng trong cùng một danh sách.
- [ ] Cải thiện giữ metadata khi document xuất hiện ở nhiều danh sách (ưu tiên bản có metadata đầy đủ).
- [ ] Đảm bảo xử lý đúng document chỉ xuất hiện ở một danh sách và tie-breaking xác định.
- [ ] Kiểm thử có kiểm soát tham số `k` của RRF và `candidate_k` trên ranked lists độc lập / fixture (và trên ranked lists thật khi tích hợp Hybrid).

### 4. Unit tests
- [x] Tạo `tests/test_text_processing.py` (50/50 passed offline) kiểm thử Unicode NFC/NFD, dấu thanh, từ ghép Toán THCS, biểu thức đại số, LaTeX và backward compatibility.
- [ ] Mở rộng `tests/test_bm25.py` cho ranking Toán THCS, `title + content`, custom tokenizer và đầy đủ edge cases.
- [ ] Mở rộng `tests/test_rrf.py` cho công thức RRF, xử lý rank, tie-breaking, 1 danh sách rỗng, trùng lặp trong cùng danh sách, metadata merging và `>= 3` danh sách.
- [ ] Chạy `pytest` đảm bảo toàn bộ unit test pass 100% không cần internet.

### 5. Tích hợp API
- [ ] Thống nhất interface `CurriculumRAGRetriever` với Hoàng Tú (truyền `DenseRetriever` / index đã nạp, tham số BM25/RRF).
- [ ] Cập nhật `src/retriever_api.py` hỗ trợ cấu hình tham số BM25/RRF và nạp từ `configs/retrieval_config.yaml`.
- [ ] Kiểm tra tương thích với `PrerequisiteGraphExpander` (depth 1–2, `max_prerequisites`, skill không tồn tại).
- [ ] Đảm bảo tuân thủ hợp đồng trường `mode` theo `docs/api_contract.md` (Level 1 validate enum).
- [ ] Kiểm chứng `load_knowledge_cards` và `src/adapters.py` trên corpus tự chuẩn bị và các trường hợp biên schema.

### 6. Integration tests
- [ ] Viết integration test kỹ thuật end-to-end (`BM25 + Dense(mock) + RRF + Graph(fixture) -> API Output`) trên corpus Toán THCS tự chuẩn bị (`Mock/Fixture Integrated`).
- [ ] Kiểm thử chế độ BM25-only và chế độ Hybrid.
- [ ] Phối hợp Hoàng Tú chạy integration test với `DenseRetriever` và `PrerequisiteGraphExpander` thật khi các module tương ứng sẵn sàng (`Real Integrated`).

### 7. Đánh giá
- [ ] Tự chuẩn bị tập 20–30 evaluation queries ban đầu và nhãn liên quan (`qrels`) trên corpus 40–60 cards; ghi rõ nguồn gốc dữ liệu và phương pháp gán relevance (không dùng mock làm bằng chứng thực nghiệm).
- [ ] Nối pipeline vào `evaluation/evaluate_retrieval.py` để tính `Recall@K`, `MRR@K`, `nDCG@K` tại `K = 1, 3, 5`.
- [ ] Đánh giá thực nghiệm độc lập cho **BM25 Baseline** (so sánh tokenization / `title + content`, không dùng mock).
- [ ] Đánh giá **Hybrid Retrieval (RRF)** chỉ khi có ranked lists thực tế từ cả BM25 và Dense thật (nêu rõ dữ liệu và giới hạn so sánh nếu khác corpus/`qrels`).
- [ ] Thực hiện phân tích lỗi truy hồi và khắc phục các lỗi quan trọng.
- [ ] Lưu báo cáo đánh giá thực tế vào `evaluation/results/`.

### 8. Tài liệu và hoàn thiện nộp bài Level 1
- [ ] Cập nhật `README.md` (trạng thái thực tế theo 5 cấp độ, nguồn dữ liệu tự chuẩn bị, hướng dẫn cài đặt và chạy test/đánh giá offline).
- [ ] Cập nhật `docs/architecture.md` và `docs/api_contract.md` khớp với triển khai cuối cùng.
- [ ] Chạy lại toàn bộ `pytest` lần cuối sau mọi chỉnh sửa.
- [ ] Rà soát toàn bộ phạm vi Level 1, kết quả kiểm thử và bằng chứng thực nghiệm cùng Hoàng Tú trước **14/01/2027**.

---

## Phần 8. Kế hoạch phối hợp với Hoàng Tú (Theo cơ chế làm việc song song)

Roadmap này quản lý phần việc của Nguyễn Trọng Hiển Long và các **dependency kỹ thuật** cần thống nhất với Nguyễn Chí Hoàng Tú. Hai thành viên làm việc **song song, tự chủ về dữ liệu và đánh giá độc lập**, không phụ thuộc bàn giao file hay code mới có thể tiếp tục công việc.

### 8.1. Phân tách quyền sở hữu (Ownership)

- **Phần việc Long sở hữu:**
  - `src/utils/text_processing.py` (phần Vietnamese Tokenization `tokenize` và helper BM25).
  - `src/retrieval/bm25_retriever.py` (BM25 Sparse Retrieval).
  - `src/retrieval/rrf_fusion.py` (Reciprocal Rank Fusion).
  - `src/retriever_api.py` và `src/adapters.py` (Retriever API, adapters và tích hợp pipeline theo contract).
  - Unit tests & integration tests thuộc phạm vi của Long (`tests/test_text_processing.py`, `tests/test_bm25.py`, `tests/test_rrf.py`, `tests/test_adapters.py`, `tests/test_retriever_api.py`, `tests/test_pipeline_integration.py`) và đánh giá thực nghiệm độc lập cho BM25.
- **Phần việc Hoàng Tú sở hữu:**
  - `src/retrieval/dense_retriever.py` (Dense Retrieval, lựa chọn embedding model, lưu/nạp vector index, tự chuẩn bị dữ liệu và đánh giá độc lập cho Dense).
  - `src/graph/prerequisite_expansion.py` (Prerequisite Graph Expansion, tự xây dựng/tìm kiếm dữ liệu graph phục vụ kiểm thử và đánh giá độc lập).
  - Unit test cho Dense Retrieval và Graph Expansion (`tests/test_dense.py`, `tests/test_graph_expansion.py`).
- **Phần việc phối hợp chung (qua contract):**
  - Thống nhất Input/Output Contract (`docs/api_contract.md`), schema dữ liệu dùng chung (`src/retrieval/types.py`), và hàm/config dùng chung (`preprocess_query`, `normalize_text`, `configs/retrieval_config.yaml`).
  - Kiểm chứng tương thích tích hợp (`Real Integrated`) và đánh giá Hybrid khi các module thật sẵn sàng.

### 8.2. Dependency kỹ thuật cần thống nhất vs. Không phải dependency bắt buộc

**Dependency kỹ thuật (bắt buộc tương thích):**
1. **Kiểu dữ liệu `Document` và `ScoredDocument` (`src/retrieval/types.py`):**
   - Khóa bắt buộc (`id`/`chunk_id`, `content`), kiểu `doc_id: str`, quy tắc giữ nguyên metadata (`title`, `skill_id`, `curriculum_ref`, `summary`).
2. **Hợp đồng `DenseRetriever` -> `CurriculumRAGRetriever`:**
   - Cách `CurriculumRAGRetriever` nhận `DenseRetriever` (qua `embedder` hoặc inject trực tiếp đối tượng `dense_retriever`).
   - `DenseRetriever.search(query, top_k)` trả về `List[ScoredDocument]` đã sắp xếp giảm dần với cùng semantics `doc_id` như BM25.
3. **Hợp đồng `PrerequisiteGraphExpander` -> `CurriculumRAGRetriever`:**
   - Đầu vào/đầu ra của `get_prerequisites(skill_id, depth, max_nodes)` và `get_node_attr(skill_id, attr, default)`.
   - Quy ước semantics của `skill_id` và chiều cạnh đồ thị tiên quyết (`prerequisite_skill -> target_skill`).
4. **Hàm tiền xử lý và cấu hình dùng chung (`src/utils/text_processing.py`, `configs/retrieval_config.yaml`):**
   - Giữ ổn định chữ ký và hành vi của `preprocess_query` và `normalize_text` mà `DenseRetriever` đang sử dụng.
   - Giữ nhất quán các khóa cấu hình dùng chung trong `configs/retrieval_config.yaml`.

**Không phải dependency bắt buộc:**
- Không chờ file dữ liệu (`knowledge_cards.json`, `vn_math_kg.graphml`) từ bất kỳ nhóm nào.
- Không chờ thành viên hoặc nhóm khác hoàn thành module mới bắt đầu phát triển, kiểm thử hoặc đánh giá module của mình.
- Không bắt buộc các nhóm dùng chung một corpus (nếu so sánh trực tiếp giữa các module trên dữ liệu khác nhau thì ghi rõ giới hạn so sánh).

### 8.3. Các mốc đồng bộ kỹ thuật và kiểm thử tích hợp

| Mốc thời gian dự kiến | Mục tiêu phối hợp |
|---|---|
| **Mốc 1 (30/12 – 01/01 — Đã hoàn thành):** Khóa interface & adapter | Đã chốt đề xuất Canonical Schema, `src/adapters.py`, `data/sample/sample_knowledge_cards.json` và merge PR #1 vào `main`. |
| **Mốc 2 (07/01 – 08/01):** Đối chiếu contract Retriever | Kiểm tra thống nhất semantics `doc_id` và `ScoredDocument` giữa BM25 và Dense; xác nhận khả năng kết hợp qua `reciprocal_rank_fusion`. |
| **Mốc 3 (10/01 – 11/01):** Tích hợp pipeline theo contract | Hoàn tất `Mock/Fixture Integrated` (Long chủ động) và kết nối `Real Integrated` với `DenseRetriever` + `PrerequisiteGraphExpander` thật khi tương thích contract. |
| **Mốc 4 (12/01 – 13/01):** Đánh giá độc lập & phân tích lỗi | Long hoàn thành đánh giá thực nghiệm độc lập **BM25 Baseline** (`Recall@K`, `MRR@K`, `nDCG@K`); chạy thêm **Hybrid Evaluation** nếu đã có ranked lists thực tế từ cả BM25 và Dense thật. |
| **Mốc 5 (14/01):** Hoàn thiện nộp bài Level 1 | Chạy lại toàn bộ `pytest`, rà soát tài liệu, báo cáo trạng thái theo 5 cấp độ và tổng hợp kết quả đánh giá trước hạn **14/01/2027**. |

### 8.4. Những quyết định kỹ thuật KHÔNG tự ý thay đổi nếu chưa thống nhất với Hoàng Tú

- Không tự ý đổi tên trường, kiểu dữ liệu hoặc hành vi của `ScoredDocument` và `validate_corpus` trong `src/retrieval/types.py`.
- Không tự ý thay đổi chữ ký hoặc hành vi chuẩn hóa của `preprocess_query` / `normalize_text` trong `src/utils/text_processing.py` (ảnh hưởng trực tiếp đến `DenseRetriever`).
- Không tự ý thay đổi Input/Output Contract trong `src/retriever_api.py` và `docs/api_contract.md`.
- Không tự ý thay đổi cấu trúc khóa của `configs/retrieval_config.yaml` ở phần `dense` và `graph_expansion`.
- Không tự ý thêm thư viện nặng hoặc thư viện có nguy cơ xung đột với `sentence-transformers` / PyTorch vào `requirements.txt` mà chưa kiểm tra tương thích với môi trường của Hoàng Tú.
- Không tự ý đổi quy ước `chunk_id` / `skill_id` hoặc chiều cạnh đồ thị tiên quyết (`prerequisite_skill -> target_skill`).
