# Báo cáo Kiểm định Chất lượng Corpus BM25 và Tương thích Tokenizer (Giai đoạn 3)

- **Corpus:** `data/bm25_corpus/vn_math_bm25_corpus.json`
- **Truy vấn & Qrels sơ bộ (tách biệt):** `data/bm25_corpus/bm25_queries_qrels.json`
- **Script kiểm định:** `scripts/validate_bm25_corpus.py`
- **Phạm vi sử dụng:** Corpus kiểm thử & đánh giá độc lập cho BM25 của Tiểu nhóm C (Giai đoạn 3 & Giai đoạn 6). **Không phải** dữ liệu chính thức `knowledge_cards.json` của Nhóm A.

---

## 1. Thống kê tổng quan Corpus

| Chỉ số | Giá trị thực tế | Yêu cầu / Mục tiêu | Trạng thái |
|---|---:|---|---|
| **Tổng số cards** | **50** | 40–60 cards | Đạt |
| **Số cards trùng lặp (`chunk_id`, `title`, hoặc Jaccard ≥ 0.65)** | **0** | 0 | Đạt |
| **Số cards bị loại sau kiểm định** | **0** | — | Đạt |
| **Số lỗi schema / cấu trúc / mã hóa / LaTeX** | **0** | 0 | Đạt |
| **Số cards có công thức hoặc ký hiệu toán học** | **50 / 50 (100%)** | Đa dạng | Đạt |
| **Số cards có thuật ngữ Toán nhiều âm tiết (`MATH_COMPOUND_TERMS`)** | **50 / 50 (100%)** | Đa dạng | Đạt |
| **Độ dài `content` (min / avg / max)** | **488 / 543.8 / 720 ký tự** | Đủ ý nghĩa, không sơ sài | Đạt |

---

## 2. Phân bố theo Chủ đề (10/10 nhóm kiến thức Toán THCS)

| STT | Nhóm kiến thức (`topic`) | Số cards | Tỷ lệ |
|---:|---|---:|---:|
| 1 | Số học và số nguyên | 5 | 10% |
| 2 | Phân số và số thập phân | 5 | 10% |
| 3 | Đại số và biểu thức đại số | 5 | 10% |
| 4 | Phương trình và bất phương trình | 6 | 12% |
| 5 | Hình học phẳng | 5 | 10% |
| 6 | Tam giác và các quan hệ hình học | 6 | 12% |
| 7 | Đường tròn | 4 | 8% |
| 8 | Hàm số và đồ thị | 4 | 8% |
| 9 | Thống kê và xác suất | 5 | 10% |
| 10 | Công thức, ký hiệu và thuật ngữ Toán học | 5 | 10% |
| | **Tổng cộng** | **50** | **100%** |

---

## 3. Phân bố theo Nguồn gốc, Giấy phép, Khối lớp và Loại thẻ

### Theo nguồn gốc (`source_type`) và giấy phép (`license`)

| Loại nguồn | Giấy phép | Số cards | Tỷ lệ | Ghi chú truy vết |
|---|---|---:|---:|---|
| `adapted_open_source` (Wikipedia tiếng Việt) | `CC BY-SA 4.0` | 34 | 68% | Mỗi card đều lưu `source_url`, `source_page_id`, `source_revision_id` |
| `original_authored` (Tiểu nhóm C tự biên soạn) | `Project-internal (DT-08 Team C)` | 16 | 32% | Tham chiếu khung Chương trình GDPT 2018 môn Toán (`moet.gov.vn`) |

### Theo khối lớp (`grade`) và loại nội dung (`card_type`)

- **Theo khối lớp:** Lớp 6: `9`, Lớp 7: `10`, Lớp 8: `16`, Lớp 9: `15`.
- **Theo loại thẻ (`card_type`):** `definition`: `20`, `theorem`: `13`, `formula`: `11`, `example`: `5`, `reference`: `1`.

---

## 4. Kết quả Kiểm định Cấu trúc, Nội dung và Tương thích Repository

1. **Tương thích `load_knowledge_cards` (`src/retriever_api.py`) và `normalize_knowledge_cards` (`src/adapters.py`):** 50/50 cards nạp và chuẩn hóa thành công không lỗi.
2. **Tương thích `validate_corpus` (`src/retrieval/types.py`):** 50/50 documents hợp lệ sau khi ánh xạ `chunk_id -> id`.
3. **Định danh & Metadata:** 50/50 `chunk_id` duy nhất, 50/50 `skill_id` khớp chuẩn `domain.concept` (`^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$`), 50/50 gắn cờ `is_official_team_a_data: false`.
4. **Mã hóa & Công thức:** 100% văn bản chuẩn Unicode NFC, không lỗi hiển thị tiếng Việt, 100% cặp dấu `$` LaTeX cân bằng.
5. **Trùng lặp:** 0 trùng `chunk_id`, 0 trùng `title`, 0 cặp near-duplicate (ngưỡng Jaccard ≥ 0.65).

---

## 5. Kết quả Kiểm tra Tương thích Tokenizer (`src/utils/text_processing.py`)

> **Lưu ý:** Không chỉnh sửa `src/utils/text_processing.py` trong nhiệm vụ này. Mọi phát hiện dưới đây được ghi nhận làm cơ sở theo dõi/đề xuất cải tiến riêng sau khi PR #3 được merge.

### 5.1. Các trường hợp hoạt động tốt

| Nhóm kiểm tra | Ví dụ đầu vào | Kết quả `tokenize()` | Đánh giá |
|---|---|---|---|
| **Từ ghép Toán trong từ điển** | `phương trình bậc nhất một ẩn`, `bất phương trình bậc nhất`, `hằng đẳng thức đáng nhớ`, `căn bậc hai và căn bậc ba` | `['phương_trình', 'bậc_nhất', 'một', 'ẩn']`, `['bất_phương_trình', 'bậc_nhất']`, `['hằng_đẳng_thức', 'đáng', 'nhớ']`, `['căn_bậc_hai', 'và', 'căn_bậc_ba']` | Tốt |
| **Chuẩn hóa dấu thanh cũ/mới** | `hoà`/`hòa`, `thuỷ`/`thủy`, `hoá`/`hóa`, `luỹ thừa`/`lũy thừa` | Khớp 100% (`exact_match = True`) | Tốt |
| **Unicode NFC vs NFD** | `Phương trình bậc hai, ước chung lớn nhất và số thập phân` | `nfc_equals_nfd_tokens = True` | Tốt |
| **Số thập phân & phân số** | `3,5`, `3.5`, `0,25`, `1/2 + 3/4 = 5/4` | `['3,5']`, `['3.5']`, `['0,25']`, `['1/2', '+', '3/4', '=', '5/4']` | Tốt |
| **Biểu thức đại số** | `ax^2 + bx + c = 0`, `(A + B)^2 = A^2 + 2AB + B^2`, `\|x\| <= a` | Bảo toàn đầy đủ biến, toán tử `^`, `+`, `-`, `=`, `(`, `)`, `\|` | Tốt |
| **Ký hiệu Toán Unicode** | `√2 ≈ 1,414`, `a ≤ b, c ≥ d, x ≠ 0, x ± y`, `△ABC, ∠A = 90°`, `∈ ∉ ⊂ ∪ ∩` | Bảo toàn toàn bộ ký hiệu Unicode quan trọng | Tốt |
| **Lệnh LaTeX cơ bản** | `\frac{-b \pm \sqrt{\Delta}}{2a}`, `\sqrt[3]{a}`, `MN \parallel BC` | Bảo toàn lệnh `\frac`, `\pm`, `\sqrt`, `\delta`, `\parallel`, `\perp`, `\triangle`, `\angle` | Tốt |

### 5.2. Danh sách vấn đề Tokenizer cần theo dõi riêng (KHÔNG sửa code trong PR corpus)

> **Lưu ý phạm vi:** PR này chỉ đưa dữ liệu corpus và kiểm định vào `main`, **tuyệt đối không sửa `src/utils/text_processing.py` hay test tokenizer**. Các vấn đề dưới đây được ghi nhận từ kiểm tra trên tokenizer Giai đoạn 2 (PR #3) để xem xét trong một issue/PR riêng **sau khi PR #3 được xử lý xong**.

| ID | Nhóm vấn đề | Mức độ ưu tiên | Trường hợp cụ thể | Test case tái hiện (`tokenize()` trên PR #3) | Ảnh hưởng tới BM25 |
|---|---|---|---|---|---|
| **TOK-01** | Thiếu 14 từ ghép Toán THCS mở rộng trong `MATH_COMPOUND_TERMS` | **P1 (Cao)** | `giá trị tuyệt đối`, `trung bình cộng`, `trung vị`, `tần số`, `xác suất`, `không gian mẫu`, `tứ giác`, `tiếp tuyến`, `trung tuyến`, `trọng tâm`, `hình bình hành`, `hình thang`, `góc so le`, `góc đồng vị` | `tokenize("giá trị tuyệt đối của số thực")` → `['giá', 'trị', 'tuyệt', 'đối', 'của', 'số_thực']`; `tokenize("xác suất thực nghiệm và không gian mẫu")` → tách từng âm tiết rời | Dễ khớp nhiễu âm tiết đơn (ví dụ `tần`, `số`, `trung`, `hình`, `góc`) trên các chủ đề Thống kê–Xác suất và Hình học phẳng. |
| **TOK-02** | Chưa chuẩn hóa biến thể chính tả `i` / `y` | **P1 (Cao)** | `định_lý` / `định_lí`, `tỉ_số` / `tỷ số`, `số_hữu_tỉ` / `số hữu tỷ` | `tokenize("định lý") == ['định_lý'] != ['định_lí'] == tokenize("định lí")`; `tokenize("tỷ số") == ['tỷ', 'số'] != ['tỉ_số']`; `tokenize("số hữu tỷ") == ['số', 'hữu', 'tỷ'] != ['số_hữu_tỉ']` | Truy vấn học sinh gõ `định lí`, `tỷ số`, `số hữu tỷ` sẽ không khớp token ghép tương ứng trong corpus. |
| **TOK-03** | Chưa ánh xạ tương đương LaTeX ↔ Unicode | **P2 (Trung bình)** | `\sqrt` / `√`, `\le` / `≤`, `\pi` / `π` | `tokenize(r"\sqrt{2}")` chứa `'\\sqrt'`, còn `tokenize("√2")` chứa `'√'`; tương tự `'\\le'` vs `'≤'`, `'\\pi'` vs `'π'` | Truy vấn gõ ký hiệu Unicode có thể mất điểm khớp khi card viết công thức bằng lệnh LaTeX. |
| **TOK-04** | Dính ký tự `π` với hệ số/biến và hạ chữ thường `2πR` → `2πr` | **P2 (Trung bình)** | `2πR`, `πR^2` | `tokenize("C = 2πR, S = πR^2")` → `['c', '=', '2πr', 's', '=', 'πr', '^', '2']` | `π` bị gom chung với hệ số `2` và biến `r` (và đổi `R` → `r` do lowercasing), làm giảm khả năng khớp truy vấn chỉ chứa `π` hoặc `R`. |
| **TOK-05** | Số thập phân vô hạn tuần hoàn `0,(3)` bị tách rời | **P3 (Thấp)** | `0,(3)`, `0,8(3)` | `tokenize("0,(3)")` → `['0', '(', '3', ')']` | Không giữ được `0,(3)` thành một đơn vị token biểu diễn số thập phân vô hạn tuần hoàn. |

---

## 6. Trạng thái Bộ Truy vấn & Relevance Judgments (`qrels`) — PROVISIONAL

- **Đường dẫn tách biệt:** `data/bm25_corpus/bm25_queries_qrels.json` gồm **25 truy vấn tiếng Việt** với nhãn phân bậc (`2`: liên quan trực tiếp, `1`: liên quan bổ trợ).
- **Trạng thái hiện tại:** **`provisional`** (`review_status: "pending_cross_review_by_tasdus-117"`, `annotator_count: 1`, `is_final_benchmark: false`).
- **Phân bố theo 6 nhóm truy vấn:**
  - `exact_term`: 5 truy vấn (`q01`–`q05`)
  - `synonym_paraphrase`: 5 truy vấn (`q06`–`q10`)
  - `short_query`: 4 truy vấn (`q11`–`q14`)
  - `long_query`: 4 truy vấn (`q15`–`q18`)
  - `compound_math_term`: 4 truy vấn (`q19`–`q22`)
  - `formula_symbol`: 3 truy vấn (`q23`–`q25`)
- **Giới hạn bắt buộc ghi rõ:**
  - Toàn bộ nhãn được gán thủ công bởi một người dựa trên nội dung thực tế của cards; không dùng BM25 để tự sinh qrels.
  - **Chưa được cross-review** bởi Nguyễn Chí Hoàng Tú (`tasdus-117`) và **chưa được coi là benchmark chính thức** cho Giai đoạn 6.
  - Giữ nguyên trạng thái `provisional` cho tới khi có kết quả review thực tế (`ACCEPT` / `REVISE` / `UNCERTAIN`) trên toàn bộ 25 queries.
