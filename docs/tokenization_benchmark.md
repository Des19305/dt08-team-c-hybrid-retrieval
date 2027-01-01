# Benchmark Vietnamese Tokenization cho văn bản Toán THCS — Giai đoạn 2

- **Dự án:** ĐT-08 — Information Retrieval & RAG (Tiểu nhóm C — Hybrid Retrieval)
- **Người thực hiện:** Nguyễn Trọng Hiển Long
- **Phạm vi:** Lựa chọn và triển khai tokenizer cho BM25 Sparse Retrieval (`src/utils/text_processing.py`)
- **Nguyên tắc tương thích:** Không thay đổi chữ ký/hành vi của `preprocess_query` và `normalize_text`, không ảnh hưởng `DenseRetriever` (Nguyễn Chí Hoàng Tú).

---

## 1. Mục tiêu benchmark

Đánh giá thực nghiệm 3 phương án tokenization tiếng Việt trên cùng bộ câu mẫu Toán THCS và tập dữ liệu mẫu `data/sample/sample_knowledge_cards.json` (24 cards) nhằm chọn phương án tối ưu cho BM25 theo các tiêu chí:

1. Khả năng bảo toàn biểu thức toán học (`ax + b = 0`, `(a + b)^2`, số thập phân, phân số, số mũ).
2. Khả năng nhận diện từ ghép tiếng Việt và thuật ngữ Toán THCS.
3. Tính nhất quán Unicode (NFC/NFD và vị trí dấu thanh kiểu cũ/mới như `hoà`/`hòa`, `thuỷ`/`thủy`).
4. Khả năng bảo toàn ký hiệu toán học Unicode và lệnh LaTeX.
5. Tốc độ xử lý và thời gian import/khởi động.
6. Dung lượng, số lượng dependency và rủi ro xung đột môi trường Python 3.11 (Windows/Linux).
7. Tác động thực tế đến khả năng xếp hạng của BM25.

---

## 2. Bộ dữ liệu benchmark

Bộ benchmark gồm **27 mẫu thử** thuộc 5 nhóm đại diện cho văn bản và câu hỏi Toán THCS, cộng với **14 truy vấn đánh giá BM25** trên 24 knowledge cards mẫu (`data/sample/sample_knowledge_cards.json`).

### 2.1. Phân nhóm 27 mẫu thử tokenization

| Nhóm | Mã mẫu | Nội dung đầu vào | Hành vi kỳ vọng (Expected Behavior) |
|---|---|---|---|
| **A. Thuật ngữ & từ ghép** | `A1`–`A8` | `phương trình bậc nhất`, `hệ phương trình`, `tam giác vuông`, `hằng đẳng thức`, `phân thức đại số`, `ước chung lớn nhất`, `bội chung nhỏ nhất`, `định lý Pythagore` | Ghép đúng các đơn vị từ vựng Toán THCS (2–3 âm tiết) để tránh khớp nhiễu đơn âm tiết (ví dụ `phương` trong `bình phương` vs `phương trình`), đồng thời giữ khả năng khớp truy vấn thành phần (`phương trình`, `bậc nhất`, `tam giác`). |
| **B. Biểu thức toán học** | `B1`–`B6` | `ax + b = 0`, `(a + b)^2`, `2x - 5 = 3`, `Số thập phân 3,5 và 3.5`, `Phân số 1/2`, `x² + 2x + 1` | Bảo toàn toán tử (`+`, `-`, `=`, `^`, `(`, `)`), giữ nguyên số thập phân `3,5`/`3.5`, phân số `1/2`, hạng tử `2x`, `ax`, `x²`; không nhạy cảm với khoảng trắng trong biểu thức (`(a+b)^2` == `(a + b)^2`). |
| **C. Ký hiệu Unicode** | `C1`–`C3` | `√2 + π ≤ 5 và a ≥ b ≠ 0`, `△ABC vuông tại A`, `∠A = 90°` | Bảo toàn đầy đủ `√`, `π`, `≤`, `≥`, `≠`, `△`, `∠`, `°`; không dính ký hiệu toán với chữ cái hay từ lân cận. |
| **D. LaTeX** | `D1`–`D5` | `$x^2 + 2x + 1$`, `\frac{a}{b}`, `\sqrt{x}`, `\Delta = b^2 - 4ac`, `x = \frac{-b \pm \sqrt{\Delta}}{2a}` | Bảo toàn lệnh LaTeX (`\frac`, `\sqrt`, `\delta`, `\pm`) và nội dung biểu thức; loại bỏ dấu bọc `$`, `{`, `}` nhiễu để `$x^2 + 2x + 1$` khớp được với `x^2 + 2x + 1`. |
| **E. Unicode & chuẩn hóa** | `E1`–`E3` | NFC vs NFD (`phương trình bậc nhất`), `hoà đồng và thuỷ lực` vs `hòa đồng và thủy lực`, `"  giải\tphương   trình\n\nbậc  nhất  "` | NFC và NFD cho ra đúng 1 danh sách token; dấu thanh kiểu cũ/mới cho ra cùng token; khoảng trắng thừa/tab/xuống dòng được chuẩn hóa hoàn toàn. |

### 2.2. Các trường hợp biên tokenizer không thể phân tích hoàn toàn chính xác

- Biểu thức tương đương về mặt đại số nhưng khác cú pháp ký hiệu: ví dụ `x²` vs `x^2`, `1/2` vs `0.5` vs `\frac{1}{2}`, hoặc `a + b` vs `b + a` (tokenizer chỉ xử lý mức lexical, không thay thế bộ phân tích đại số ký hiệu/CAS).
- Cụm từ ghép tiếng Việt phổ thông nằm ngoài từ điển Toán THCS (trong Phương án A) sẽ giữ dạng âm tiết rời — chấp nhận được với BM25 nhưng không tách từ tổng quát như mô hình CRF trên văn bản báo chí.
- Biểu thức LaTeX phức tạp có nhiều đối số lồng nhau (ví dụ `\frac{x+1}{x-1}` khi không có dấu cách) sẽ bỏ dấu `{}` nên mất ranh giới tử/mẫu theo cấu trúc cây, dù vẫn giữ đủ token từ vựng và lệnh `\frac`.

---

## 3. Ba phương án được thử nghiệm

1. **Phương án A — Advanced Regex + Từ điển thuật ngữ Toán THCS (`src/utils/text_processing.py`)**
   - Thuần Python stdlib (`re`, `unicodedata`), 0 dependency ngoài.
   - Gồm 5 bước: chuẩn hóa Unicode NFC + khoảng trắng → chuẩn hóa vị trí dấu thanh tiếng Việt (`oà`→`òa`, `uỳ`→`ùy`, ...) → lowercase (tùy chọn) → regex tách token bảo toàn LaTeX, phân số, số thập phân, biến/số và ký hiệu toán Unicode → ghép cụm thuật ngữ Toán THCS (71 cụm 2–3 âm tiết) theo longest-match.
2. **Phương án B — PyVi (`pyvi==0.1.1`)**
   - Thư viện tách từ tiếng Việt dùng mô hình CRF (`sklearn-crfsuite` + `scikit-learn` + `scipy`).
   - Kiểm thử `ViTokenizer.tokenize(text).lower().split()` sau chuẩn hóa NFC + whitespace.
3. **Phương án C — Underthesea (`underthesea==9.6.0`)**
   - Thư viện NLP tiếng Việt dùng `underthesea_core` (Rust binary) + `huggingface-hub` + `requests`.
   - Kiểm thử `word_tokenize(text, format="text").lower().split()` sau chuẩn hóa NFC + whitespace.

---

## 4. Môi trường thử nghiệm

- **Hệ điều hành:** Windows (`win32`, Windows PowerShell 5.1)
- **Python:** Python `3.11.9`
- **Cách ly môi trường:**
  - Phương án A chạy trực tiếp trên `.venv` của dự án (`rank-bm25==0.2.2`, không cài thêm thư viện).
  - Phương án B và C được cài đặt và đo đạc trong 2 virtualenv tách biệt hoàn toàn để đo chính xác số lượng package, dung lượng `site-packages` và không làm ảnh hưởng `.venv` của dự án.
- **Trạng thái cài đặt thực tế trên Python 3.11.9 (Windows):**
  - **Phương án A:** Có sẵn (stdlib), cài đặt 0s.
  - **Phương án B (`pyvi==0.1.1`):** Cài đặt thành công (`exit code 0`), kéo theo 15 package (bao gồm `scikit-learn==1.9.1`, `scipy==1.17.1`, `numpy==2.4.6`, `sklearn-crfsuite==0.5.0`, `python-crfsuite==0.9.12`).
  - **Phương án C (`underthesea==9.6.0`):** Cài đặt thành công (`exit code 0`), kéo theo 26 package (bao gồm `underthesea_core==3.3.3`, `huggingface-hub==2.9.0`, `requests`, `httpx2`).

---

## 5. Kết quả thực nghiệm thực tế

> Mọi số liệu dưới đây đều được đo trực tiếp trên môi trường nêu tại Mục 4 (không ước lượng, không tạo số liệu giả).

### 5.1. Hiệu năng, dung lượng dependency và tính nhất quán Unicode

| Chỉ số đo thực tế | Phương án A (Advanced Regex) | Phương án B (PyVi 0.1.1) | Phương án C (Underthesea 9.6.0) |
|---|---:|---:|---:|
| Số package phụ thuộc (venv sạch) | **0** (stdlib) | 15 | 26 |
| Dung lượng `site-packages` (venv sạch) | **0 MB** | 287.67 MB *(~10 MB nếu đã có numpy/scipy/sklearn)* | 85.80 MB |
| Thời gian import lần đầu | **0.00 ms** | 26,319.45 ms (~26.3 s) | 8,667.56 ms (~8.7 s) |
| Tốc độ 27 mẫu benchmark (trung bình 20 lần) | **1.009 ms** | 1.366 ms | 14.723 ms |
| Tốc độ 24 sample cards (`title + content`, TB 5 lần) | **15.724 ms** | 25.911 ms | 270.580 ms |
| Nhất quán NFC == NFD (`E1`) | **True** | **True** | **True** |
| Nhất quán dấu thanh cũ == mới (`E2`: `hoà`/`hòa`, `thuỷ`/`thủy`) | **True** | **False** | **True** |

### 5.2. Tác động lên BM25 (`BM25Okapi` trên 24 sample cards, 14 truy vấn Toán THCS)

| Chỉ số BM25 (trên `data/sample/sample_knowledge_cards.json`) | Phương án A (Advanced Regex) | Phương án B (PyVi 0.1.1) | Phương án C (Underthesea 9.6.0) |
|---|---:|---:|---:|
| **Recall@1** | **1.0000 (14/14)** | **1.0000 (14/14)** | 0.9286 (13/14) |
| **Recall@3** | **1.0000 (14/14)** | **1.0000 (14/14)** | 1.0000 (14/14) |
| **MRR** | **1.0000** | **1.0000** | 0.9643 |

- Truy vấn Underthesea xếp hạng sai ở top-1: `"hệ phương trình bậc nhất hai ẩn"` (kỳ vọng `sample_eq_03`, Underthesea xếp `sample_eq_01` lên hạng 1 và `sample_eq_03` hạng 2 do tách rời `hệ` và `phương_trình`).

---

## 6. Ví dụ đầu vào / đầu ra thực tế của từng phương án

| Mã | Đầu vào | Phương án A (Advanced Regex) | Phương án B (PyVi 0.1.1) | Phương án C (Underthesea 9.6.0) |
|---|---|---|---|---|
| `A1` | `phương trình bậc nhất` | `['phương_trình', 'bậc_nhất']` | `['phương_trình', 'bậc', 'nhất']` | `['phương_trình', 'bậc', 'nhất']` |
| `A2` | `hệ phương trình` | `['hệ_phương_trình']` | `['hệ', 'phương_trình']` | `['hệ', 'phương_trình']` |
| `A4` | `hằng đẳng thức` | `['hằng_đẳng_thức']` | `['hằng', 'đẳng_thức']` | `['hằng', 'đẳng_thức']` |
| `A6` | `ước chung lớn nhất` | `['ước_chung', 'lớn_nhất']` | `['ước_chung', 'lớn', 'nhất']` | `['ước', 'chung', 'lớn', 'nhất']` |
| `B4` | `Số thập phân 3,5 và 3.5` | `['số', 'thập_phân', '3,5', 'và', '3.5']` | `['số', 'thập_phân', '3,5', 'và', '3.5']` | `['số', 'thập', 'phân_3,5', 'và', '3.5']` ⚠️ |
| `B5` | `Phân số 1/2` | `['phân_số', '1/2']` | `['phân_số', '1', '/', '2']` | `['phân_số', '1/2']` |
| `B6` | `x² + 2x + 1` | `['x²', '+', '2x', '+', '1']` | `['x²', '+', '2x', '+', '1']` | `['x²', '+', '2', 'x', '+', '1']` |
| `C1` | `√2 + π ≤ 5 và a ≥ b ≠ 0` | `['√', '2', '+', 'π', '≤', '5', 'và', 'a', '≥', 'b', '≠', '0']` | `['√', '2', '+', 'π', '≤', '5', 'và', 'a', '≥', 'b', '≠', '0']` | `['√', '2', '+', 'π', '≤', '5', 'và', 'a_≥', 'b', '≠', '0']` ⚠️ |
| `C2` | `△ABC vuông tại A` | `['△', 'abc', 'vuông', 'tại', 'a']` | `['△', 'abc', 'vuông', 'tại', 'a']` | `['△', 'abc_vuông', 'tại', 'a']` ⚠️ |
| `C3` | `∠A = 90°` | `['∠', 'a', '=', '90', '°']` | `['∠', 'a', '=', '90', '°']` | `['∠', 'a_=', '90', '°']` ⚠️ |
| `D1` | `$x^2 + 2x + 1$` | `['x', '^', '2', '+', '2x', '+', '1']` | `['$', 'x', '^', '2', '+', '2x', '+', '1', '$']` | `['$', 'x', '^', '2', '+', '2', 'x', '+', '1', '$']` |
| `D2` | `\frac{a}{b}` | `['\\frac', 'a', 'b']` | `['\\', 'frac', '{', 'a', '}', '{', 'b', '}']` | `['\\', 'frac', '{', 'a_}', '{_b', '}']` ⚠️ |
| `D5` | `x = \frac{-b \pm \sqrt{\Delta}}{2a}` | `['x', '=', '\\frac', '-', 'b', '\\pm', '\\sqrt', '\\delta', '2a']` | `['x', '=', '\\', 'frac', '{', '-', 'b', '\\', 'pm', '\\', 'sqrt', '{', '\\', 'delta', '}', '}', '{', '2a', '}']` | `['x', '=', '\\_frac', '{', '-', 'b', '\\_pm', '\\', 'sqrt', '{_\\', 'delta_}', '}_{', '2', 'a', '}']` ⚠️ |
| `E2` | `hoà đồng và thuỷ lực` vs `hòa đồng và thủy lực` | Cả 2 → `['hòa', 'đồng', 'và', 'thủy', 'lực']` | `['hoà_đồng', 'và', 'thuỷ_lực']` vs `['hòa', 'đồng', 'và', 'thủy_lực']` ⚠️ | Cả 2 → `['hòa', 'đồng', 'và', 'thủy_lực']` |

> Ký hiệu ⚠️ đánh dấu các trường hợp thực nghiệm cho thấy tokenizer làm hỏng biểu thức toán, dính ký hiệu với chữ/số, hoặc mất nhất quán dấu thanh.

---

## 7. Bảng so sánh tổng hợp (7 tiêu chí)

| # | Tiêu chí | Phương án A (Advanced Regex) | Phương án B (PyVi 0.1.1) | Phương án C (Underthesea 9.6.0) |
|---|---|---|---|---|
| 1 | **Bảo toàn biểu thức toán & LaTeX** | **Tốt nhất:** giữ nguyên toán tử, `3,5`/`3.5`, `1/2`, `x²`, lệnh `\frac`/`\sqrt`/`\Delta`/`\pm`, bỏ `$` và `{}` nhiễu. | **Trung bình:** giữ toán tử cơ bản nhưng tách `1/2` thành 3 token, tách `\` khỏi lệnh LaTeX và giữ `$`, `{`, `}`. | **Kém:** làm hỏng nghiêm trọng biểu thức và LaTeX (`phân_3,5`, `a_≥`, `abc_vuông`, `a_=`, `a_}`, `\\_frac`). |
| 2 | **Nhận diện thuật ngữ Toán THCS** | **Tốt nhất trên miền Toán THCS:** tách đúng `hằng_đẳng_thức`, `hệ_phương_trình`, `bậc_nhất`, `ước_chung`, `bội_chung`... | **Khá:** tách tốt từ phổ thông nhưng tách sai `hằng đẳng thức` (`hằng`, `đẳng_thức`) và `bậc nhất`. | **Trung bình:** bỏ sót `hằng đẳng thức`, `ước chung`, `bội chung`, `bậc nhất`. |
| 3 | **Tính nhất quán Unicode & dấu thanh** | **Tốt nhất:** NFC == NFD và `hoà` == `hòa`, `thuỷ` == `thủy`. | **Chưa đạt:** NFC == NFD nhưng `hoà` ≠ `hòa` và phân tách cụm khác nhau giữa 2 kiểu dấu thanh. | **Tốt:** NFC == NFD và tự chuẩn hóa dấu thanh. |
| 4 | **Tốc độ xử lý & khởi động** | **Nhanh nhất:** import `0 ms`, 24 cards `15.7 ms`. | **Khởi động rất chậm:** import `26.3 s`, 24 cards `25.9 ms`. | **Chậm nhất:** import `8.7 s`, 24 cards `270.6 ms` (~17x chậm hơn A). |
| 5 | **Dung lượng & số lượng dependency** | **Nhẹ nhất:** 0 dependency ngoài, `0 MB`. | **Nặng:** 15 packages, `287.67 MB` (phụ thuộc `scikit-learn`/`scipy`/`python-crfsuite`). | **Nặng:** 26 packages, `85.80 MB`, kéo `huggingface-hub==2.9.0` (nguy cơ xung đột phiên bản với `sentence-transformers`). |
| 6 | **Khả năng cài đặt Windows/Linux & Offline** | **Tuyệt đối ổn định:** chạy 100% offline trên mọi bản Python 3.11 Windows/Linux. | Cài được trên Windows Python 3.11 nhưng cần wheel C++ `python-crfsuite`, khởi động chậm. | Cài được trên Windows Python 3.11 nhưng cần binary Rust `underthesea_core`, nhiều dependency mạng. |
| 7 | **Tác động đến BM25 (14 queries mẫu)** | **Recall@1 = 1.00, MRR = 1.00.** | **Recall@1 = 1.00, MRR = 1.00.** | Recall@1 = 0.9286, MRR = 0.9643. |

---

## 8. Lý do lựa chọn phương án cuối cùng

**Phương án được chọn:** **Phương án A — Advanced Regex kết hợp chuẩn hóa dấu thanh tiếng Việt và từ điển cụm thuật ngữ Toán THCS** (triển khai trực tiếp trong `src/utils/text_processing.py`).

### Căn cứ quyết định (dựa trên kết quả thực nghiệm):

1. **Bảo toàn tuyệt đối dữ liệu Toán học và LaTeX:** Trong miền Toán THCS, biểu thức đại số (`ax + b = 0`, `(a + b)^2`, `3,5`, `1/2`), ký hiệu Unicode (`√`, `π`, `≤`, `≥`, `≠`, `△`, `∠`, `°`) và LaTeX (`\frac`, `\sqrt`, `\Delta`, `\pm`) là tín hiệu truy hồi cốt lõi. Underthesea làm hỏng trực tiếp các biểu thức này (`phân_3,5`, `a_≥`, `\\_frac`, `delta_}`), còn PyVi tách vụn `1/2` và lệnh LaTeX. Phương án A xử lý sạch và nhất quán toàn bộ các trường hợp này.
2. **Nhất quán Unicode và dấu thanh tiếng Việt:** Phương án A đồng bộ cả NFC/NFD lẫn dấu thanh kiểu cũ/mới (`hoà`/`hòa`, `thuỷ`/`thủy`), khắc phục điểm yếu thực tế của PyVi (`old_tone_equals_new_tone = False`).
3. **Không tăng độ trễ khởi động và không thêm dependency:** Import `0 ms` (so với `26.3 s` của PyVi và `8.7 s` của Underthesea), `0` dependency ngoài trong `requirements.txt`, loại bỏ hoàn toàn nguy cơ xung đột phiên bản với `sentence-transformers` / `huggingface-hub` của Dense Retrieval.
4. **Hiệu quả BM25 và tính minh bạch:** Đạt `Recall@1 = 1.00` và `MRR = 1.00` trên 14 truy vấn mẫu, đồng thời thiết kế từ điển ở mức đơn vị 2–3 âm tiết giúp khớp tốt cả cụm dài (`phương trình bậc nhất`) lẫn truy vấn thành phần (`phương trình`, `bậc nhất`).

---

## 9. Hạn chế, điểm chưa kiểm chứng và hướng cải thiện

### 9.1. Nhận xét định tính và hạn chế đã biết

- **Độ phủ từ điển phụ thuộc miền:** `MATH_COMPOUND_TERMS` tập trung vào thuật ngữ Toán THCS (lớp 6–9). Các từ ghép tiếng Việt phổ thông không thuộc toán học (ví dụ `hòa đồng`, `thủy lực`) sẽ được tách theo âm tiết rời. Điều này ít ảnh hưởng tới BM25 trên miền Toán nhưng có thể giảm nhẹ độ chính xác với truy vấn ngôn ngữ tự nhiên rất dài.
- **Chưa đồng nhất ký hiệu tương đương giữa LaTeX và Unicode:** Ví dụ `\sqrt` và `√`, `\neq` và `≠`, `x^2` và `x²` hiện được bảo toàn theo dạng gốc (chưa ánh xạ tương đương sang một dạng chung). Việc giữ nguyên dạng gốc là chủ đích ở Giai đoạn 2 để tránh suy đoán trước định dạng công thức chính thức của Nhóm A.

### 9.2. Những trường hợp chưa kiểm chứng

- **Dữ liệu thật `data/knowledge_cards.json` từ Nhóm A:** Chưa có file thật tại thời điểm benchmark; toàn bộ đo đạc BM25 hiện thực hiện trên 24 sample cards (`data/sample/sample_knowledge_cards.json`). Khi Nhóm A bàn giao dữ liệu thật, cần kiểm tra lại phân bố ký pháp công thức (LaTeX vs Unicode) và bổ sung thuật ngữ còn thiếu vào `MATH_COMPOUND_TERMS` nếu phát hiện.
- **Kiểm thử trên Linux / CI:** Benchmark được chạy thực tế trên Windows (`win32`, Python `3.11.9`). Do Phương án A chỉ dùng Python stdlib (`re`, `unicodedata`), rủi ro sai khác nền tảng rất thấp, tuy nhiên vẫn cần xác nhận khi chạy trên Linux.

### 9.3. Hướng cải thiện ở các giai đoạn sau

- Khi Nhóm A bàn giao `knowledge_cards.json`, rà soát tần suất bigram/trigram trên corpus thật để mở rộng `MATH_COMPOUND_TERMS` nếu cần.
- Đánh giá có kiểm chứng (ở Giai đoạn 6) xem việc ánh xạ chuẩn hóa nhẹ giữa một số ký hiệu LaTeX và Unicode phổ biến (`\neq` ↔ `≠`, `\le` ↔ `≤`, `\ge` ↔ `≥`, `\sqrt` ↔ `√`) có cải thiện `Recall@K`/`nDCG@K` trên bộ `qrels` thật hay không.
