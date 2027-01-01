# Báo cáo Khảo sát Nguồn Dữ liệu Mở cho Corpus BM25 Toán THCS (Giai đoạn 3)

- **Dự án:** ĐT-08 — Tiểu nhóm C: Hybrid Retrieval & Reranking
- **Người phụ trách:** Nguyễn Trọng Hiển Long
- **Mục tiêu:** Khảo sát, đánh giá tính hợp lệ pháp lý và chất lượng kỹ thuật của các nguồn dữ liệu mở trước khi xây dựng corpus độc lập 40–60 knowledge cards Toán THCS tiếng Việt phục vụ phát triển và đánh giá BM25 (Giai đoạn 3 & Giai đoạn 6).
- **Lưu ý phạm vi:** Corpus xây dựng từ khảo sát này là **dữ liệu tự chủ của Tiểu nhóm C** phục vụ kiểm thử và đánh giá độc lập BM25, **không phải** dữ liệu chính thức `knowledge_cards.json` của Nhóm A.

---

## 1. Tiêu chí lựa chọn nguồn dữ liệu

1. **Đúng miền kiến thức:** Nội dung Toán bậc Trung học cơ sở (lớp 6–9) bằng tiếng Việt, giàu thuật ngữ chuyên ngành, định lý, công thức và ký hiệu toán học.
2. **Giấy phép rõ ràng, hợp lệ:** Có giấy phép mở minh bạch (ví dụ CC BY-SA 4.0, MIT) hoặc văn bản quy phạm pháp luật mở để tham chiếu khung chương trình; tuyệt đối không sao chép nguyên văn sách giáo khoa hay trang web có bản quyền khi chưa được phép.
3. **Khả năng thu thập và chuẩn hóa:** Có API chính thức hoặc định dạng có cấu trúc, dễ truy xuất bán tự động bằng Python standard library mà không cần tải toàn bộ dataset khổng lồ hay cài thêm dependency nặng.
4. **Phù hợp cho bài toán truy hồi knowledge cards (BM25):** Ưu tiên nguồn giải thích khái niệm, định nghĩa, định lý, công thức hơn là nguồn chỉ chứa bài toán đố dịch máy.

---

## 2. Đánh giá chi tiết các nguồn đã khảo sát

### Nguồn 1: Wikipedia tiếng Việt (`vi.wikipedia.org`)

- **Tên nguồn:** Wikipedia tiếng Việt — Các bài viết chủ đề Toán học sơ cấp & THCS.
- **URL chính thức:** https://vi.wikipedia.org/ (API chính thức: `https://vi.wikipedia.org/w/api.php`)
- **Loại nội dung:** Bài viết bách khoa có cấu trúc về định nghĩa, định lý, tính chất, công thức toán học.
- **Ngôn ngữ:** Tiếng Việt.
- **Phạm vi kiến thức:** Bao phủ tốt hầu hết các mạch kiến thức Toán THCS: Số học (số nguyên, số nguyên tố, ƯCLN, BCNN), Phân số & Số thực (phân số, số hữu tỉ, số vô tỉ), Đại số (đơn thức, đa thức, 7 hằng đẳng thức), Phương trình & Bất đẳng thức (phương trình bậc nhất, bậc hai, định lý Viète, bất đẳng thức), Hình học phẳng & Tam giác (song song, hình thang, hình bình hành, hình thoi, tam giác, định lý Pythagore, định lý Thalès, trung tuyến), Đường tròn (đường tròn, tiếp tuyến, góc nội tiếp), Hàm số (hệ tọa độ Descartes, hàm số bậc nhất, bậc hai), Thống kê & Xác suất (trung bình cộng, trung vị, xác suất), Công thức & Ký hiệu (lũy thừa, căn bậc hai, giá trị tuyệt đối).
- **Giấy phép sử dụng:** **CC BY-SA 4.0** (Creative Commons Attribution-ShareAlike 4.0 International) — cho phép trích xuất, biên soạn lại và phân phối lại khi ghi rõ nguồn, liên kết bài viết gốc và giữ giấy phép tương thích.
- **Khả năng tải và xử lý:** Rất tốt — hỗ trợ MediaWiki Action API (`action=query&prop=extracts|info`) bằng `urllib` chuẩn của Python; đã kiểm chứng truy xuất trực tiếp 41 bài viết mục tiêu kèm `pageid`, `lastrevid` và `fullurl`.
- **Ưu điểm:**
  - Giấy phép mở rõ ràng, minh bạch pháp lý, dễ truy vết từng phiên bản (`lastrevid`).
  - Thuật ngữ Toán tiếng Việt chuẩn xác, giàu từ ghép chuyên ngành và khái niệm cốt lõi.
  - Có sẵn nhiều bài viết tương ứng trực tiếp với kiến thức lớp 6–9.
- **Hạn chế:**
  - Một số bài viết thiên về trình bày học thuật bậc đại học/THPT, cần biên soạn lại (`adapted_open_source`) cho gọn gàng, đúng phạm vi THCS và chuẩn hóa công thức LaTeX/Unicode.
  - Công thức trong `explaintext` từ API có thể mất định dạng chỉ số trên/dưới (`a2+b2=c2`), đòi hỏi bước biên tập thủ công lại công thức toán học.
  - Thiếu các ví dụ giải bài tập minh họa và một số mục thực hành đặc thù của chương trình THCS Việt Nam (như bảng tần số tương đối, xác suất thực nghiệm, giải bất phương trình bậc nhất từng bước).
- **Số lượng cards có thể trích xuất hợp lý:** 30–35 cards (biên soạn lại hợp lệ theo CC BY-SA 4.0).
- **Quyết định:** **CHỌN làm nguồn mở chính (34 cards biên soạn lại hợp lệ).**

---

### Nguồn 2: Wikibooks tiếng Việt (`vi.wikibooks.org`)

- **Tên nguồn:** Wikibooks tiếng Việt — Tủ sách Toán học.
- **URL chính thức:** https://vi.wikibooks.org/
- **Loại nội dung:** Sách học mở, ghi chú chuyên đề do cộng đồng đóng góp.
- **Ngôn ngữ:** Tiếng Việt.
- **Phạm vi kiến thức:** Một số mục Số học sơ cấp, Toán học phổ thông rải rác; không có bộ tài liệu đầy đủ, đồng bộ theo lớp 6–9.
- **Giấy phép sử dụng:** **CC BY-SA 4.0**.
- **Khả năng tải và xử lý:** Tốt (chung nền tảng MediaWiki API với Wikipedia).
- **Ưu điểm:** Giấy phép mở rõ ràng, cùng hệ sinh thái Wikimedia.
- **Hạn chế:** Nội dung Toán THCS rất thưa, nhiều trang sơ khai (stub), chất lượng biên tập không đồng đều bằng Wikipedia tiếng Việt.
- **Số lượng cards có thể trích xuất hợp lý:** 3–5 cards (không đáng kể so với Wikipedia).
- **Quyết định:** **KHÔNG CHỌN làm nguồn chính** do độ phủ thấp và chất lượng không đồng đều.

---

### Nguồn 3: `ura-hcmut/Vietnamese-MATH` (Hugging Face)

- **Tên nguồn:** `ura-hcmut/Vietnamese-MATH` (Nhóm nghiên cứu URA — ĐH Bách Khoa TP.HCM).
- **URL chính thức:** https://huggingface.co/datasets/ura-hcmut/Vietnamese-MATH
- **Loại nội dung:** Tập dữ liệu bài toán và lời giải từng bước (`problem_vi`, `solution_vi`) song ngữ Anh–Việt, chuyển ngữ/chuyển thể từ bộ MATH benchmark.
- **Ngôn ngữ:** Tiếng Việt (song ngữ Anh–Việt).
- **Phạm vi kiến thức:** Đại số, Hình học, Lý thuyết số, Tiền giải tích (Pre-calculus), phần lớn ở mức THPT và thi học sinh giỏi.
- **Giấy phép sử dụng:** **MIT License** (theo metadata trên Hugging Face).
- **Khả năng tải và xử lý:** Khả thi qua Hugging Face Datasets API hoặc Parquet, nhưng đòi hỏi lọc sâu theo cấp học và cài thêm thư viện (`datasets`/`pyarrow`) nếu tải trực tiếp.
- **Ưu điểm:** Giấy phép mở MIT, công thức LaTeX phong phú.
- **Hạn chế:**
  - Bản chất là cặp **đề bài – lời giải**, không phải **knowledge cards lý thuyết** (định nghĩa, định lý, công thức cốt lõi) phục vụ RAG gia sư.
  - Phần lớn độ khó vượt chương trình THCS (nhiều bài mức THPT/Olympic) và có văn phong dịch từ tiếng Anh.
- **Số lượng cards có thể trích xuất hợp lý:** 0–5 cards (không phù hợp làm lõi knowledge cards lý thuyết THCS).
- **Quyết định:** **KHÔNG CHỌN** cho corpus lý thuyết BM25 Giai đoạn 3 (chỉ ghi nhận làm nguồn tham khảo tiềm năng nếu mở rộng bài tập nâng cao sau này).

---

### Nguồn 4: `hllj/vi_grade_school_math_mcq` và `hllj/vi_gsm8k` (Hugging Face)

- **Tên nguồn:** `hllj/vi_grade_school_math_mcq` và `hllj/vi_gsm8k`.
- **URL chính thức:**
  - https://huggingface.co/datasets/hllj/vi_grade_school_math_mcq
  - https://huggingface.co/datasets/hllj/vi_gsm8k
- **Loại nội dung:** Câu hỏi trắc nghiệm Toán tiểu học (crawl từ trang giáo dục) và bài toán đố dịch từ GSM8K.
- **Ngôn ngữ:** Tiếng Việt.
- **Phạm vi kiến thức:** Chủ yếu Toán Tiểu học (lớp 1–5) và bài toán đố số học cơ bản.
- **Giấy phép sử dụng:** Repo khai báo **MIT License**, tuy nhiên phần dữ liệu crawl từ website bên thứ ba (như `vietjack.com`) tiềm ẩn rủi ro bản quyền nội dung gốc chưa được chủ sở hữu cấp phép mở.
- **Khả năng tải và xử lý:** Tải được qua Hugging Face nhưng cần làm sạch nhiều.
- **Ưu điểm:** Có sẵn tiếng Việt, định dạng bảng.
- **Hạn chế:**
  - Sai cấp học (Tiểu học, không phải THCS lớp 6–9).
  - Rủi ro pháp lý với phần nội dung crawl từ website giáo dục thương mại.
  - Không có cấu trúc knowledge card khái niệm/định lý.
- **Số lượng cards có thể trích xuất hợp lý:** 0 cards.
- **Quyết định:** **LOẠI BỎ** (không đạt tiêu chí cấp học và tính rõ ràng bản quyền gốc).

---

### Nguồn 5: Chương trình GDPT 2018 môn Toán (Thông tư 32/2018/TT-BGDĐT) — Khung tham chiếu

- **Tên nguồn:** Chương trình giáo dục phổ thông môn Toán (ban hành kèm Thông tư số 32/2018/TT-BGDĐT của Bộ Giáo dục và Đào tạo).
- **URL chính thức:** https://moet.gov.vn/ (văn bản quy phạm pháp luật công bố công khai).
- **Loại nội dung:** Khung chương trình, yêu cầu cần đạt và phân bổ 3 mạch kiến thức (Số & Đại số, Hình học & Đo lường, Thống kê & Xác suất) cho lớp 6–9.
- **Ngôn ngữ:** Tiếng Việt.
- **Phạm vi kiến thức:** Toàn bộ chương trình Toán THCS lớp 6–9.
- **Giấy phép sử dụng:** Văn bản quy phạm pháp luật của cơ quan nhà nước (theo Luật Sở hữu trí tuệ Việt Nam không thuộc đối tượng bảo hộ quyền tác giả — chỉ dùng tham khảo cấu trúc mạch kiến thức; **không** sao chép nội dung sách giáo khoa của các nhà xuất bản).
- **Khả năng tải và xử lý:** Tham khảo thủ công để định khung chủ đề và `curriculum_ref`.
- **Ưu điểm:** Bảo đảm phân bố chủ đề bám sát thực tế giảng dạy Toán THCS tại Việt Nam.
- **Hạn chế:** Chỉ là khung yêu cầu cần đạt, không có sẵn văn bản bài giảng chi tiết.
- **Số lượng cards áp dụng:** Dùng làm khung tham chiếu để tự biên soạn **16 cards bổ sung (`original_authored`)** cho các mảng kiến thức/ví dụ còn thiếu.
- **Quyết định:** **CHỌN làm khung tham chiếu chương trình** kết hợp với nguồn mở Wikipedia tiếng Việt.

---

## 3. Tổng hợp phương án xây dựng Corpus (50 Cards)

Dựa trên kết quả khảo sát, phương án kết hợp được chọn cho Giai đoạn 3:

| Loại nguồn (`source_type`) | Nguồn gốc | Giấy phép | Số lượng cards | Tỷ lệ |
|---|---|---|---:|---:|
| `adapted_open_source` | Wikipedia tiếng Việt (`vi.wikipedia.org`), biên soạn lại chuẩn hóa cho Toán THCS, kèm `source_url`, `source_page_id`, `source_revision_id` | CC BY-SA 4.0 | 34 | 68% |
| `original_authored` | Tự biên soạn mới bởi Tiểu nhóm C (tham chiếu khung Chương trình GDPT 2018 môn Toán THCS) | Project-internal (DT-08 Team C) | 16 | 32% |
| **Tổng cộng** | | | **50** | **100%** |

Phương án này bảo đảm:
- Đạt đúng tỷ lệ định hướng (25–35 cards từ nguồn mở hợp lệ + 15–25 cards tự biên soạn, tổng 40–60 cards).
- Minh bạch 100% về nguồn gốc và giấy phép trên từng knowledge card.
- Tách biệt hoàn toàn với `data/sample/sample_knowledge_cards.json` (24 cards mẫu của Giai đoạn 1) và không gây nhầm lẫn với dữ liệu chính thức của Nhóm A.

---

## 4. Rà soát Bản quyền, Attribution CC BY-SA 4.0 và Giới hạn Pháp lý

### 4.1. Kết quả kiểm tra 34 cards adapted từ Wikipedia tiếng Việt
- **Xác minh siêu dữ liệu nguồn:** 34/34 cards có đầy đủ `source_name`, `source_url`, `source_page_id`, `source_revision_id`, `source_permalink` (`https://vi.wikipedia.org/w/index.php?oldid=<revid>`), `retrieved_date` (`2027-01-01`), khớp 100% với bản chụp MediaWiki Action API.
- **Kiểm tra mức độ diễn đạt lại (chống sao chép nguyên văn):** Kiểm tra độ chồng lấp 5-gram giữa trường `content` của 34 cards với đoạn mở đầu (`extract`) bài Wikipedia tương ứng cho kết quả **trung bình 2.9% (0.029)**, **cao nhất 15.8% (0.158)** (`bm25_ari_02` — các cụm định nghĩa Toán học chuẩn). Nội dung thực sự được biên soạn/diễn đạt lại theo phạm vi THCS lớp 6–9, không sao chép nguyên văn.

### 4.2. Yêu cầu Attribution theo CC BY-SA 4.0 đã bổ sung
Theo giấy phép **Creative Commons Attribution-ShareAlike 4.0 International** (https://creativecommons.org/licenses/by-sa/4.0/), mỗi trong 34 card `adapted_open_source` đều được gắn đầy đủ các trường truy vết:
1. `source_name`: Tên bài viết nguồn trên Wikipedia tiếng Việt.
2. `attribution_authors`: `"Wikipedia contributors (Wikipedia tiếng Việt)"` (danh sách tác giả chi tiết lưu trong lịch sử phiên bản của bài viết nguồn).
3. `source_url` và `source_permalink`: URL bài viết chính thức và liên kết cố định tới đúng `revision_id` tại thời điểm tham chiếu.
4. `license` và `license_url`: `"CC BY-SA 4.0"` và `"https://creativecommons.org/licenses/by-sa/4.0/"`.
5. `adaptation_note`: Ghi chú rõ các thay đổi đã thực hiện (biên soạn, rút gọn theo phạm vi THCS lớp 6–9, chuẩn hóa công thức LaTeX/Unicode).
6. `retrieved_date`: Ngày truy xuất nguồn (`2027-01-01`).

### 4.3. Phân tách phạm vi ShareAlike và các điểm cần người phụ trách kiểm tra thêm
- **Phân tách rõ 2 nhóm trong corpus:**
  - **34 cards `adapted_open_source`** (có `license: "CC BY-SA 4.0"`): thuộc phạm vi điều chỉnh của điều khoản **ShareAlike** — nếu phân phối công khai các card này hoặc bản phái sinh từ chúng, cần giữ giấy phép CC BY-SA 4.0 (hoặc giấy phép tương thích) và duy trì attribution đầy đủ.
  - **16 cards `original_authored`** (có `license: "Project-internal (DT-08 Team C)"`): được biên soạn mới độc lập (tham chiếu khung Chương trình GDPT 2018), không phái sinh từ Wikipedia.
- **Các điểm CHƯA được thẩm định pháp lý hoàn toàn (không tự kết luận tuân thủ 100%):**
  1. **Tác động ShareAlike ở cấp độ tập hợp (Collection vs. Adaptation):** 34 cards CC BY-SA 4.0 và 16 cards tự biên soạn đang được lưu chung trong cùng file JSON `vn_math_bm25_corpus.json`. Nếu repository được công khai rộng rãi hoặc tái phân phối ngoài phạm vi học thuật nội bộ của Đề tài ĐT-08, người phụ trách nên cân nhắc áp dụng CC BY-SA 4.0 cho toàn bộ file corpus hoặc tách thành 2 file theo giấy phép để tránh mọi rủi ro diễn giải ShareAlike.
  2. **Trạng thái giấy phép chung của repository:** `README.md` hiện ghi nhận giấy phép repository là *"chưa xác định"*. Cần thống nhất giấy phép cấp repo với nhóm trước khi phát hành công khai.
  3. **Kiểm tra nội dung trích nguồn bậc hai trên Wikipedia:** Dù bài viết Wikipedia phát hành theo CC BY-SA 4.0, không thể tự động đảm bảo mọi đóng góp của cộng đồng trên Wikipedia không có tranh chấp bản quyền ngược dòng; hiện chỉ dựa trên trạng thái công khai của Wikipedia tại thời điểm `2027-01-01`.

