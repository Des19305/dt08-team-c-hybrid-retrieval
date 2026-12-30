# Thư mục dữ liệu

- `sample/`: dữ liệu mẫu phát triển nhỏ (`sample_knowledge_cards.json` — 24 knowledge cards Toán THCS lớp 6–9 phục vụ phát triển và kiểm thử nội bộ; **không phải** dữ liệu chính thức của Nhóm A). Có thể nạp qua `load_knowledge_cards("data/sample/sample_knowledge_cards.json")` (tự động chuẩn hoá về Canonical Internal Schema qua `src/adapters.py`).
- Dữ liệu thật dự kiến, do các nhóm khác bàn giao, **chưa có** trong repo:
  - `knowledge_cards.json` (nhóm A)
  - `vn_math_kg.graphml` (nhóm B)

Không commit file dữ liệu/model dung lượng lớn (xem `.gitignore`). Dữ liệu dùng trong unit test nhỏ vẫn được khai báo trực tiếp trong thư mục `tests/`.
