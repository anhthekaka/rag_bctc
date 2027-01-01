# rag-bctc — Ứng dụng RAG trong phân tích và giải thích BCTC doanh nghiệp

Dự án nghiên cứu khoa học (NCKH) xây dựng và đánh giá hệ thống **Retrieval-Augmented Generation (RAG)** kết hợp **Lớp Suy luận Tài chính (Financial Reasoning Layer — FRL)** nhằm phân tích, tính toán chỉ số và giải thích Báo cáo tài chính hợp nhất đã kiểm toán của 20 doanh nghiệp sản xuất tiêu dùng tại Việt Nam (giai đoạn 2021–2025, theo Thông tư 200/2014/TT-BTC).

> **Trạng thái hiện tại:** Bản checkpoint phục vụ báo cáo tiến độ (chưa chạy end-to-end với Docling, `bge-m3` và API LLM).

---

## 1. Mục tiêu & Câu hỏi nghiên cứu

Dự án hướng tới thực hiện **Nghiên cứu thành phần (Ablation Study)** có kiểm soát trên cùng nguồn dữ liệu và cấu hình sinh (`temperature = 0`), tập trung trả lời:

* **RQ1:** RAG có cải thiện độ chính xác so với LLM thuần khi trả lời câu hỏi về BCTC tiếng Việt không?
* **RQ2:** Phương pháp phân đoạn (Fixed-size vs. Section-aware vs. Table-aware) và truy xuất (Dense vs. Sparse BM25 vs. Hybrid RRF) nào phù hợp nhất với BCTC đa phương thức (văn bản + bảng biểu)?
* **RQ3:** Việc bổ sung **Lớp Suy luận Tài chính (FRL)** tính toán tất định bằng Python có cải thiện độ chính xác số học (`Numerical Accuracy`) cho các câu hỏi định lượng không?
* **RQ4:** Cơ chế trích dẫn bằng chứng (`page`, `section`, `source_id`) có nâng cao tính kiểm chứng và khả năng giải thích của câu trả lời không?

---

## 2. Cấu trúc thư mục

```text
rag-bctc/
├── README.md                    # Tài liệu hướng dẫn & trạng thái dự án
├── .env.example                 # Mẫu biến môi trường (KHÔNG commit file .env thật)
├── .gitignore                   # Chặn .env, .venv/, __pycache__/, data/, results/
├── requirements.txt             # Danh sách thư viện Python
├── config.yaml                  # Cấu hình đường dẫn, bge-m3, chunk/context, llm.model, winners
├── run.py                       # Giao diện CLI: ingest | index | ask | run | grid
├── src/
│   ├── __init__.py
│   ├── config.py                # Đọc config.yaml + .env, chuẩn hóa đường dẫn tuyệt đối
│   ├── schemas.py               # Pydantic schemas: Document, ParseStats, Chunk, Hit, FRLResult, DocMetadata
│   ├── llm.py                   # CachedLLM (temperature=0, retry, cache) & loads_json
│   ├── text_utils.py            # Chuẩn hóa Unicode NFC, tách từ underthesea, nhận diện báo cáo/alias
│   ├── parsing/
│   │   ├── ingest.py            # Quét PDF, tách metadata từ tên file -> manifest.jsonl
│   │   ├── parse.py             # Docling -> JSON (cache) + Markdown có marker trang
│   │   └── metadata.py          # LLM trích metadata đầu tài liệu, đối chiếu companies.csv
│   ├── chunking/
│   │   └── chunk.py             # Đọc Docling JSON -> block; chunker fixed | section | table
│   ├── indexing/
│   │   ├── embed.py             # bge-m3, CachedEmbedder (SQLite), token_counter
│   │   └── index.py             # LanceDB: chunks_fixed / chunks_section / chunks_table + cột tokens BM25
│   ├── retrieval/
│   │   ├── query_parser.py      # Tách ticker, năm và alias từ câu hỏi
│   │   ├── dense.py             # Truy xuất vector (Dense Search)
│   │   ├── sparse.py            # Truy xuất từ khóa (BM25)
│   │   └── hybrid.py            # RunSpec, RRF, lọc báo cáo, tách truy vấn, đóng gói context
│   ├── frl/
│   │   ├── formulas.json        # 12 công thức tài chính chuẩn hóa theo mã số Thông tư 200
│   │   ├── calculator.py        # Evaluator an toàn, kiểm đơn vị, bắt chia cho 0, lưu trace
│   │   ├── mapper.py            # Trích xuất biến số từ ngữ cảnh (đúng cột, đúng báo cáo BS/IS/CF)
│   │   └── prompts.py           # Prompt sinh câu trả lời 4 phần có bằng chứng
│   └── pipeline.py              # Định nghĩa run_specs (M1/M2/M3, R1–R6), Pipeline, score, render_answer
├── benchmark/
│   └── questions.example.jsonl  # Mẫu câu hỏi benchmark (gồm trường "split": "dev")
├── tests/
│   ├── conftest.py              # Cấu hình sys.path cho pytest
│   ├── test_frl.py              # 25/25 unit test ĐẠT (FRL)
│   └── test_offline.py          # 7 unit test đang cần rà soát
├── data/                        # KHÔNG commit lên GitHub
│   ├── raw/                     # PDF BCTC gốc (TICKER_FISCAL_YEAR_REPORT_TYPE_CONDITION.pdf)
│   ├── manifest/                # manifest.jsonl (tự sinh), companies.csv (gồm cột aliases ngăn cách bằng |)
│   ├── interim/
│   │   ├── docling_json/        # Cache kết quả parse Docling
│   │   ├── markdown/            # Markdown chuẩn hóa
│   │   ├── metadata/            # Metadata đã trích xuất
│   │   └── cache/               # Cache LLM và embedding
│   └── index/                   # Kho dữ liệu LanceDB
└── results/                     # Log kết quả các lần chạy thực nghiệm (KHÔNG commit)
```

> **Ghi chú dữ liệu danh mục:** Bảng `alias` được gộp trực tiếp vào `data/manifest/companies.csv` (cột `aliases`, ngăn cách bởi ký tự `|`) thay cho file `aliases.yaml`. Danh mục đã cập nhật bỏ mã `HNF` (thiếu báo cáo) và bổ sung `AGX`.

---

## 3. Lớp Suy luận Tài chính (FRL — 12 chỉ tiêu TT200)

Để tránh LLM tự tính nhẩm và gây ảo giác số học, các câu hỏi định lượng được chuyển qua **Python Sandbox** (`src/frl/calculator.py`) với 12 chỉ tiêu chuẩn hóa trong `src/frl/formulas.json`:

| STT | Nhóm | `indicator_id` | Chỉ tiêu | Mã số TT200 | Nguồn |
| --- | --- | --- | --- | --- | --- |
| 1 | Thanh khoản | `CURRENT_RATIO` | Hệ số thanh toán hiện hành | `100 / 310` | CĐKT |
| 2 | Thanh khoản | `QUICK_RATIO` | Hệ số thanh toán nhanh | `(100 - 140) / 310` | CĐKT |
| 3 | Cấu trúc vốn | `DEBT_RATIO` | Hệ số nợ | `300 / 270` | CĐKT |
| 4 | Cấu trúc vốn | `DEBT_TO_EQUITY` | Nợ phải trả / Vốn chủ sở hữu | `300 / 400` | CĐKT |
| 5 | Sinh lời | `GROSS_MARGIN` | Biên lợi nhuận gộp | `(20 / 10) * 100` | KQKD |
| 6 | Sinh lời | `ROS` | Biên lợi nhuận ròng (ROS) | `(60 / 10) * 100` | KQKD |
| 7 | Sinh lời | `ROA` | Tỷ suất sinh lời trên tài sản | `60 / TB(270) * 100` | KQKD + CĐKT |
| 8 | Sinh lời | `ROE` | Tỷ suất sinh lời trên VCSH | `60 / TB(400) * 100` | KQKD + CĐKT |
| 9 | Tăng trưởng | `REV_GROWTH_YOY` | Tăng trưởng doanh thu thuần | `(10_t - 10_{t-1}) / 10_{t-1} * 100` | KQKD (2 năm) |
| 10 | Tăng trưởng | `NP_GROWTH_YOY` | Tăng trưởng LNST | `(60_t - 60_{t-1}) / 60_{t-1} * 100` | KQKD (2 năm) |
| 11 | Dòng tiền | `CFO_TO_NP` | Chất lượng lợi nhuận (CFO/LNST) | `20 (LCTT) / 60 (KQKD)` | LCTT + KQKD |
| 12 | Biến động | `ABS_CHANGE` | Chênh lệch tuyệt đối khoản mục | Áp dụng cho `11, 22, 25, 26` | KQKD |

Đầu ra của FRL tuân thủ khung 4 phần: **Kết luận → Số liệu và phép tính → Giải thích → Nguồn bằng chứng**.

---

## 4. Cài đặt môi trường

```bash
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Windows (PowerShell / CMD):
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Tạo file biến môi trường từ mẫu và điền API key
cp .env.example .env
# (Windows CMD: copy .env.example .env)
```

Mở `config.yaml` và điền tên mô hình tại trường `llm.model` trước khi chạy các lệnh có gọi LLM.

---

## 5. Cách sử dụng (CLI)

Toàn bộ luồng chạy đi qua `run.py`:

```bash
# Quét PDF trong data/raw/ và sinh manifest.jsonl
python run.py ingest

# Phân đoạn và xây dựng chỉ mục LanceDB + BM25
python run.py index

# Hỏi thử 1 câu hỏi đơn lẻ
python run.py ask "..."

# Chạy một cấu hình mô hình trên tập benchmark
python run.py run

# Chạy lưới thực nghiệm Ablation Study
python run.py grid
```

Chạy kiểm thử tự động (offline):

```bash
python -m pytest tests
```

---

## 6. Trạng thái tiến độ & Việc cần làm tiếp

### Đã hoàn thành
* Dựng xong khung kiến trúc mã nguồn đầy đủ (`parsing`, `chunking`, `indexing`, `retrieval`, `frl`, `pipeline.py`, `run.py`).
* Hoàn thiện module **FRL** (`formulas.json`, `calculator.py`, `mapper.py`, `prompts.py`) với **25/25 unit test xanh** (`tests/test_frl.py`).
* Chuẩn hóa danh mục doanh nghiệp & alias trong `data/manifest/companies.csv`.
* Hoàn thiện đề xuất dàn ý/mục lục báo cáo nghiên cứu và phương án xây dựng benchmark.

### Tồn đọng đang xử lý & cần trao đổi
* **Kiểm thử offline:** `tests/test_offline.py` còn **7 test chưa qua** (đã xác định 1 lỗi do test grid không bật filter; 6 lỗi còn lại gồm 3 test chunker, test lặp header, test tách truy vấn và test M3 biên lợi nhuận gộp đang được rà soát).
* **Dữ liệu đầu vào PDF scan:** Khi pilot phát hiện toàn bộ file BCTC đầu vào trên Vietstock đều là **bản scan** (không có text-layer như giả định ban đầu). Các công cụ Tesseract cũ hiện tạm lưu ngoài nhánh checkpoint này; nhóm đang xin ý kiến giảng viên hướng dẫn về hướng xử lý OCR phù hợp.
* **Kiểm thử end-to-end:** Chưa chạy thực tế với **Docling**, **`bge-m3`** và **API LLM** (cần thực hiện trên môi trường tải được model và có API key).
* **Benchmark:** Đang chờ giảng viên góp ý về tính khả thi và hợp lý của 12 chỉ tiêu cùng phương án xây dựng bộ câu hỏi benchmark (theo hướng CFQA: sinh ứng viên 5 nhóm nhiệm vụ, chọn lọc và kiểm tra chéo có bằng chứng gốc).
#   r a g _ b c t c 
 
 
