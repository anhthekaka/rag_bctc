Ứng dụng RAG trong phân tích và giải thích BCTC doanh nghiệp
Dự án nghiên cứu khoa học (NCKH) xây dựng và đánh giá hệ thống Retrieval-Augmented Generation (RAG) kết hợp Lớp Suy luận Tài chính (Financial Reasoning Layer — FRL) nhằm phân tích, tính toán chỉ số và giải thích Báo cáo tài chính hợp nhất đã kiểm toán của 20 doanh nghiệp sản xuất tiêu dùng tại Việt Nam (giai đoạn 2021–2025, theo Thông tư 200/2014/TT-BTC).
Trạng thái hiện tại: Bản checkpoint phục vụ báo cáo tiến độ (chưa chạy end-to-end với Docling, bge-m3 và API LLM).

1. Mục tiêu & Câu hỏi nghiên cứu
Dự án hướng tới thực hiện Nghiên cứu thành phần (Ablation Study) có kiểm soát trên cùng nguồn dữ liệu và cấu hình sinh (temperature = 0), tập trung trả lời:
RQ1: RAG có cải thiện độ chính xác so với LLM thuần khi trả lời câu hỏi về BCTC tiếng Việt không?
RQ2: Phương pháp phân đoạn (Fixed-size vs. Section-aware vs. Table-aware) và truy xuất (Dense vs. Sparse BM25 vs. Hybrid RRF) nào phù hợp nhất với BCTC đa phương thức (văn bản + bảng biểu)?
RQ3: Việc bổ sung Lớp Suy luận Tài chính (FRL) tính toán tất định bằng Python có cải thiện độ chính xác số học (Numerical Accuracy) cho các câu hỏi định lượng không?
RQ4: Cơ chế trích dẫn bằng chứng (page, section, source_id) có nâng cao tính kiểm chứng và khả năng giải thích của câu trả lời không?
2. Cấu trúc thư mục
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

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Tạo file biến môi trường từ mẫu và điền API key
cp .env.example .env
# (Windows CMD: copy .env.example .env)
Mở config.yaml và điền tên mô hình tại trường llm.model trước khi chạy các lệnh có gọi LLM.5. Cách sử dụng (CLI)Toàn bộ luồng chạy đi qua run.py:# Quét PDF trong data/raw/ và sinh manifest.jsonl
python run.py ingest

# Phân đoạn và xây dựng chỉ mục LanceDB + BM25
python run.py index

# Hỏi thử 1 câu hỏi đơn lẻ
python run.py ask "..."

# Chạy một cấu hình mô hình trên tập benchmark
python run.py run

# Chạy lưới thực nghiệm Ablation Study
python run.py grid
Chạy kiểm thử tự động (offline):python -m pytest tests
