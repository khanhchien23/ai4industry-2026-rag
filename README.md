# AI4Industry 2026 — HaUI.HyperNova: RAG offline trả lời trắc nghiệm

Hệ thống trả lời câu hỏi trắc nghiệm và câu hỏi tính toán, chạy hoàn toàn offline, cho cuộc thi
**AI4Industry Challenge 2026**. Kiến thức lấy từ giáo trình *Mạng Truyền Thông Công Nghiệp*
(Hoàng Minh Sơn, NXB KH&KT, 2006).

Hệ thống chạy trong 1 container Docker (cổng **9005**), gồm giao diện web và REST API.

---

## 1. Tóm tắt

| Thành phần | Lựa chọn |
|---|---|
| LLM | `Qwen/Qwen3.5-4B` (đọc được ảnh, mặc định không bật thinking) |
| Embedding | `AITeamVN/Vietnamese_Embedding_v2` (0.57B) |
| Reranker | `AITeamVN/Vietnamese_Reranker` (0.57B) |
| Tổng tham số | ≈ 5.1B, dưới giới hạn 7B |
| Dạng câu hỏi | 1 đáp án, chọn nhiều đáp án, Đúng/Sai, tính toán; nhập text, ảnh hoặc PDF |
| Thời gian mục tiêu | ~2–3 s với câu tra cứu rõ ràng, < 7 s với câu khó hoặc tính toán |

- **Offline khi thi:** không gọi API ngoài. Chỉ mục FAISS/BM25 đã build sẵn và nằm trong image.
  Model tải từ HuggingFace ở lần chạy đầu, lưu trong volume `hf_cache`. Sau đó đặt `HF_HUB_OFFLINE=1`.
- **Tự thích nghi theo GPU:**
  - GPU ≥ 14 GB: chạy bf16/fp16 (fp16 trên T4).
  - GPU 8–12 GB: tự chuyển LLM sang 4-bit NF4.
- **Chọn đáp án bằng xác suất (logprob):** model không viết JSON dài, mà chấm xác suất trực tiếp cho
  từng phương án A/B/C/D, Đúng/Sai, hoặc từng phương án trong câu chọn nhiều đáp án.

---

## 2. Kiến trúc

```
Giáo trình (OCR, 271 trang)
   │  src/preprocessing/  — làm sạch, giữ nguyên số liệu, tách bảng thuật ngữ và mục đính chính
   ▼
Kho tri thức
   │  src/chunking/       — chia đoạn cha–con theo cấu trúc sách:
   │                         337 đoạn cha / 791 đoạn con (579 văn bản, 127 hình có câu ngữ cảnh, 45 bảng, 28 công thức + thẻ chuẩn bus)
   │                         18 công thức chuẩn (formulas.json), 12 hồ sơ chuẩn bus (protocol_matrix.json)
   ▼
Truy xuất               src/retrieval/retriever.py
   │  Phân tích câu hỏi (loại câu, phủ định, tham chiếu hình/bảng, tính toán)
   │  → mở rộng truy vấn (từ đồng nghĩa + từng phương án)
   │  → FAISS + BM25 + thẻ chuẩn/công thức, gộp bằng RRF
   │  → rerank bằng cross-encoder → đóng gói ngữ cảnh theo đoạn con, kèm số trang
   │  Câu chọn nhiều / phủ định / so sánh / phương án dài: tìm bằng chứng riêng cho TỪNG phương án
   ▼
Suy luận                src/reasoning/rag_pipeline.py
   ├─ Nhánh A (tra cứu, so sánh, phủ định, Đúng/Sai, chọn nhiều):
   │     chấm xác suất các phương án; chế độ "auto" chỉ phân tích thêm khi độ tin cậy thấp và còn thời gian
   └─ Nhánh B (tính toán):
         B0  CRC / nhồi bit / parity đủ dữ liệu → giải thẳng (fast_calc.py), không gọi LLM
         B1  LLM viết mã Python ngắn (≤ 6 dòng) theo công thức trong sách
         B2  chạy trong sandbox an toàn (src/tools/python_sandbox.py); kết quả khớp đúng 1 phương án → trả lời luôn
         B3  nếu không khớp: chấm xác suất các phương án, có kèm kết quả Python
   ▼
FastAPI + giao diện web    src/app/   (cổng 9005)
```

**Các kỹ thuật giúp chạy nhanh:**
- Chấm câu nhiều bước tái dùng KV-cache, nên prompt dài chỉ phải đọc 1 lần.
- Câu tra cứu có tài liệu khớp rõ ràng thì rerank ít ứng viên hơn và dùng ngữ cảnh ngắn hơn.
- Nhánh tính toán dùng ngữ cảnh ngắn (~900 token).
- Mỗi câu có ngân sách thời gian 7 s. Nếu không còn đủ thời gian thì bỏ bước phân tích thêm.

Mỗi câu trả lời kèm `timings_ms` và `stages` (thời gian, số token của từng bước) để tiện đo.

---

## 3. Kết quả đo

**Truy xuất** (không phụ thuộc LLM):
- `benchmark_40q`: 40/40 câu có ngữ cảnh chạm đúng trang sách kỳ vọng.
- Tỉ lệ phương án có bằng chứng trong ngữ cảnh: 74,7% → **93,3%** sau khi bật tìm theo từng phương án.

**Thời gian end-to-end**, đo trên máy dev với Qwen3.5-0.8B 4-bit, RTX 3050 4 GB, 99 câu.
Số liệu này chỉ để so sánh tốc độ, không phản ánh độ chính xác của 4B:

| Loại câu | Thời gian |
|---|---|
| CRC / nhồi bit / parity | 0,6–0,9 s |
| Tính toán khác (trung vị) | ~3,7 s |
| Tra cứu rõ ràng | 1,6–3,5 s |
| Cả bộ 99 câu | trung bình 4,45 s, chậm nhất 7,4 s |

Độ chính xác của `Qwen3.5-4B` được đo trên GPU Kaggle. Xem mục 5.3 và báo cáo trong `data/eval/kaggle_out/`.

---

## 4. Cấu trúc thư mục

```text
.
├── configs/
│   ├── prompts.yaml              # TOÀN BỘ prompt gửi cho LLM (sửa prompt ở đây, không sửa code)
│   ├── rag_docker_qwen35.yaml    # Cấu hình chạy thi (Docker, Qwen3.5-4B, tự chọn theo VRAM)
│   ├── rag_kaggle_qwen35.yaml    # Cấu hình chạy trên GPU Kaggle
│   └── rag.yaml                  # Chạy local với Ollama (qwen2.5:3b)
├── data/
│   ├── preprocessed/             # book_clean.md, glossary_index.json, corrections_extracted.json
│   ├── chunked/                  # parents.jsonl, children.jsonl, formulas.json, protocol_matrix.json
│   └── eval/
│       ├── benchmark_40q.jsonl         # 40 câu phủ 5 chương (có trang kỳ vọng)
│       ├── multi_topic_20q.jsonl       # 20 câu nhiều chủ đề (có từ khóa bằng chứng cho từng phương án)
│       ├── calc_figure_hard_39q.jsonl  # 39 câu tính toán / liên quan hình / câu khó
│       └── kaggle_out/                 # Báo cáo chạy trên Kaggle
├── indices/                      # FAISS + BM25 + structured_lookup (build sẵn)
├── kaggle/                       # Script chạy đánh giá và mở giao diện trên GPU Kaggle
├── scripts/
│   ├── ask.py                    # Hỏi 1 câu từ dòng lệnh
│   ├── eval_option_coverage.py   # Đo truy xuất / độ chính xác / thời gian theo từng bước, A/B bật–tắt tính năng
│   ├── test_rag_e2e.py           # Chạy bộ benchmark end-to-end
│   ├── check_prompts.py          # Kiểm tra configs/prompts.yaml (không cần GPU)
│   ├── dev_ui_demo.py            # Chạy thử giao diện trên máy yếu (BM25 + model nhỏ)
│   ├── benchmark_ab_models.py, build_benchmark_40q.py
│   ├── publish_dockerhub.ps1, run_kaggle_eval.ps1
├── src/
│   ├── preprocessing/            # Tiền xử lý trang OCR
│   ├── chunking/                 # Chia đoạn cha–con + kho tri thức có cấu trúc
│   ├── retrieval/                # tokenizer, build_index, retriever
│   ├── reasoning/                # rag_pipeline, llm_client, fast_calc, prompts
│   ├── tools/python_sandbox.py   # Sandbox Python (kiểm tra AST, chặn import/IO, timeout)
│   └── app/                      # server.py (FastAPI), input_parser.py (tách đề/ảnh/PDF), static/index.html
├── Dockerfile                    # Khóa đúng phiên bản thư viện đã test (transformers 5.27.1, ...)
├── docker-compose.yml            # File nộp BTC
├── docker-compose.local-ollama.yml
├── BUILD_PUSH_DOCKER.md          # Hướng dẫn build & push image
└── DEPLOY_BTC.md                 # Hướng dẫn triển khai + API cho BTC
```

---

## 5. Cách chạy

### 5.1. Triển khai thi đấu bằng Docker (cổng 9005)

```bash
docker network create tunnel-net     # chỉ khi máy chưa có network này (server BTC đã có sẵn)
docker compose pull                  # tải image khanhchien/ai4industry-rag:v5
docker compose up -d                 # GPU 0
docker compose logs -f               # chờ dòng "SẴN SÀNG"
curl http://localhost:9005/health    # "status": "ready"
```
- Chọn GPU khác: `GPU_ID=1 docker compose up -d`.
- Container tham gia network ngoài `tunnel-net` với alias `haui-hypernova-ai4i-9005`.
- Lần đầu cần Internet để tải model (~14 GB vào volume `hf_cache`). Sau đó đặt `HF_HUB_OFFLINE=1` trong
  `docker-compose.yml` để chạy offline.

Chi tiết cho BTC: [DEPLOY_BTC.md](DEPLOY_BTC.md). Build và push image mới: [BUILD_PUSH_DOCKER.md](BUILD_PUSH_DOCKER.md).

### 5.2. Chạy trên máy cá nhân (không Docker)

Yêu cầu: Python 3.10+, [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --python 3.10
# Cách 1: Ollama (configs/rag.yaml, qwen2.5:3b)
ollama pull qwen2.5:3b
RAG_CONFIG_PATH=configs/rag.yaml uv run uvicorn src.app.server:app --host 0.0.0.0 --port 9005
# Cách 2: Qwen3.5-4B qua transformers (cần GPU ≥ 8 GB)
RAG_CONFIG_PATH=configs/rag_docker_qwen35.yaml uv run uvicorn src.app.server:app --host 0.0.0.0 --port 9005
```

Hỏi 1 câu từ dòng lệnh:
```bash
uv run python scripts/ask.py --config configs/rag.yaml \
  --question "Chuẩn 10BASE-T sử dụng loại cáp nào và chiều dài tối đa của mỗi đoạn cáp là bao nhiêu?" \
  --a "Cáp đồng trục mỏng, 185 m" --b "Cáp xoắn cặp, 100 m" --c "Cáp quang, 2000 m" --d "Cáp đồng trục dày, 500 m"
```

Máy yếu (GPU ~4 GB), chỉ để thử giao diện: `python scripts/dev_ui_demo.py`.

### 5.3. Đánh giá trên GPU Kaggle

Tải bộ kit (code + dữ liệu + chỉ mục) lên Kaggle Dataset, bật GPU T4 và Internet, rồi chạy:
```bash
python scripts/eval_option_coverage.py --config configs/rag_kaggle_qwen35.yaml --with-llm --toggle none --think auto \
  --questions data/eval/calc_figure_hard_39q.jsonl data/eval/multi_topic_20q.jsonl data/eval/benchmark_40q.jsonl \
  --out data/eval/kaggle_out/speed.json
```
Kết quả in độ chính xác, thời gian trung vị và chậm nhất theo nhóm câu, thời gian từng bước, và 5 câu chậm nhất.
So sánh bật/tắt một tính năng: `--toggle per_option` hoặc `--toggle fast_lookup`.
Mở giao diện trên Kaggle: `kaggle/kaggle_serve_ui.py`.

### 5.4. Build lại dữ liệu và chỉ mục (tùy chọn)

`data/preprocessed/`, `data/chunked/` và `indices/` đã có sẵn. Chỉ chạy lại khi sửa dữ liệu nguồn:
```bash
uv run python src/preprocessing/preprocess_pages.py
uv run python src/chunking/build_chunks.py
uv run python src/chunking/build_structured_kb.py
uv run python -m src.retrieval.build_index --config configs/rag_docker_qwen35.yaml
```

---

## 6. REST API (cổng 9005)

| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/` | Giao diện web: 1 ô nhập đề (nhiều câu), đính kèm ảnh/PDF, chọn chế độ suy luận |
| `GET` | `/health` | Trạng thái (`loading`/`ready`/`error`), model, GPU |
| `POST` | `/api/ask_text` | Gửi đề dạng text (+ ảnh/PDF base64), nhận đáp án đồng bộ |
| `POST` | `/api/submit` | Như trên nhưng gửi dạng form, trả `job_id` cho từng câu |
| `POST` | `/api/jobs` · `GET` `/api/jobs/{job_id}` | Chạy bất đồng bộ rồi hỏi kết quả (tránh timeout qua proxy) |
| `POST` | `/api/ask` | Dạng cũ: `{"question", "options", "answer_format"}` |
| `POST` | `/api/batch` | Nhiều câu dạng cũ trong 1 lần gọi |

Ví dụ:
```bash
curl -X POST http://localhost:9005/api/ask_text -H "Content-Type: application/json" -d '{
  "text": "Câu 1. (Chọn 1 đáp án) Số trạm tối đa trong một đoạn RS-485 không cần bộ lặp là bao nhiêu?\nA. 16\nB. 32\nC. 64\nD. 126",
  "answer_format": "auto", "thinking": "auto"}'
```
`results[i]` gồm:
- `final_answer`: `"B"`, `["A","C"]` hoặc `"Đúng"`/`"Sai"`.
- `confidence`, `option_probs`, `evidence`, `retrieved_pages`.
- `answer_mode`: `logprob`, `bit_solver` hoặc `python_match`.
- `timings_ms` và `stages`.

Chế độ suy luận (`thinking`):
- `fast`: chỉ chấm xác suất.
- `auto` (mặc định): chỉ phân tích thêm khi chưa chắc chắn.
- `think`: luôn phân tích.
- `deep`: bật thinking của Qwen.

---

## 7. Cấu hình và biến môi trường

| Biến | Tác dụng |
|---|---|
| `RAG_CONFIG_PATH` | File cấu hình (mặc định trong Docker: `configs/rag_docker_qwen35.yaml`) |
| `RAG_WARMUP=1` | Chạy 1 câu khởi động trước khi báo `ready` |
| `RAG_PER_OPTION=0/1` | Tắt/bật tìm bằng chứng cho từng phương án |
| `RAG_FAST_LOOKUP=0/1` | Tắt/bật rút gọn ngữ cảnh cho câu tra cứu rõ ràng |
| `RAG_SCORE_KV_CACHE=0/1` | Tắt/bật tái dùng KV-cache khi chấm nhiều bước |
| `RAG_CALC_DIRECT=0/1` | Tắt/bật "kết quả Python khớp 1 phương án thì trả lời luôn" |
| `RAG_DEBUG_PROMPTS=1` | Ghi prompt thật của từng câu vào `logs/prompts/` |
| `RAG_PROMPTS_HOT_RELOAD=1` | Sửa `configs/prompts.yaml` có hiệu lực ngay ở câu kế tiếp, không nạp lại model |

Các ngưỡng thời gian nằm trong mục `reasoning:` của file cấu hình: `calc_time_budget_seconds`,
`auto_time_budget_seconds`, `calc_context_tokens`, `calc_code_max_tokens`.

**Sửa prompt:**
1. Sửa trong [`configs/prompts.yaml`](configs/prompts.yaml). Đầu file có sơ đồ prompt nào dùng ở bước nào.
2. Chạy `python scripts/check_prompts.py` để kiểm tra tên biến và mục bị thiếu.
3. Xem prompt đã điền dữ liệu mẫu bằng `--show user.logprob`.
