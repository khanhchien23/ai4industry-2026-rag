# AI4Industry 2026 — Offline Hybrid RAG & Small LLM System

Hệ thống hỏi đáp trắc nghiệm và tính toán kỹ thuật **100% Offline** cho cuộc thi **AI4Industry Challenge 2026** (HaUI & FISU Vietnam), xây dựng chuyên sâu trên giáo trình *Mạng Truyền Thông Công Nghiệp* (GS. Hoàng Minh Sơn, NXB KH&KT, 2006 — 271 trang).

---

## 1. Điểm nổi bật & Tuân thủ quy chế thi đấu

- **Tổng tham số ≤ 7B (tuân thủ tuyệt đối)**:
  - LLM suy luận: **`Qwen/Qwen3.5-4B`** (`4.0B`, chế độ `enable_thinking=False`)
  - Embedding tiếng Việt: **`AITeamVN/Vietnamese_Embedding_v2`** (`0.57B`, 1024-dim, Apache 2.0)
  - Cross-Encoder Reranker: **`AITeamVN/Vietnamese_Reranker`** (`0.57B`, Apache 2.0)
  - **Tổng cộng ≈ 5.14B tham số ≤ 7B**.
- **100% Offline khi thi đấu**: Không gọi bất kỳ Cloud API nào; toàn bộ chỉ mục FAISS/BM25 (~4.2 MB) đóng gói sẵn trong repo & Docker image; 3 model HuggingFace lưu cache cục bộ trong Docker volume `hf_cache` (bật `HF_HUB_OFFLINE=1` trong ngày thi).
- **Auto-Adaptive VRAM**: Tự động nhận diện GPU của server BTC khi khởi động container:
  - GPU **Ampere+ ≥ 14 GB VRAM** (L4, RTX 3090/4090, A100): chạy full **`bfloat16`** + Embedding/Reranker trên CUDA.
  - GPU **Turing/Pascal ≥ 14 GB VRAM** (Tesla T4, P100): tự chọn native **`float16`** Tensor Core (nhanh hơn 3–5× so với BF16 giả lập).
  - GPU **8–12 GB VRAM** (RTX 4060 8GB, RTX 3060 12GB): tự chuyển `Qwen/Qwen3.5-4B` sang **4-bit NF4** + Embedding CPU (~4.8 GB VRAM, không OOM).
- **Chống 100% lỗi 504 Gateway Timeout qua Reverse Proxy**: Giao diện Web dùng cơ chế **Async Job Polling** (`POST /api/jobs` → `GET /api/jobs/{job_id}`), mỗi HTTP request trả về `< 50 ms`, hoạt động mượt sau mọi proxy (Nginx, Cloudflare, Pinggy, domain tạm của BTC).
- **Hỗ trợ đủ 4 dạng câu hỏi thi đấu**: Trắc nghiệm 1 đáp án (`single_choice`), Chọn nhiều đáp án (`multi_select`), Đúng / Sai (`true_false`), và Câu hỏi tính toán (`CALCULATION` dùng AST-Safe Python Sandbox).

---

## 2. Kiến trúc hệ thống 4 tầng

```
[271 trang Markdown OCR]
        │
        ▼  Tầng 1 — Tiền xử lý bảo toàn 100% số liệu gốc (src/preprocessing/)
   book_clean.md (254 trang chính) + glossary_index.json (115 thuật ngữ) + corrections_extracted.json
        │
        ▼  Tầng 2 — Structure-Aware Parent-Child Chunking & Structured KB (src/chunking/)
   337 Parents | 791 Children (Tri-View: embed_text / bm25_text / llm_text)
   18 công thức chuẩn sách (formulas.json) | 12 hồ sơ chuẩn bus (protocol_matrix.json)
        │
        ▼  Tầng 3 — 5-Stage Option-Aware Hybrid Retrieval (src/retrieval/)
   Question Analyzer ─► Multi-Query Expansion (Glossary Aliases + Option Probes)
        ─► 3-Channel Hybrid RRF (FAISS Vietnamese_Embedding_v2 + BM25 Technical + Protocol Cards/Formulas)
        ─► Cross-Encoder Rerank (Vietnamese_Reranker)
        ─► Parent Expansion + Anti-Lost-in-the-Middle Context Packing
        │
        ▼  Tầng 4 — Dual-Path Reasoning & FastAPI Web App Port 9005 (src/reasoning/, src/tools/, src/app/)
   ├─ Path A (Tra cứu / So sánh / Phủ định / Đúng-Sai / Chọn nhiều): Loại trừ A/B/C/D + Strict JSON
   └─ Path B (Tính toán): Bơm công thức sách ─► LLM viết Python ─► AST-Safe Python Sandbox ─► Chốt đáp án
```

---

## 3. Kết quả kiểm định thực nghiệm (40 câu trên 5 chương sách)

Đánh giá đối kháng công bằng trên cùng bộ [benchmark_40q.jsonl](data/eval/benchmark_40q.jsonl) (40 câu bao phủ cả 5 chương, gồm 10 câu tính toán, 5 câu bảng, 4 câu so sánh đa chuẩn, 4 câu bẫy phủ định, 4 câu chọn nhiều, 2 câu Đúng/Sai) trên **GPU Tesla T4 (Kaggle)**:

| Chỉ số (cùng 40 câu, cùng Retrieval) | `Qwen/Qwen3-4B-Instruct-2507` | **`Qwen/Qwen3.5-4B` (no-thinking)** |
| :--- | :---: | :---: |
| **Retrieval Recall (đúng trang sách)** | **40/40 (100.0%)** | **40/40 (100.0%)** |
| **Python Sandbox chạy thành công** | **11/11 (100.0%)** | **11/11 (100.0%)** |
| **Accuracy (trước bản vá cắt JSON)** | 34/40 (85.0%) | **34/40 (85.0%)** |
| **Độ trễ E2E trung bình / P95** | 50.1s / 85.4s | **35.1s / 53.9s *(nhanh hơn 30%)*** |
| **Peak VRAM (`float16`)** | 12.52 GB | **9.38 GB *(tiết kiệm 25% VRAM)*** |

> **Cải tiến sau vòng benchmark A/B** (đã tích hợp vào mã nguồn hiện tại):
> - Phân tích log cho thấy 5/6 câu sai của `Qwen/Qwen3.5-4B` là do output viết quá dài vượt trần `max_new_tokens=512` làm cắt cụt JSON trước `"final_answer"`.
> - Đã siết prompt ngắn gọn (trích dẫn ≤ 25 từ, mỗi phương án ≤ 12 từ), nâng `max_new_tokens` lên `640` (Path A) / `512` (Path B Verdict), bổ sung 1-shot chống bẫy phủ định và định tuyến `"Theo Bảng X.Y"` trực tiếp qua Path A.

---

## 4. Cấu trúc thư mục dự án

```text
.
├── configs/
│   ├── prompts.yaml                  # TOÀN BỘ prompt gửi cho LLM (sửa prompt ở đây, không sửa code)
│   ├── rag.yaml                      # Chạy local máy 8GB VRAM (Ollama qwen2.5:3b)
│   ├── rag_docker_qwen35.yaml        # Production chuẩn BTC (Qwen/Qwen3.5-4B Auto-VRAM)
│   └── rag_kaggle_qwen35.yaml        # Chạy benchmark trên GPU Kaggle
├── data/
│   ├── preprocessed/                 # book_clean.md, glossary_index.json, corrections_extracted.json
│   ├── chunked/                      # parents.jsonl (337), children.jsonl (791), formulas.json (18), protocol_matrix.json (12)
│   └── eval/
│       ├── benchmark_40q.jsonl       # Bộ đề kiểm định 40 câu đã kiểm chứng toán học
│       └── kaggle_out/               # Báo cáo đối kháng A/B (ab_comparison_40q.md/.json)
├── indices/                          # Chỉ mục tĩnh build sẵn (FAISS IndexFlatIP + BM25Okapi + structured_lookup)
├── kaggle/
│   ├── kaggle_serve_ui.py            # Mở Web UI + Qwen3.5-4B trực tiếp trên GPU Kaggle
│   ├── kaggle_eval_qwen35.py         # Script chạy benchmark A/B headless qua Kaggle CLI
│   └── kernel-metadata.json
├── scripts/
│   ├── ask.py                        # CLI hỏi đáp 1 câu
│   ├── check_prompts.py              # Kiểm tra / xem trước configs/prompts.yaml (không cần GPU)
│   ├── test_rag_e2e.py               # Chạy benchmark 12 câu hoặc --benchmark 40 câu
│   ├── build_benchmark_40q.py        # Tạo & kiểm chứng số học bộ 40 câu
│   ├── benchmark_ab_models.py        # Chấm đối kháng A/B 2 model cùng Retrieval
│   ├── publish_dockerhub.ps1         # Build + Push Docker Hub + tự cập nhật docker-compose.yml nộp BTC
│   └── run_kaggle_eval.ps1           # Đẩy Dataset/Kernel & kéo báo cáo từ Kaggle CLI
├── src/
│   ├── preprocessing/preprocess_pages.py
│   ├── chunking/{build_chunks.py, build_structured_kb.py}
│   ├── retrieval/{tokenizer.py, build_index.py, retriever.py}
│   ├── tools/python_sandbox.py       # AST-Safe Python Sandbox (timeout 2s, chặn import/IO/dunder)
│   ├── reasoning/{llm_client.py, rag_pipeline.py, prompts.py}  # prompts.py: nạp/kiểm tra prompt + ghi debug
│   └── app/{server.py, static/index.html}  # FastAPI + Web UI 100% offline (Port 9005)
├── Dockerfile
├── docker-compose.yml                # File triển khai nộp BTC (Port 9005)
├── docker-compose.local-ollama.yml   # Override test Docker local với Ollama 8GB VRAM
└── pyproject.toml
```

### Sửa & debug prompt

- Mọi prompt nằm trong [`configs/prompts.yaml`](configs/prompts.yaml) (biến dạng `${question}`; đầu file có sơ đồ prompt nào dùng ở nhánh nào).
- Sau khi sửa: `python scripts/check_prompts.py` (báo lỗi nếu sai tên biến / thiếu mục), `--show user.logprob` để xem prompt đã điền dữ liệu mẫu.
- Xem prompt THẬT của từng câu hỏi: chạy server với `RAG_DEBUG_PROMPTS=1` → mỗi câu một thư mục trong `logs/prompts/`
  (`00_cau_hoi.md`, từng bước gọi LLM `01_...md` gồm system/user/phần viết sẵn/kết quả/xác suất, `99_ket_qua.json`).
- `RAG_PROMPTS_HOT_RELOAD=1`: sửa `prompts.yaml` là câu hỏi kế tiếp dùng prompt mới, không phải nạp lại model
  (file sửa hỏng thì server giữ prompt cũ và in lỗi).

---

## 5. Hướng dẫn cài đặt & sử dụng

### Kịch bản 1 — Triển khai lên Server GPU của BTC (Port `9005`)

#### Bước 1.1: Build & Push Docker Image lên Docker Hub (chạy trên máy đội thi)
```powershell
docker login
.\scripts\publish_dockerhub.ps1 -DockerHubUser "<username_dockerhub>" -Tag "v1"
```
Script tự động build image, push lên Docker Hub và cập nhật file `docker-compose.yml` trỏ trực tiếp tới `image: <username_dockerhub>/ai4industry-rag:v1`.

#### Bước 1.2: BTC triển khai trên Server GPU (chỉ 1 file `docker-compose.yml`)
BTC chỉ cần đặt duy nhất file `docker-compose.yml` lên server GPU và chạy:
```bash
docker-compose up -d
```
- Lần đầu khởi động (~3–5 phút): tự pull image, tải & lưu cache 3 model vào volume `hf_cache`, mở cổng **`9005`**.
- Kiểm tra trạng thái sẵn sàng: `curl http://localhost:9005/health` (trả về `"status": "ready"`).
- **Chuyển sang chế độ 100% Offline ngày thi**: Đổi `HF_HUB_OFFLINE=1` trong `docker-compose.yml` rồi chạy lại `docker-compose up -d`.

---

### Kịch bản 2 — Chạy phát triển trên máy cá nhân 8GB VRAM (không cần Docker)

Yêu cầu: Python 3.10+, [`uv`](https://docs.astral.sh/uv/), và [Ollama](https://ollama.com/) (`qwen2.5:3b` chỉ tốn ~4.4 GB VRAM chung với Reranker).

```powershell
# 1. Cài môi trường độc lập bằng uv
uv sync --python 3.10

# 2. Kéo model LLM nhẹ cho máy 8GB VRAM
ollama pull qwen2.5:3b

# 3. Chạy Web App ngay tại http://localhost:9005
uv run uvicorn src.app.server:app --host 0.0.0.0 --port 9005
```

Hoặc hỏi trực tiếp bằng CLI:
```powershell
uv run python scripts/ask.py --config configs/rag.yaml `
  --question "Chuẩn 10BASE-T sử dụng loại cáp nào và chiều dài tối đa của mỗi đoạn cáp là bao nhiêu?" `
  --a "Cáp đồng trục mỏng, 185 m" --b "Cáp xoắn cặp, 100 m" --c "Cáp quang, 2000 m" --d "Cáp đồng trục dày, 500 m"
```

*(Nếu muốn chạy bằng Docker trên máy cá nhân 8GB kết hợp Ollama host)*:
```powershell
docker compose -f docker-compose.yml -f docker-compose.local-ollama.yml up -d --build
```

---

### Kịch bản 3 — Chạy & test trực tiếp `Qwen/Qwen3.5-4B` trên GPU Kaggle

#### 3A. Chạy benchmark tự động 40 câu không cần mở Notebook (Kaggle CLI)
```powershell
.\scripts\run_kaggle_eval.ps1 -Action push
.\scripts\run_kaggle_eval.ps1 -Action status
.\scripts\run_kaggle_eval.ps1 -Action pull
```

#### 3B. Dựng Web UI chạy trên GPU Kaggle & mở link public test bằng trình duyệt
1. Cập nhật gói kit lên Kaggle Dataset:
   ```powershell
   .\scripts\run_kaggle_eval.ps1 -Action stage
   kaggle datasets version -p .kaggle_stage -m "update"
   ```
2. Tạo Notebook Kaggle, bật **Session options → Accelerator: GPU T4 x2 (hoặc P100)** + **Internet: On**, gắn Input Dataset `ai4industry-rag-kit`.
3. Chạy script khởi động server (`uvicorn src.app.server:app --port 9005` với `configs/rag_docker_qwen35.yaml`) và mở tunnel qua `ssh -p 443 -o StrictHostKeyChecking=no -R0:127.0.0.1:9005 qr@a.pinggy.io` để lấy link HTTPS public.

---

### Kịch bản 4 — Tái tạo lại dữ liệu & chỉ mục từ đầu (tùy chọn)

Bộ `data/preprocessed/`, `data/chunked/` và `indices/` đã được build sẵn trong repo. Nếu muốn chạy lại từ đầu:
```powershell
uv run python src/preprocessing/preprocess_pages.py
uv run python src/chunking/build_chunks.py
uv run python src/chunking/build_structured_kb.py
uv run python -m src.retrieval.build_index --config configs/rag.yaml
```

---

## 6. REST API Endpoints (Port `9005`)

| Method | Endpoint | Mô tả |
| :--- | :--- | :--- |
| `GET` | `/` | Giao diện Web thi đấu 100% offline (có nút **Tự tách A/B/C/D**, 4 câu mẫu, lịch sử phiên) |
| `GET` | `/health` | Trạng thái hệ thống (`ready`/`loading`/`error`), model LLM, GPU & VRAM, số chunks |
| `POST` | `/api/jobs` | Tạo job suy luận bất đồng bộ (trả về `{job_id}` ngay `< 10 ms`, chống 504 proxy timeout) |
| `GET` | `/api/jobs/{job_id}` | Lấy trạng thái (`queued`/`running`/`done`/`error`) và kết quả RAG đầy đủ |
| `POST` | `/api/ask` | Trả lời đồng bộ 1 câu hỏi (cho script tự động) |
| `POST` | `/api/batch` | Chấm hàng loạt nhiều câu hỏi theo mảng JSON |

Ví dụ payload `POST /api/ask` hoặc `POST /api/jobs`:
```json
{
  "question": "Chuẩn 10BASE-T sử dụng loại cáp nào và chiều dài tối đa của mỗi đoạn cáp là bao nhiêu?",
  "options": {
    "A": "Cáp đồng trục mỏng, 185 m",
    "B": "Cáp xoắn cặp, 100 m",
    "C": "Cáp quang, 2000 m",
    "D": "Cáp đồng trục dày, 500 m"
  },
  "answer_format": "auto"
}
```
