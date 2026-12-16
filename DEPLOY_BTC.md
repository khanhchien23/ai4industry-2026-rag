# Hướng dẫn triển khai — HaUI.HyperNova (AI4Industry Challenge 2026)

Hệ thống hỏi đáp trắc nghiệm trên giáo trình *Mạng Truyền Thông Công Nghiệp* (Hoàng Minh Sơn, 2006).
Chạy bằng 1 container Docker, cổng **9005**, gồm giao diện web + API.

## 1. Yêu cầu máy chủ

| Thành phần | Yêu cầu |
|---|---|
| GPU | NVIDIA, **≥ 14 GB VRAM** (T4 16 GB, L4, A10, A100…). GPU 8–12 GB: hệ thống tự chuyển sang 4-bit |
| Driver / Docker | NVIDIA driver + **NVIDIA Container Toolkit**, Docker có `docker compose` |
| Ổ đĩa trống | ~30 GB (image ~9 GB + model ~14 GB) |
| RAM | ≥ 16 GB |
| Mạng | **Lần chạy đầu cần Internet** tới `huggingface.co` để tải model. Các lần sau có thể chạy offline |

Kiểm tra GPU dùng được trong Docker:
```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## 2. Khởi chạy

```bash
docker compose pull          # tải image khanhchien/ai4industry-rag:v5
docker compose up -d          # khởi động (GPU 0)
docker compose logs -f        # theo dõi quá trình tải model / khởi động
```
- Container tham gia network ngoài `tunnel-net` (alias `haui-hypernova-ai4i-9005`); network này phải có sẵn
  trên máy chủ (`docker network create tunnel-net` nếu chạy thử ở máy khác).
- Chọn GPU khác GPU 0: `GPU_ID=1 docker compose up -d`.

Lần đầu mất khoảng **10–20 phút** (tải ~14 GB model + nạp lên GPU + chạy khởi động). Khi log hiện
`[AI4Industry Server] SẴN SÀNG ...` là dùng được. Kiểm tra:

```bash
curl http://localhost:9005/health
```
Kết quả cần có `"status": "ready"`. Trường `llm.supports_vision: true` nghĩa là chức năng đọc ảnh đã bật.

**Giao diện web:** mở `http://<địa-chỉ-server>:9005`.

### Chạy offline sau lần đầu
Model đã được lưu trong volume `hf_cache`. Sửa trong `docker-compose.yml`: `HF_HUB_OFFLINE=1`, rồi:
```bash
docker compose up -d
```

## 3. Cách dùng giao diện
- Dán đề vào **1 ô text** (câu hỏi + phương án A/B/C/D trong cùng nội dung). Dán được nhiều câu một lúc
  theo dạng `Câu 1. (Chọn 1 đáp án) ...`, `(Chọn nhiều đáp án)`, `(Đúng/sai)`.
- Có thể đính kèm **ảnh** (kéo-thả, chọn file, hoặc Ctrl+V) và **file PDF đề thi** (PDF có lớp chữ).
- Chọn **chế độ suy luận**: ⚡ Nhanh · 🤖 Tự động (chỉ suy nghĩ khi không chắc) · 🧠 Phân tích · 🧠🧠 Suy nghĩ sâu.

## 4. API

### `POST /api/ask_text` — gửi đề, nhận đáp án (đồng bộ, JSON)
```bash
curl -X POST http://localhost:9005/api/ask_text \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Câu 1. (Chọn 1 đáp án) Số trạm tối đa trong một đoạn RS-485 không cần bộ lặp là bao nhiêu?\nA. 16\nB. 32\nC. 64\nD. 126",
    "answer_format": "auto",
    "thinking": "auto",
    "images_base64": [],
    "pdf_base64": null
  }'
```
| Trường | Ý nghĩa |
|---|---|
| `text` | Đề thi: 1 hoặc nhiều câu, phương án nằm trong text |
| `answer_format` | `auto` (mặc định) \| `single_choice` \| `multi_select` \| `true_false` |
| `thinking` | `fast` \| `auto` \| `think` \| `deep` |
| `images_base64` | Danh sách ảnh base64 (tối đa 10) |
| `pdf_base64` | File PDF base64 |

Kết quả: `results[i].final_answer` là đáp án (`"B"`, `["A","C"]`, hoặc `"Đúng"`/`"Sai"`), kèm
`confidence`, `option_probs`, `evidence`, `retrieved_pages`, `timings_ms`.

### Các API khác
| API | Mô tả |
|---|---|
| `GET /health` | Trạng thái hệ thống |
| `POST /api/submit` | Giống `ask_text` nhưng gửi dạng form (`text`, `answer_format`, `thinking`, `files[]`), trả `job_id` cho từng câu |
| `GET /api/jobs/{job_id}` | Lấy kết quả một câu đã gửi qua `/api/submit` |
| `POST /api/ask` | Dạng cũ: `{"question": "...", "options": {"A": "...", ...}, "answer_format": "auto"}` |
| `POST /api/batch` | Nhiều câu dạng cũ trong 1 lần gọi |

Tài liệu API tương tác: `http://<địa-chỉ-server>:9005/docs`.

## 5. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `could not select device driver "nvidia"` | Chưa cài NVIDIA Container Toolkit |
| `/health` báo `loading` rất lâu | Đang tải model lần đầu — xem `docker compose logs -f` |
| `/health` báo `error` có chữ `huggingface` / `connection` | Máy chủ không ra được Internet ở lần chạy đầu |
| Hết bộ nhớ GPU (`CUDA out of memory`) | GPU < 14 GB và đang có tiến trình khác chiếm VRAM; dừng tiến trình đó rồi `docker compose restart` |

Dừng hệ thống: `docker compose down` (giữ lại model đã tải). Xóa cả model: `docker compose down -v`.
