# Build & push image Docker v5 (dành cho người giữ tài khoản Docker Hub `khanhchien`)

> **Trạng thái:** `khanhchien/ai4industry-rag:v5` (= `latest`, push 16/12/2026) đã khớp code `main` mới nhất.
> **Không cần build lại** trừ khi `main` có code mới. Khi build bản sau, kiểm tra Docker Hub trước và dùng
> **tag mới chưa tồn tại** (vd `v6`), rồi sửa `image:` trong `docker-compose.yml` cho khớp. Không ghi đè tag cũ.

So với các bản trước (v1–v4), bản v5 có thêm:
- Truy xuất theo từng phương án.
- Câu tính toán nhanh hơn: CRC, nhồi bit và parity giải thẳng; kết quả Python khớp đúng 1 phương án thì trả lời luôn.
- Chấm xác suất có tái dùng KV-cache.
- Mỗi câu trả lời trong giới hạn khoảng 7 giây.
- docker-compose có network `tunnel-net` và chọn GPU bằng `GPU_ID`.
- Dockerfile **khóa đúng phiên bản thư viện đã test**, ví dụ `transformers==5.27.1`.

Model **không** nằm trong image: tải ở lần chạy đầu. Volume `hf_cache` của các bản trước dùng lại được, không phải tải lại.

## 1. Lấy code
```bash
git checkout main
git pull origin main
```
`docker-compose.yml` đã trỏ sẵn tới `khanhchien/ai4industry-rag:v5`.

## 2. Build
```bash
docker build -t khanhchien/ai4industry-rag:v5 -t khanhchien/ai4industry-rag:latest .
```

## 3. Kiểm tra nhanh image (không cần GPU)
```bash
docker run --rm khanhchien/ai4industry-rag:v5 python -c "import fitz, PIL, transformers, src.app.server, src.reasoning.fast_calc; print('OK', transformers.__version__)"
```
Lệnh phải in ra `OK 5.27.1`. Nếu báo lỗi không tìm thấy `fast_calc`, nghĩa là chưa pull đúng code.

## 4. Push
```bash
docker login -u khanhchien            # dùng Access Token của Docker Hub thay cho mật khẩu
docker push khanhchien/ai4industry-rag:v5
docker push khanhchien/ai4industry-rag:latest
```
Windows PowerShell dùng đúng các lệnh trên.

## 5. Thử như BTC (máy có GPU ≥ 14 GB, ví dụ server nhóm)
```bash
docker compose down                    # tắt container bản cũ nếu đang chạy
docker compose pull                    # BẮT BUỘC: tải đúng image mới (Docker không tự tải lại tag đã có trên máy)
docker network create tunnel-net       # chỉ cần trên máy test; server BTC đã có sẵn network này
docker compose up -d                   # GPU 0; muốn dùng GPU khác: GPU_ID=1 docker compose up -d
docker compose logs -f                 # chờ dòng "SẴN SÀNG"
curl http://localhost:9005/health      # "status": "ready", "supports_vision": true
```

Gửi thử một câu tính toán để xem tốc độ (chạy trên Linux/Git Bash; PowerShell xử lý dấu nháy khác):
```bash
curl -s -X POST http://localhost:9005/api/ask_text -H "Content-Type: application/json" -d '{
  "text": "Câu 1. Một đường truyền có tần số nhịp 9600 Baud, mỗi nhịp truyền được 2 bit. Tốc độ bit v và chu kỳ bit T_B lần lượt là bao nhiêu?\nA. 9600 bit/s; 104,2 µs\nB. 19200 bit/s; 52,1 µs\nC. 4800 bit/s; 208,3 µs\nD. 19200 bit/s; 104,2 µs",
  "answer_format": "auto", "thinking": "auto"}'
```
Kết quả cần xem:
- `final_answer` phải là `B`.
- `answer_mode` thường là `python_match`, hoặc `logprob` nếu model viết sai code.
- `timings_ms.total_e2e_ms` mục tiêu dưới 7000.
- `stages` cho biết từng bước tốn bao lâu.

Câu CRC hoặc nhồi bit ra `answer_mode: "bit_solver"` và chỉ mất khoảng 1 giây. Sau đó mở `http://localhost:9005` và thử vài câu trong bộ test.

## 6. Tắt một tính năng mới nếu cần
Thêm biến vào mục `environment:` trong `docker-compose.yml` rồi chạy lại `docker compose up -d`:

| Biến | Tác dụng |
|---|---|
| `RAG_CALC_DIRECT=0` | Tắt "kết quả Python khớp 1 phương án thì trả lời luôn" (luôn chấm lại bằng LLM) |
| `RAG_SCORE_KV_CACHE=0` | Tắt tái dùng KV-cache khi chấm nhiều bước |
| `RAG_FAST_LOOKUP=0` | Tắt rút gọn ngữ cảnh cho câu tra cứu rõ ràng |

## 7. Gửi BTC
Gửi 2 file: `docker-compose.yml` và `DEPLOY_BTC.md` (hướng dẫn triển khai + API).
