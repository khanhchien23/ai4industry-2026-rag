# Build & push image Docker v3 (dành cho người giữ tài khoản Docker Hub `khanhchien`)

Image v3 gồm: chọn đáp án bằng xác suất, nhập đề 1 ô text + ảnh/PDF, Qwen3.5 đọc ảnh,
4 chế độ suy luận (fast/auto/think/deep), warm-up khi khởi động, và phần sửa của commit `b500722`
(JSON unwrap, kiểm chứng nhị phân). Model **không** nằm trong image: tải ở lần chạy đầu.

## 1. Lấy code
```bash
git fetch origin
git checkout feat/logprob-answer      # hoặc main sau khi đã merge Pull Request
```

## 2. Build
```bash
docker build -t khanhchien/ai4industry-rag:v3 -t khanhchien/ai4industry-rag:latest .
```

## 3. Kiểm tra nhanh image (không cần GPU)
```bash
docker run --rm khanhchien/ai4industry-rag:v3 python -c "import fitz, PIL, src.app.server; print('OK')"
```

## 4. Push
```bash
docker login -u khanhchien            # dùng Access Token của Docker Hub thay cho mật khẩu
docker push khanhchien/ai4industry-rag:v3
docker push khanhchien/ai4industry-rag:latest
```
Windows PowerShell dùng đúng các lệnh trên.

## 5. Thử như BTC (máy có GPU ≥ 14 GB, ví dụ server nhóm)
```bash
docker compose up -d
docker compose logs -f                 # chờ dòng "SẴN SÀNG"
curl http://localhost:9005/health      # "status": "ready", "supports_vision": true
```
Sau đó mở `http://localhost:9005` và thử vài câu trong bộ test.

## 6. Gửi BTC
Gửi 2 file: `docker-compose.yml` và `DEPLOY_BTC.md` (hướng dẫn triển khai + API).
