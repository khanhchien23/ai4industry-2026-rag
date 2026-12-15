"""AI4Industry 2026 Offline Hybrid RAG System."""

import os

# Không tải kernel Triton từ HF Hub cho Qwen3.5 (kernels-community/fla): cần gcc + Triton>=3.3 + Internet,
# lần đầu chậm ~34s và có thể lỗi 429. Đường PyTorch thuần cho cùng kết quả. Đặt ở đây để áp dụng cho
# MỌI cách chạy (Docker, Kaggle, script) trước khi transformers được import. Muốn bật lại: USE_HUB_KERNELS=YES.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
