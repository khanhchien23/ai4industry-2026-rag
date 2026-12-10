<#
.SYNOPSIS
    Build image chuẩn Production (Qwen/Qwen3.5-4B no-thinking), push lên Docker Hub
    và tự động cập nhật file docker-compose.yml trỏ thẳng tới image trên Docker Hub để nộp BTC.

.EXAMPLE
    # Bước 1: Đăng nhập Docker Hub (1 lần duy nhất):
    docker login

    # Bước 2: Build, Push và cập nhật docker-compose.yml nộp BTC:
    .\scripts\publish_dockerhub.ps1 -DockerHubUser "<ten_tai_khoan_dockerhub>" -Tag "v1"
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$DockerHubUser,
    [string]$RepoName = "ai4industry-rag",
    [string]$Tag = "v1"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$FullImage = "$DockerHubUser/${RepoName}:$Tag"
$LatestImage = "$DockerHubUser/${RepoName}:latest"

Write-Host "=== [1/4] Build Docker Image Production: $FullImage ===" -ForegroundColor Cyan
Set-Location $ProjectRoot
docker build -t $FullImage -t $LatestImage .
if ($LASTEXITCODE -ne 0) { throw "Docker build thất bại!" }

Write-Host "=== [2/4] Push lên Docker Hub: $FullImage & $LatestImage ===" -ForegroundColor Cyan
docker push $FullImage
if ($LASTEXITCODE -ne 0) { throw "Docker push $FullImage thất bại! Hãy chắc chắn bạn đã chạy 'docker login'." }
docker push $LatestImage
if ($LASTEXITCODE -ne 0) { throw "Docker push $LatestImage thất bại!" }

Write-Host "=== [3/4] Cập nhật docker-compose.yml nộp BTC trỏ trực tiếp tới $FullImage ===" -ForegroundColor Cyan
$composeContent = @"
# AI4Industry 2026 — File docker-compose.yml nộp BTC (Port 9005)
# Image đã build sẵn trên Docker Hub: $FullImage
# BTC chỉ cần chạy duy nhất lệnh:
#     docker-compose up -d
# Sau đó trỏ domain tạm vào port 9005 -> mở ngay Web UI & API (/api/ask, /health).

services:
  ai4industry-rag:
    image: $FullImage
    container_name: ai4industry-rag-9005
    restart: unless-stopped
    ipc: host
    ports:
      - "9005:9005"
    environment:
      - RAG_CONFIG_PATH=configs/rag_docker_qwen35.yaml
      - HF_HOME=/cache/huggingface
      - HF_HUB_DISABLE_XET=1
      # Đặt HF_HUB_OFFLINE=1 khi thi đấu hoàn toàn offline (sau khi đã tải cache model lần đầu)
      - HF_HUB_OFFLINE=0
    volumes:
      - hf_cache:/cache/huggingface
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    healthcheck:
      test: ["CMD-SHELL", "curl -fsS http://localhost:9005/health | grep -q '\"ready\"' || exit 1"]
      interval: 15s
      timeout: 5s
      retries: 40
      start_period: 60s

volumes:
  hf_cache:
"@

$utf8NoBom = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText((Join-Path $ProjectRoot "docker-compose.yml"), $composeContent, $utf8NoBom)

Write-Host "=== [4/4] Kiểm tra cú pháp docker-compose.yml ===" -ForegroundColor Cyan
docker compose -f docker-compose.yml config --quiet
if ($LASTEXITCODE -ne 0) { throw "docker-compose.yml lỗi cú pháp!" }

Write-Host "`nHOÀN TẤT! File D:\AgentOCR\docker-compose.yml đã sẵn sàng gửi BTC (trỏ tới $FullImage)." -ForegroundColor Green
Write-Host "Thầy/BTC chỉ cần tải duy nhất file docker-compose.yml này và chạy: docker-compose up -d" -ForegroundColor Green
