<#
.SYNOPSIS
    Chạy đánh giá Qwen/Qwen3.5-4B (no-thinking) trên GPU Kaggle hoàn toàn từ PowerShell máy cá nhân (KHÔNG dùng Notebook UI).

.EXAMPLE
    # 1. Chỉ đóng gói thử (dry-run, chưa đẩy lên Kaggle):
    .\scripts\run_kaggle_eval.ps1 -Action stage

    # 2. Đẩy Dataset + Kích chạy Script GPU trên Kaggle:
    .\scripts\run_kaggle_eval.ps1 -Action push

    # 3. Kiểm tra trạng thái chạy trên Kaggle GPU:
    .\scripts\run_kaggle_eval.ps1 -Action status

    # 4. Kéo kết quả eval_qwen35_40q_report.json & eval_qwen35_summary.md về D:\AgentOCR\data\eval\kaggle_out\:
    .\scripts\run_kaggle_eval.ps1 -Action pull
#>

param(
    [ValidateSet("stage", "push", "status", "pull")]
    [string]$Action = "stage",
    [string]$Username = "",
    [string]$DatasetSlug = "ai4industry-rag-kit",
    [string]$KernelSlug = "ai4industry-2026-eval-qwen3-5-4b-no-thinking",
    [string]$Message = "Update AI4Industry RAG kit and 40Q benchmark"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$StageDir = Join-Path $ProjectRoot ".kaggle_stage"
$ZipPath = Join-Path $StageDir "ai4industry_rag_kit.zip"
$KaggleDir = Join-Path $ProjectRoot "kaggle"
$OutDir = Join-Path $ProjectRoot "data\eval\kaggle_out"

# Tự động đọc username từ ~/.kaggle/kaggle.json nếu không truyền tham số
if (-not $Username) {
    $kj = Join-Path $env:USERPROFILE ".kaggle\kaggle.json"
    if (Test-Path $kj) {
        $Username = (Get-Content $kj -Raw | ConvertFrom-Json).username
    }
}
if (-not $Username) {
    throw "Không tìm thấy Kaggle username. Hãy truyền -Username <ten_kaggle> hoặc kiểm tra $env:USERPROFILE\.kaggle\kaggle.json"
}

$DatasetRef = "$Username/$DatasetSlug"
$KernelRef = "$Username/$KernelSlug"

function Invoke-Stage {
    Write-Host "=== [STAGE] Đóng gói bộ kit RAG gọn nhẹ vào $StageDir ===" -ForegroundColor Cyan
    if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
    New-Item -ItemType Directory -Path $StageDir | Out-Null

    # Tạo bản nén sạch chứa đúng configs, data/chunked, data/preprocessed, data/eval, indices, src, scripts
    $TempBundle = Join-Path $StageDir "bundle_tmp"
    New-Item -ItemType Directory -Path $TempBundle | Out-Null

    foreach ($rel in @("configs", "indices", "src", "data\chunked", "data\preprocessed", "data\eval")) {
        $srcPath = Join-Path $ProjectRoot $rel
        $dstPath = Join-Path $TempBundle $rel
        if (Test-Path $srcPath) {
            New-Item -ItemType Directory -Path (Split-Path -Parent $dstPath) -Force | Out-Null
            Copy-Item -Path $srcPath -Destination $dstPath -Recurse -Force
        }
    }
    New-Item -ItemType Directory -Path (Join-Path $TempBundle "scripts") -Force | Out-Null
    foreach ($sc in @("ask.py", "test_rag_e2e.py", "build_benchmark_40q.py", "benchmark_ab_models.py")) {
        $sFile = Join-Path $ProjectRoot "scripts\$sc"
        if (Test-Path $sFile) {
            Copy-Item -Path $sFile -Destination (Join-Path $TempBundle "scripts\$sc") -Force
        }
    }
    # Xóa __pycache__ và thư mục kết quả cũ khỏi gói nén
    Get-ChildItem -Path $TempBundle -Directory -Recurse -Filter "__pycache__" | Remove-Item -Recurse -Force
    $oldOut = Join-Path $TempBundle "data\eval\kaggle_out"
    if (Test-Path $oldOut) { Remove-Item $oldOut -Recurse -Force }

    Compress-Archive -Path (Join-Path $TempBundle "*") -DestinationPath $ZipPath -Force
    Remove-Item $TempBundle -Recurse -Force

    # Ghi dataset-metadata.json (UTF-8 không BOM để Kaggle CLI parse sạch 100%)
    $utf8NoBom = New-Object System.Text.UTF8Encoding $false
    $dsMeta = @{
        title = "AI4Industry 2026 RAG Kit"
        id = $DatasetRef
        licenses = @(@{ name = "CC0-1.0" })
    } | ConvertTo-Json -Depth 4
    [System.IO.File]::WriteAllText((Join-Path $StageDir "dataset-metadata.json"), $dsMeta, $utf8NoBom)

    # Cập nhật kernel-metadata.json theo đúng username (UTF-8 không BOM)
    $kMetaPath = Join-Path $KaggleDir "kernel-metadata.json"
    $kMeta = Get-Content $kMetaPath -Raw | ConvertFrom-Json
    $kMeta.id = $KernelRef
    $kMeta.dataset_sources = @($DatasetRef)
    [System.IO.File]::WriteAllText($kMetaPath, ($kMeta | ConvertTo-Json -Depth 4), $utf8NoBom)

    $sizeMB = [math]::Round((Get-Item $ZipPath).Length / 1MB, 2)
    Write-Host "Đã tạo gói staging thành công: $ZipPath ($sizeMB MB)" -ForegroundColor Green
    Write-Host "Dataset ref: $DatasetRef | Kernel ref: $KernelRef"
}

switch ($Action) {
    "stage" {
        Invoke-Stage
    }
    "push" {
        Invoke-Stage
        Write-Host "=== [PUSH 1/2] Đẩy Dataset $DatasetRef lên Kaggle ===" -ForegroundColor Cyan
        $check = kaggle datasets status $DatasetRef 2>&1
        if ($LASTEXITCODE -eq 0) {
            kaggle datasets version -p $StageDir -m $Message
        } else {
            kaggle datasets create -p $StageDir
        }
        if ($LASTEXITCODE -ne 0) { throw "Lỗi đẩy Kaggle Dataset!" }

        Write-Host "Chờ 10 giây để Kaggle xử lý Dataset mới..." -ForegroundColor Yellow
        Start-Sleep -Seconds 10

        Write-Host "=== [PUSH 2/2] Kích chạy Script GPU headless: $KernelRef ===" -ForegroundColor Cyan
        kaggle kernels push -p $KaggleDir
        if ($LASTEXITCODE -ne 0) { throw "Lỗi đẩy Kaggle Kernel!" }

        Write-Host "Đã đẩy xong! Kiểm tra tiến độ bằng: .\scripts\run_kaggle_eval.ps1 -Action status" -ForegroundColor Green
    }
    "status" {
        kaggle kernels status $KernelRef
    }
    "pull" {
        New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
        kaggle kernels output $KernelRef -p $OutDir
        Write-Host "=== Các file kết quả kéo về $OutDir ===" -ForegroundColor Green
        Get-ChildItem $OutDir | Select-Object Name, Length, LastWriteTime
    }
}
