<#
.SYNOPSIS
    Downloads ONNX OCR models, character dictionary, and ONNX Runtime DLL for Game Translator,
    and optionally pulls the default local Ollama translation model.
#>
param(
    [string]$OllamaModel = "qwen2.5:3b",
    [switch]$SkipOllama,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ModelsRoot = if (Test-Path (Join-Path $RepoRoot "Cargo.toml")) {
    Join-Path $RepoRoot "models"
} else {
    Join-Path $env:LOCALAPPDATA "GameTranslator\models"
}
$OcrDir = Join-Path $ModelsRoot "ocr"
$RuntimeDir = Join-Path $ModelsRoot "runtime"

New-Item -ItemType Directory -Force -Path $OcrDir | Out-Null
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null

function Download-File {
    param(
        [string]$Url,
        [string]$Dest
    )
    if ((Test-Path $Dest) -and -not $Force) {
        Write-Host "[skip] Already exists: $Dest" -ForegroundColor DarkGray
        return
    }
    Write-Host "[download] $Url -> $Dest" -ForegroundColor Cyan
    & curl.exe -fL --retry 3 --retry-delay 2 -o $Dest $Url
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to download $Url (exit code $LASTEXITCODE)"
    }
}

# 1. PaddleOCR v4 ONNX models (detection + recognition) and dictionary
Download-File `
    -Url "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx" `
    -Dest (Join-Path $OcrDir "det.onnx")

Download-File `
    -Url "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx" `
    -Dest (Join-Path $OcrDir "rec.onnx")

Download-File `
    -Url "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/ppocr_keys_v1.txt" `
    -Dest (Join-Path $OcrDir "dict.txt")

# 2. ONNX Runtime DLL (Windows x64)
$OrtDll = Join-Path $RuntimeDir "onnxruntime.dll"
if ((Test-Path $OrtDll) -and -not $Force) {
    Write-Host "[skip] Already exists: $OrtDll" -ForegroundColor DarkGray
} else {
    $OrtVersion = "1.22.0"
    $OrtZip = Join-Path $env:TEMP "onnxruntime-win-x64-$OrtVersion.zip"
    $OrtExtract = Join-Path $env:TEMP "onnxruntime-win-x64-$OrtVersion"

    Download-File `
        -Url "https://github.com/microsoft/onnxruntime/releases/download/v$OrtVersion/onnxruntime-win-x64-$OrtVersion.zip" `
        -Dest $OrtZip

    if (Test-Path $OrtExtract) { Remove-Item -Recurse -Force $OrtExtract }
    Expand-Archive -Path $OrtZip -DestinationPath $OrtExtract -Force

    $ExtractedDll = Get-ChildItem -Path $OrtExtract -Recurse -Filter "onnxruntime.dll" | Select-Object -First 1
    if (-not $ExtractedDll) {
        throw "onnxruntime.dll not found inside downloaded archive"
    }
    Copy-Item -Path $ExtractedDll.FullName -Destination $OrtDll -Force
    Remove-Item -Force $OrtZip -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force $OrtExtract -ErrorAction SilentlyContinue
    Write-Host "[ok] Extracted $OrtDll" -ForegroundColor Green
}

# 3. Local Ollama model (optional)
if (-not $SkipOllama) {
    $ollama = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollama) {
        Write-Host "[ollama] Pulling model '$OllamaModel'..." -ForegroundColor Cyan
        & ollama pull $OllamaModel
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "ollama pull $OllamaModel failed. Make sure Ollama is running."
        }
    } else {
        Write-Warning "Ollama not found in PATH. Install from https://ollama.com or pass --base-url + --api-key-env for a cloud provider."
    }
}

Write-Host ""
Write-Host "Setup selesai! Untuk menjalankan aplikasi:" -ForegroundColor Green
Write-Host "  `$env:ORT_DYLIB_PATH = `"$OrtDll`""
Write-Host "  cargo run -p game-translator-core -- --list-windows"
Write-Host "  cargo run -p game-translator-core -- --window `"NamaGame`" --source en --target id --model $OllamaModel"
