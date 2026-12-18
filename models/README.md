# Models

Store model manifests, checksums, licensing notes, and setup instructions here.
Do not commit large model binaries.

## Quick Download (Windows)

Run from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup-assets.ps1
```

This downloads:
- `models/ocr/det.onnx` — `ch_PP-OCRv4_det_infer.onnx` (Apache-2.0, via `SWHL/RapidOCR`)
- `models/ocr/rec.onnx` — `ch_PP-OCRv4_rec_infer.onnx` (Apache-2.0, via `SWHL/RapidOCR`)
- `models/ocr/dict.txt` — `ppocr_keys_v1.txt` (Apache-2.0, via `PaddlePaddle/PaddleOCR`)
- `models/runtime/onnxruntime.dll` — ONNX Runtime `1.22.0` Win-x64 (MIT, via `microsoft/onnxruntime`)
- Optional local LLM via `ollama pull qwen2.5:3b` (skip with `-SkipOllama`)

Before running `game-translator-core`, set:

```powershell
$env:ORT_DYLIB_PATH = "$PWD\models\runtime\onnxruntime.dll"
```
