# 0001: MVP Architecture, Providers, and Overlay Strategy

- Status: accepted
- Date: 2026-12-17

## Context

Game Translator needs a working end-to-end MVP on Windows that captures a target game window non-invasively, recognizes on-screen text accurately, translates it with low latency, and displays translations as floating boxes aligned to the recognized text.

## Decision

1. **OCR Runtime (MVP):** Use ONNX Runtime (`ort`) behind the `OcrProvider` trait as the primary OCR backend for higher accuracy on game/CJK/Latin text, while keeping the trait independent so alternative backends (e.g., `Windows.Media.Ocr`) can be added without changing callers.
2. **Translation Strategy (MVP):** Prioritize local translation (e.g., Ollama / local OpenAI-compatible HTTP endpoint) behind the `TranslationProvider` trait, while supporting cloud OpenAI-compatible / HTTP providers using the same trait and OS-protected credential storage. Combine with SQLite caching and text deduplication.
3. **Overlay Presentation & Boundary:** Implement the overlay as a separate native Win32 transparent, topmost, click-through window rendering floating boxes at screen coordinates mapped from frame-local OCR bounding boxes (accounting for window origin and DPI scale).
4. **Control Interface (MVP):** Focus on the core pipeline (`core` + CLI/hotkey + native overlay) first; defer the full Tauri 2 + React dashboard in `apps/desktop` until the core pipeline is verified.

## Alternatives considered

- `Windows.Media.Ocr` only: zero setup, but lower accuracy on stylized game fonts and CJK text.
- Cloud-only translation: higher latency and privacy/cost concerns for continuous game text.
- Subtitle-only bottom bar: simpler layout, but less contextual than floating boxes over dialogue/UI text.
- Building Tauri UI first: delays validating capture, OCR, and overlay latency.

## Consequences

- ONNX model files must be supplied externally in `models/` (never committed to git).
- Local translation requires a running local inference server (e.g., Ollama) or fallback to a configured cloud endpoint.
- Floating-box overlay requires explicit coordinate conversion (`FrameRect` -> `ScreenRect`) and empirical OBS Window/Display Capture testing.

## Validation plan

- Unit tests for coordinate mapping, frame diffing, deduplication, cache keys, and bounded queue drop-stale behavior.
- Integration/manual verification on Windows 10/11 against a windowed/borderless game window and OBS capture.
