# AGENT.md — Game Translator

This file defines the operating rules for AI coding agents working in this repository.
Read this file before inspecting or changing code. More specific `AGENT.md` files may
exist in subdirectories and take precedence for their scope.

## 1. Project purpose

Game Translator is a Windows desktop application that captures a selected game window,
recognizes on-screen text, translates it, and renders translations in a transparent
overlay. It must support gaming alongside OBS recording/streaming.

The application is non-invasive:
- Do not inject code or DLLs into game processes.
- Do not read or modify game memory.
- Do not patch game files or resources.
- Capture pixels through supported Windows capture APIs.

## 2. Current architectural direction

- Core language: Rust.
- Workspace: Cargo workspace.
- Desktop settings UI: Tauri 2 + React + TypeScript.
- Overlay: separate native Windows window/process where practical.
- Capture: Windows Graphics Capture, with a documented fallback strategy if needed.
- OCR: provider abstraction; ONNX Runtime is a candidate runtime.
- Translation: provider abstraction for local and cloud services.
- Persistence: SQLite.
- Async orchestration: Tokio where appropriate.
- IPC: explicit, versioned messages between desktop/core/overlay components.

Do not assume a specific OCR model, translation provider, GPU backend, or capture fallback
has been finalized. Keep these replaceable until a decision is recorded in `docs/decisions/`.

## 3. Source-of-truth documents

Before implementing a feature, inspect:
- `docs/requirements/requirements.md`
- `docs/architecture/overview.md`
- `docs/architecture/data-flow.md`
- `docs/development/roadmap.md`
- Relevant decision records in `docs/decisions/`

If code and documentation disagree, do not silently choose one. Explain the conflict and
propose the smallest correction. Update documentation when implementation changes an
architectural contract.

## 4. Engineering principles

1. **Modularity:** crates have one clear responsibility.
2. **Provider independence:** OCR and translation implementations sit behind traits.
3. **Bounded work:** queues must be bounded; stale frames should be dropped rather than
   allowing unbounded latency.
4. **Latest useful result:** prioritize current game content over processing old frames.
5. **Fault isolation:** recoverable worker/provider failures must not crash the application.
6. **Privacy:** never transmit captured frames or recognized text to a remote service unless
   the configured provider requires it and the user has selected that provider.
7. **Non-invasive capture:** no game injection, memory inspection, or game modification.
8. **OBS compatibility:** validate capture behavior empirically; do not claim that every OBS
   capture method sees external overlays.
9. **Explicit platform boundaries:** isolate Windows-specific APIs behind platform modules.
10. **Maintainability:** prefer clear types and small modules over clever abstractions.

## 5. Rust conventions

- Use stable Rust unless a documented requirement justifies otherwise.
- Keep `unsafe` blocks as small as possible and document their safety invariants.
- Do not use `unwrap()` or `expect()` in production paths. They may be used in tests or
  for compile-time/static invariants with a clear reason.
- Return typed errors. Prefer `thiserror` for library crates and add context at application
  boundaries.
- Avoid holding synchronous mutex guards across `.await`.
- Do not block Tokio executor threads with CPU-heavy OCR/image work. Use a dedicated
  worker pool or `spawn_blocking` where appropriate.
- Avoid unbounded channels for frames, OCR jobs, and translation jobs.
- Add cancellation or stale-job handling where a newer frame supersedes old work.
- Use `tracing` for structured logs. Never log API keys, tokens, or sensitive payloads.
- Keep public APIs minimal and document non-obvious contracts.
- Run `cargo fmt` and `cargo clippy --workspace --all-targets` when available.

## 6. Frontend conventions

- Use TypeScript, not plain JavaScript, for application code.
- Keep UI state separate from long-running capture/OCR work.
- Do not implement the native overlay as a normal dashboard component.
- Keep Tauri commands small; delegate work to Rust services.
- Validate all data crossing the frontend/backend boundary.
- Avoid exposing secrets to the frontend unless strictly necessary.

## 7. Module boundaries

Expected responsibilities:

- `common`: shared domain types and protocol DTOs; no platform-specific behavior.
- `capture`: game-window enumeration and frame acquisition.
- `image-processing`: crop, resize, normalization, frame comparison, ROI helpers.
- `ocr`: OCR provider trait, inference orchestration, normalized OCR results.
- `translation`: translation provider trait, language handling, provider adapters.
- `cache`: SQLite cache implementation and migrations.
- `glossary`: terminology lookup and matching.
- `history`: persisted translation history and export.
- `pipeline`: orchestration, bounded queues, deduplication, cancellation.
- `overlay`: overlay state and renderer integration.
- `ipc`: versioned messages and transport.
- `core`: application lifecycle and service composition.

Do not create circular crate dependencies. Shared types belong in `common`, not in whichever
crate happens to need them first.

## 8. Data and coordinate contracts

- Represent capture dimensions and bounding boxes explicitly.
- Document the coordinate space for every rectangle: physical screen pixels, logical
  window coordinates, or frame-local pixels.
- Include DPI scale and capture origin when converting coordinates.
- Do not assume the OCR bounding box maps directly to overlay coordinates.
- Normalize OCR output into a shared result type before it reaches translation or overlay.
- Include a stable session identifier so results from an old game session can be discarded.

## 9. Performance and concurrency requirements

- Capture frame rate must be configurable.
- Use bounded queues and define overflow behavior.
- Prefer dropping stale frames over building latency.
- Deduplicate OCR text before requesting translation.
- Cache keys must include normalized source text, source language, target language, provider
  identity, and relevant translation options.
- Do not run OCR on every captured frame by default.
- Measure capture, preprocessing, OCR, translation, and overlay timings separately.
- Do not promise latency or resource targets without benchmarks on stated hardware.

## 10. Security and privacy

- Store credentials using an OS-protected secret store where possible; do not store plaintext
  API keys in ordinary settings files or SQLite.
- Never commit secrets, tokens, personal data, or captured game screenshots.
- Make remote processing explicit in settings and documentation.
- Provide clear logs without raw sensitive content by default.
- Treat OCR text and provider responses as untrusted input.
- Validate IPC message sizes and schemas.

## 11. Testing expectations

For each feature:
- Add unit tests for pure logic.
- Add integration tests for provider and persistence boundaries where feasible.
- Add regression tests for discovered bugs.
- Include failure-path tests, not only happy paths.
- For Windows APIs, isolate platform integration tests and document manual test steps.
- Do not claim OBS compatibility without a reproducible test procedure.

Before finishing a task, report:
1. What changed.
2. Files changed.
3. Tests/commands run and their results.
4. Known limitations or follow-up work.

## 12. Change management

- Make the smallest coherent change.
- Do not introduce a new dependency without explaining why it is needed.
- Check crate compatibility and Windows target support before adding native dependencies.
- Update `Cargo.toml` workspace membership when adding/removing crates.
- Update docs and decision records when changing interfaces or architectural direction.
- Do not invent implemented functionality: mark placeholders and TODOs honestly.
- Do not generate large model files or binaries in the repository.

## 13. Definition of done

A task is complete when:
- The implementation matches the stated requirements.
- Error handling and cancellation are considered.
- Tests are added or the lack of testability is explained.
- Formatting/linting checks pass, or failures are reported.
- Documentation is updated where behavior/contracts changed.
- No secrets or generated build artifacts are included.
