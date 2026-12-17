# Game Translator

Windows desktop game-screen translator with OCR and transparent translation overlay.

## Status

**Early scaffold / architecture phase.** This repository currently defines the intended
workspace and engineering conventions. Capture, OCR, translation, and overlay functionality
must not be assumed implemented until their modules are built and tested.

## Architecture at a glance

- Rust Cargo workspace for application services and reusable modules.
- Tauri 2 + React + TypeScript for the desktop settings interface.
- Native Windows overlay kept separate from the dashboard UI.
- Provider-based OCR and translation.
- SQLite for translation cache and history.
- Bounded asynchronous pipeline designed to drop stale frames.

See `docs/architecture/overview.md` and `AGENT.md`.

## Repository layout

```text
apps/       Desktop and overlay applications
crates/     Reusable Rust modules
docs/       Requirements, architecture, decisions, development notes
models/     Local model manifests and setup notes (not model binaries)
resources/  Icons and fonts
tests/      Cross-crate integration fixtures
```

## Initial setup

Requirements:
- Windows 10/11 development environment
- Rust stable toolchain
- Node.js LTS and pnpm (for the Tauri frontend)
- Tauri platform prerequisites
- Visual Studio C++ Build Tools / Windows SDK as required by native dependencies

The workspace is intentionally a scaffold. Add dependencies only when implementing a
specific module and verifying compatibility with the supported Windows target.

## AI agents

Read `AGENT.md` before making changes. Follow more specific agent instructions in
subdirectories if present.
