# Development Notes

## Before submitting a change

1. Read the root `AGENT.md`.
2. Read relevant requirements and architecture documents.
3. Keep changes scoped to one responsibility.
4. Add or update tests.
5. Run `cargo fmt --all`.
6. Run `cargo test --workspace`.
7. Run `cargo clippy --workspace --all-targets` where supported.
8. Update docs if contracts or behavior changed.

## Windows-specific development

Keep Win32 and Windows Graphics Capture details isolated behind platform-specific modules.
Document required Windows SDK features and manual validation steps. Do not assume behavior
is identical across windowed, borderless, and exclusive-fullscreen modes.
