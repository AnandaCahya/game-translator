# Architecture Overview

## System context

The application captures pixels from a user-selected game window, recognizes text, translates
new or changed text, and renders the result in a transparent overlay. It must not inject into
or modify the game process.

## Process model

### Desktop process
Owns the Tauri dashboard, configuration UX, provider configuration, status display, and
application lifecycle controls.

### Core service
Coordinates capture, image processing, OCR, translation, cache, history, and session state.
The exact process placement is an implementation decision: it may initially run in-process
with the desktop backend, then be separated if isolation or reliability requires it.

### Overlay process
Owns the native transparent overlay window and rendering lifecycle. It should remain
independent of the React dashboard's WebView lifecycle.

## Crate responsibilities

See `AGENT.md` section 7. Keep dependencies directed toward shared abstractions; avoid
circular dependencies.

## Key architectural constraints

- OCR and translation are provider-based.
- Frame and job queues are bounded.
- Stale work is discarded when newer game content supersedes it.
- Coordinate spaces and DPI conversion are explicit.
- Remote processing is opt-in and visible to the user.
- OBS capture compatibility must be tested for each capture method.
