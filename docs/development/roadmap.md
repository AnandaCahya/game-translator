# Development Roadmap

## Phase 0 — Repository foundation
- [x] Define repository layout
- [x] Define AI agent rules
- [x] Establish CI checks
- [ ] Add decision record template

## Phase 1 — Capture proof of concept
- [x] Enumerate top-level windows
- [x] Select target window
- [x] Capture frames using Windows Graphics Capture
- [ ] Validate window resize/minimize behavior
- [ ] Record capture performance

## Phase 2 — OCR proof of concept
- [x] Define OCR provider trait and normalized result type
- [x] Integrate one OCR runtime/model
- [x] Return text and bounding boxes
- [ ] Validate Japanese and Latin text samples

## Phase 3 — Overlay proof of concept
- [x] Create transparent native window
- [x] Implement always-on-top and click-through behavior
- [x] Map frame coordinates to overlay coordinates
- [ ] Validate with windowed and borderless games
- [ ] Validate OBS Display Capture and Window Capture

## Phase 4 — Translation and persistence
- [x] Define translation provider trait
- [x] Add one local or cloud provider
- [x] Add SQLite cache
- [x] Add deduplication and stale-job cancellation

## Phase 5 — Productization
- [x] Tauri dashboard
- [x] Settings and profiles
- [x] Glossary and history
- [x] Installer and release pipeline
