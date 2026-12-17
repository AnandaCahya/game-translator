# Development Roadmap

## Phase 0 — Repository foundation
- [x] Define repository layout
- [x] Define AI agent rules
- [ ] Establish CI checks
- [ ] Add decision record template

## Phase 1 — Capture proof of concept
- [ ] Enumerate top-level windows
- [ ] Select target window
- [ ] Capture frames using Windows Graphics Capture
- [ ] Validate window resize/minimize behavior
- [ ] Record capture performance

## Phase 2 — OCR proof of concept
- [ ] Define OCR provider trait and normalized result type
- [ ] Integrate one OCR runtime/model
- [ ] Return text and bounding boxes
- [ ] Validate Japanese and Latin text samples

## Phase 3 — Overlay proof of concept
- [ ] Create transparent native window
- [ ] Implement always-on-top and click-through behavior
- [ ] Map frame coordinates to overlay coordinates
- [ ] Validate with windowed and borderless games
- [ ] Validate OBS Display Capture and Window Capture

## Phase 4 — Translation and persistence
- [ ] Define translation provider trait
- [ ] Add one local or cloud provider
- [ ] Add SQLite cache
- [ ] Add deduplication and stale-job cancellation

## Phase 5 — Productization
- [ ] Tauri dashboard
- [ ] Settings and profiles
- [ ] Glossary and history
- [ ] Installer and release pipeline
