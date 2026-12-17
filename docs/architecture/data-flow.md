# Data Flow

1. User selects a game window.
2. Capture service starts a session and emits frames at a configurable rate.
3. Image processing detects changed regions and applies configured ROI/crops.
4. OCR worker recognizes text and returns text plus frame-local bounding boxes.
5. Normalization and deduplication remove repeated or unstable results.
6. Cache is queried using normalized text, languages, provider, and options.
7. Cache miss is sent to the selected translation provider.
8. Translation result is persisted and sent to the overlay.
9. Overlay converts frame-local geometry into the target window/screen coordinate space.
10. Overlay renders subtitle, replacement-panel, or floating presentation.

## Backpressure

All queues carrying frames or jobs must be bounded. When overloaded, discard stale frames
or superseded jobs according to an explicit policy. Do not allow latency to grow without bound.

## Result validity

Every result should carry a session identifier and, where useful, a frame or sequence number.
Results from a previous game session or obsolete frame must not overwrite newer overlay content.
