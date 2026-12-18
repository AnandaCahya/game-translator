//! Shared domain types, explicit coordinate spaces, and protocol DTOs.
//! Keep this crate free of platform-specific behavior.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Stable identifier for a capture/translation session.
/// Results carrying an older `SessionId` must be discarded by downstream stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionId(pub u64);

/// Monotonically increasing frame sequence number within a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FrameSeq(pub u64);

/// Pixel format of a captured frame buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PixelFormat {
    Bgra8,
    Rgba8,
}

/// Rectangle in frame-local pixel coordinates (origin at top-left of captured frame).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrameRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// Rectangle in physical screen pixel coordinates (virtual desktop space).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Origin of the captured content in physical screen pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureOrigin {
    pub x: i32,
    pub y: i32,
}

/// Metadata for a top-level capturable window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowInfo {
    /// Platform window handle encoded as `u64` (HWND as usize -> u64 on Windows).
    pub id: u64,
    pub title: String,
    pub process_name: String,
    pub bounds: ScreenRect,
    pub dpi_scale: u32,
}

/// A captured video frame ready for image processing / OCR.
#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub session_id: SessionId,
    pub seq: FrameSeq,
    pub timestamp_ms: u64,
    pub width: u32,
    pub height: u32,
    pub dpi_scale: f32,
    pub origin: CaptureOrigin,
    pub format: PixelFormat,
    pub data: Arc<[u8]>,
}

/// Normalized text block produced by an OCR provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrTextBlock {
    pub text: String,
    pub confidence: f32,
    pub bounds: FrameRect,
    #[serde(default)]
    pub line_height: Option<u32>,
    pub language: Option<String>,
}

/// Normalized OCR output for a single frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrResult {
    pub session_id: SessionId,
    pub seq: FrameSeq,
    pub origin: CaptureOrigin,
    pub frame_width: u32,
    pub frame_height: u32,
    pub dpi_scale: f32,
    pub blocks: Vec<OcrTextBlock>,
    pub elapsed_ms: u64,
}

/// Request sent to a translation provider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranslationRequest {
    pub session_id: SessionId,
    pub seq: FrameSeq,
    pub source_text: String,
    pub source_lang: String,
    pub target_lang: String,
}

/// Normalized translation output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranslationResult {
    pub session_id: SessionId,
    pub seq: FrameSeq,
    pub source_text: String,
    pub translated_text: String,
    pub source_lang: String,
    pub target_lang: String,
    pub provider_id: String,
    pub from_cache: bool,
    pub elapsed_ms: u64,
}

/// A single floating translation box to be rendered by the overlay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayBox {
    pub session_id: SessionId,
    pub seq: FrameSeq,
    pub screen_rect: ScreenRect,
    #[serde(default)]
    pub line_height: Option<u32>,
    pub translated_text: String,
    pub source_text: String,
}

/// Snapshot published to the native overlay window.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayState {
    pub boxes: Vec<OverlayBox>,
    /// Active translation progress indicator (e.g. `"Menerjemahkan 1/3"`), hidden when `None`.
    pub status: Option<String>,
}

/// Converts a frame-local rectangle into physical screen pixel coordinates.
///
/// `frame_size` is the captured frame dimensions `(width, height)`.
/// `target_size` is the actual window client/capture size on screen in physical pixels
/// (pass `frame_size` when capture is 1:1 with physical pixels).
pub fn frame_rect_to_screen_rect(
    rect: FrameRect,
    origin: CaptureOrigin,
    frame_size: (u32, u32),
    target_size: (u32, u32),
) -> ScreenRect {
    let scale_x = if frame_size.0 > 0 {
        target_size.0 as f32 / frame_size.0 as f32
    } else {
        1.0
    };
    let scale_y = if frame_size.1 > 0 {
        target_size.1 as f32 / frame_size.1 as f32
    } else {
        1.0
    };

    let x = origin.x + (rect.x * scale_x).round() as i32;
    let y = origin.y + (rect.y * scale_y).round() as i32;
    let width = (rect.width * scale_x).round().max(1.0) as u32;
    let height = (rect.height * scale_y).round().max(1.0) as u32;

    ScreenRect {
        x,
        y,
        width,
        height,
    }
}

/// Normalizes OCR text for deduplication and cache lookup.
pub fn normalize_text(input: &str) -> String {
    input
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_frame_rect_with_origin_and_scaling() {
        let frame = FrameRect {
            x: 100.0,
            y: 50.0,
            width: 200.0,
            height: 40.0,
        };
        let screen = frame_rect_to_screen_rect(
            frame,
            CaptureOrigin { x: 1920, y: 100 },
            (1280, 720),
            (2560, 1440),
        );
        assert_eq!(
            screen,
            ScreenRect {
                x: 2120,
                y: 200,
                width: 400,
                height: 80,
            }
        );
    }

    #[test]
    fn normalize_text_collapses_whitespace() {
        assert_eq!(normalize_text("  Hello\n  world\t! "), "Hello world !");
    }
}
