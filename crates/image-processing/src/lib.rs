//! Image preprocessing, ROI cropping, and frame-change detection.

use game_translator_common::{CapturedFrame, FrameRect, PixelFormat};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ImageProcessingError {
    #[error("invalid frame buffer size: expected {expected} bytes, got {actual}")]
    InvalidBufferSize { expected: usize, actual: usize },
    #[error("ROI {0:?} is outside or empty for frame {1}x{2}")]
    InvalidRoi(FrameRect, u32, u32),
}

/// Cropped RGB image ready for OCR inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Computes the fraction of sampled pixels whose max RGB channel delta exceeds `channel_threshold`.
/// Returns `1.0` if dimensions or buffer lengths differ.
pub fn frame_diff_ratio(
    prev: &[u8],
    curr: &[u8],
    width: u32,
    height: u32,
    sample_step: usize,
    channel_threshold: u8,
) -> f32 {
    let expected = (width as usize) * (height as usize) * 4;
    if prev.len() != expected || curr.len() != expected || expected == 0 {
        return 1.0;
    }

    let step = sample_step.max(1) * 4;
    let mut sampled = 0usize;
    let mut changed = 0usize;

    for idx in (0..expected).step_by(step) {
        sampled += 1;
        let dr = prev[idx].abs_diff(curr[idx]);
        let dg = prev[idx + 1].abs_diff(curr[idx + 1]);
        let db = prev[idx + 2].abs_diff(curr[idx + 2]);
        if dr.max(dg).max(db) > channel_threshold {
            changed += 1;
        }
    }

    if sampled == 0 {
        0.0
    } else {
        changed as f32 / sampled as f32
    }
}

/// Crops `frame` to `roi` (or full frame if `roi` is `None`) and converts to tightly-packed RGB8.
pub fn prepare_rgb(
    frame: &CapturedFrame,
    roi: Option<FrameRect>,
) -> Result<RgbImage, ImageProcessingError> {
    let expected = (frame.width as usize) * (frame.height as usize) * 4;
    if frame.data.len() != expected {
        return Err(ImageProcessingError::InvalidBufferSize {
            expected,
            actual: frame.data.len(),
        });
    }

    let (x0, y0, w, h) = match roi {
        Some(r) => {
            let x = r.x.max(0.0).floor() as u32;
            let y = r.y.max(0.0).floor() as u32;
            let w = r.width.round().max(0.0) as u32;
            let h = r.height.round().max(0.0) as u32;
            if w == 0 || h == 0 || x >= frame.width || y >= frame.height {
                return Err(ImageProcessingError::InvalidRoi(
                    r,
                    frame.width,
                    frame.height,
                ));
            }
            (x, y, w.min(frame.width - x), h.min(frame.height - y))
        }
        None => (0, 0, frame.width, frame.height),
    };

    let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
    let src_stride = (frame.width as usize) * 4;

    for row in y0..(y0 + h) {
        let row_start = (row as usize) * src_stride + (x0 as usize) * 4;
        for col in 0..(w as usize) {
            let p = row_start + col * 4;
            match frame.format {
                PixelFormat::Bgra8 => {
                    rgb.push(frame.data[p + 2]);
                    rgb.push(frame.data[p + 1]);
                    rgb.push(frame.data[p]);
                }
                PixelFormat::Rgba8 => {
                    rgb.push(frame.data[p]);
                    rgb.push(frame.data[p + 1]);
                    rgb.push(frame.data[p + 2]);
                }
            }
        }
    }

    Ok(RgbImage {
        width: w,
        height: h,
        data: rgb,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use game_translator_common::{CaptureOrigin, FrameSeq, SessionId};

    use super::*;

    #[test]
    fn identical_frames_have_zero_diff() {
        let buf = vec![10u8; 4 * 4 * 4];
        assert_eq!(frame_diff_ratio(&buf, &buf, 4, 4, 1, 8), 0.0);
    }

    #[test]
    fn detects_changed_pixels() {
        let a = vec![0u8; 4 * 4 * 4];
        let mut b = a.clone();
        b[0] = 50;
        let ratio = frame_diff_ratio(&a, &b, 4, 4, 1, 10);
        assert!((ratio - (1.0 / 16.0)).abs() < 1e-5);
    }

    #[test]
    fn crops_bgra_to_rgb() {
        let mut data = vec![0u8; 2 * 2 * 4];
        // Bottom-right pixel (1,1) in BGRA = (10, 20, 30, 255)
        let idx = (2 + 1) * 4;
        data[idx] = 10;
        data[idx + 1] = 20;
        data[idx + 2] = 30;
        data[idx + 3] = 255;

        let frame = CapturedFrame {
            session_id: SessionId(1),
            seq: FrameSeq(1),
            timestamp_ms: 0,
            width: 2,
            height: 2,
            dpi_scale: 1.0,
            origin: CaptureOrigin { x: 0, y: 0 },
            format: PixelFormat::Bgra8,
            data: Arc::from(data),
        };

        let cropped = prepare_rgb(
            &frame,
            Some(FrameRect {
                x: 1.0,
                y: 1.0,
                width: 1.0,
                height: 1.0,
            }),
        )
        .expect("crop should succeed");

        assert_eq!(cropped.width, 1);
        assert_eq!(cropped.height, 1);
        assert_eq!(cropped.data, vec![30, 20, 10]);
    }
}
