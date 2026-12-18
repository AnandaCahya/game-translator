//! OCR provider trait, ONNX Runtime (DBNet + CRNN) provider, and normalized results.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use game_translator_common::{CapturedFrame, FrameRect, OcrResult, OcrTextBlock};
use game_translator_image_processing::{RgbImage, prepare_rgb};
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum OcrError {
    #[error("image preprocessing failed: {0}")]
    Image(#[from] game_translator_image_processing::ImageProcessingError),
    #[error("model file not found: {0}")]
    ModelNotFound(PathBuf),
    #[error("ONNX runtime error: {0}")]
    Runtime(String),
    #[error("OCR provider error: {0}")]
    Provider(String),
}

/// Trait implemented by all OCR backends.
pub trait OcrProvider: Send + Sync {
    fn id(&self) -> &str;
    fn recognize(
        &self,
        frame: &CapturedFrame,
        roi: Option<FrameRect>,
    ) -> Result<OcrResult, OcrError>;
}

/// Configuration for the ONNX Runtime OCR pipeline (PaddleOCR-compatible det + rec + dict).
#[derive(Debug, Clone)]
pub struct OnnxOcrConfig {
    pub det_model_path: PathBuf,
    pub rec_model_path: PathBuf,
    pub dict_path: PathBuf,
    pub det_threshold: f32,
    pub min_box_size: u32,
    pub rec_height: u32,
    pub intra_threads: usize,
}

impl Default for OnnxOcrConfig {
    fn default() -> Self {
        Self {
            det_model_path: PathBuf::from("models/ocr/det.onnx"),
            rec_model_path: PathBuf::from("models/ocr/rec.onnx"),
            dict_path: PathBuf::from("models/ocr/dict.txt"),
            det_threshold: 0.3,
            min_box_size: 8,
            rec_height: 48,
            intra_threads: 4,
        }
    }
}

/// ONNX Runtime OCR provider using a DBNet text detector and CTC text recognizer.
pub struct OnnxOcrProvider {
    config: OnnxOcrConfig,
    det_session: Mutex<Session>,
    rec_session: Mutex<Session>,
    dict: Vec<String>,
}

impl OnnxOcrProvider {
    /// Loads ONNX detection/recognition models and character dictionary.
    ///
    /// Requires `ORT_DYLIB_PATH` or `onnxruntime.dll` in PATH when using `load-dynamic`.
    pub fn load(config: OnnxOcrConfig) -> Result<Self, OcrError> {
        for path in [
            &config.det_model_path,
            &config.rec_model_path,
            &config.dict_path,
        ] {
            if !path.exists() {
                return Err(OcrError::ModelNotFound(path.clone()));
            }
        }

        let dict_raw = std::fs::read_to_string(&config.dict_path)
            .map_err(|e| OcrError::Provider(format!("read dict: {e}")))?;
        let mut dict: Vec<String> = vec![String::new()]; // index 0 = CTC blank
        dict.extend(
            dict_raw
                .lines()
                .map(|l| l.trim_end_matches('\r').to_string()),
        );
        dict.push(" ".to_string());

        let env = ort::init()
            .build()
            .map_err(|e| OcrError::Runtime(e.to_string()))?;

        let det_session = Session::builder(&env)
            .map_err(|e| OcrError::Runtime(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| OcrError::Runtime(e.to_string()))?
            .with_intra_threads(config.intra_threads)
            .map_err(|e| OcrError::Runtime(e.to_string()))?
            .commit_from_file(&config.det_model_path)
            .map_err(|e| OcrError::Runtime(e.to_string()))?;

        let rec_session = Session::builder(&env)
            .map_err(|e| OcrError::Runtime(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| OcrError::Runtime(e.to_string()))?
            .with_intra_threads(config.intra_threads)
            .map_err(|e| OcrError::Runtime(e.to_string()))?
            .commit_from_file(&config.rec_model_path)
            .map_err(|e| OcrError::Runtime(e.to_string()))?;

        Ok(Self {
            config,
            det_session: Mutex::new(det_session),
            rec_session: Mutex::new(rec_session),
            dict,
        })
    }

    fn detect_boxes(&self, img: &RgbImage) -> Result<Vec<FrameRect>, OcrError> {
        // Pad/resize to multiples of 32 as expected by DBNet.
        let det_w = img.width.div_ceil(32) * 32;
        let det_h = img.height.div_ceil(32) * 32;
        let tensor_data = rgb_to_nchw_imagenet(&img.data, img.width, img.height, det_w, det_h);

        let input = Tensor::from_array(([1usize, 3, det_h as usize, det_w as usize], tensor_data))
            .map_err(|e| OcrError::Runtime(e.to_string()))?;

        let mut session = self
            .det_session
            .lock()
            .map_err(|_| OcrError::Runtime("det_session mutex poisoned".to_string()))?;
        let outputs = session
            .run(ort::inputs![input])
            .map_err(|e| OcrError::Runtime(e.to_string()))?;

        let (_, prob_map) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| OcrError::Runtime(e.to_string()))?;

        Ok(extract_boxes_from_prob_map(
            prob_map,
            det_w,
            det_h,
            img.width,
            img.height,
            self.config.det_threshold,
            self.config.min_box_size,
        ))
    }

    fn recognize_box(&self, img: &RgbImage, rect: FrameRect) -> Result<(String, f32), OcrError> {
        let crop = crop_rgb(img, rect);
        if crop.width == 0 || crop.height == 0 {
            return Ok((String::new(), 0.0));
        }

        let target_h = self.config.rec_height;
        let target_w =
            ((crop.width as f32 * (target_h as f32 / crop.height as f32)).ceil() as u32).max(8);
        let tensor_data = resize_rgb_to_nchw_rec(&crop, target_w, target_h);

        let input = Tensor::from_array((
            [1usize, 3, target_h as usize, target_w as usize],
            tensor_data,
        ))
        .map_err(|e| OcrError::Runtime(e.to_string()))?;

        let mut session = self
            .rec_session
            .lock()
            .map_err(|_| OcrError::Runtime("rec_session mutex poisoned".to_string()))?;
        let outputs = session
            .run(ort::inputs![input])
            .map_err(|e| OcrError::Runtime(e.to_string()))?;

        let (shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| OcrError::Runtime(e.to_string()))?;

        if shape.len() < 3 {
            return Err(OcrError::Runtime(format!(
                "unexpected rec output shape: {shape:?}"
            )));
        }
        let steps = shape[1] as usize;
        let classes = shape[2] as usize;

        Ok(ctc_greedy_decode(logits, steps, classes, &self.dict))
    }
}

impl OcrProvider for OnnxOcrProvider {
    fn id(&self) -> &str {
        "onnx-ocr"
    }

    fn recognize(
        &self,
        frame: &CapturedFrame,
        roi: Option<FrameRect>,
    ) -> Result<OcrResult, OcrError> {
        let start = Instant::now();
        let rgb = prepare_rgb(frame, roi)?;
        let offset_x = roi.map(|r| r.x.max(0.0).floor()).unwrap_or(0.0);
        let offset_y = roi.map(|r| r.y.max(0.0).floor()).unwrap_or(0.0);

        let boxes = self.detect_boxes(&rgb)?;
        let mut blocks = Vec::new();

        for b in boxes {
            let (text, confidence) = self.recognize_box(&rgb, b)?;
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                blocks.push(OcrTextBlock {
                    text: trimmed.to_string(),
                    confidence,
                    bounds: FrameRect {
                        x: b.x + offset_x,
                        y: b.y + offset_y,
                        width: b.width,
                        height: b.height,
                    },
                    language: None,
                });
            }
        }

        Ok(OcrResult {
            session_id: frame.session_id,
            seq: frame.seq,
            origin: frame.origin,
            frame_width: frame.width,
            frame_height: frame.height,
            dpi_scale: frame.dpi_scale,
            blocks,
            elapsed_ms: start.elapsed().as_millis() as u64,
        })
    }
}

/// Deterministic stub OCR provider for pipeline testing without ONNX model files.
pub struct StubOcrProvider {
    pub fixed_text: String,
}

impl OcrProvider for StubOcrProvider {
    fn id(&self) -> &str {
        "stub-ocr"
    }

    fn recognize(
        &self,
        frame: &CapturedFrame,
        roi: Option<FrameRect>,
    ) -> Result<OcrResult, OcrError> {
        let bounds = roi.unwrap_or(FrameRect {
            x: (frame.width as f32) * 0.1,
            y: (frame.height as f32) * 0.75,
            width: (frame.width as f32) * 0.8,
            height: 64.0,
        });
        let blocks = if self.fixed_text.trim().is_empty() {
            Vec::new()
        } else {
            vec![OcrTextBlock {
                text: self.fixed_text.clone(),
                confidence: 0.99,
                bounds,
                language: None,
            }]
        };
        Ok(OcrResult {
            session_id: frame.session_id,
            seq: frame.seq,
            origin: frame.origin,
            frame_width: frame.width,
            frame_height: frame.height,
            dpi_scale: frame.dpi_scale,
            blocks,
            elapsed_ms: 1,
        })
    }
}

fn rgb_to_nchw_imagenet(rgb: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<f32> {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let plane = (dst_w as usize) * (dst_h as usize);
    let mut out = vec![0.0f32; plane * 3];

    for y in 0..src_h as usize {
        for x in 0..src_w as usize {
            let s = (y * src_w as usize + x) * 3;
            let d = y * dst_w as usize + x;
            for c in 0..3 {
                let v = rgb[s + c] as f32 / 255.0;
                out[c * plane + d] = (v - MEAN[c]) / STD[c];
            }
        }
    }
    out
}

fn resize_rgb_to_nchw_rec(img: &RgbImage, dst_w: u32, dst_h: u32) -> Vec<f32> {
    let plane = (dst_w as usize) * (dst_h as usize);
    let mut out = vec![0.0f32; plane * 3];
    for y in 0..dst_h {
        let sy = ((y as f32 / dst_h as f32) * img.height as f32)
            .floor()
            .min((img.height - 1) as f32) as usize;
        for x in 0..dst_w {
            let sx = ((x as f32 / dst_w as f32) * img.width as f32)
                .floor()
                .min((img.width - 1) as f32) as usize;
            let s = (sy * img.width as usize + sx) * 3;
            let d = (y as usize) * (dst_w as usize) + (x as usize);
            for c in 0..3 {
                // PaddleOCR rec normalization: (pixel / 255 - 0.5) / 0.5
                out[c * plane + d] = (img.data[s + c] as f32 / 127.5) - 1.0;
            }
        }
    }
    out
}

fn crop_rgb(img: &RgbImage, rect: FrameRect) -> RgbImage {
    let x0 = (rect.x.max(0.0).floor() as u32).min(img.width);
    let y0 = (rect.y.max(0.0).floor() as u32).min(img.height);
    let x1 = ((rect.x + rect.width).ceil() as u32).min(img.width);
    let y1 = ((rect.y + rect.height).ceil() as u32).min(img.height);
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    let mut data = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for y in y0..y1 {
        let start = ((y as usize) * (img.width as usize) + (x0 as usize)) * 3;
        let end = start + (w as usize) * 3;
        data.extend_from_slice(&img.data[start..end]);
    }
    RgbImage {
        width: w,
        height: h,
        data,
    }
}

/// Extracts axis-aligned bounding boxes from a DBNet probability map via connected components.
pub fn extract_boxes_from_prob_map(
    prob_map: &[f32],
    map_w: u32,
    map_h: u32,
    max_w: u32,
    max_h: u32,
    threshold: f32,
    min_box_size: u32,
) -> Vec<FrameRect> {
    let w = map_w as usize;
    let h = map_h as usize;
    if prob_map.len() < w * h || w == 0 || h == 0 {
        return Vec::new();
    }

    let mut visited = vec![false; w * h];
    let mut boxes = Vec::new();
    let mut queue = VecDeque::new();

    for sy in 0..h {
        for sx in 0..w {
            let idx = sy * w + sx;
            if visited[idx] || prob_map[idx] < threshold {
                continue;
            }
            visited[idx] = true;
            queue.push_back((sx, sy));

            let (mut min_x, mut min_y, mut max_x, mut max_y) = (sx, sy, sx, sy);
            while let Some((cx, cy)) = queue.pop_front() {
                min_x = min_x.min(cx);
                min_y = min_y.min(cy);
                max_x = max_x.max(cx);
                max_y = max_y.max(cy);

                let neighbors = [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx < w && ny < h {
                        let nidx = ny * w + nx;
                        if !visited[nidx] && prob_map[nidx] >= threshold {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let bw = (max_x - min_x + 1) as u32;
            let bh = (max_y - min_y + 1) as u32;
            if bw >= min_box_size
                && bh >= min_box_size
                && (min_x as u32) < max_w
                && (min_y as u32) < max_h
            {
                boxes.push(FrameRect {
                    x: min_x as f32,
                    y: min_y as f32,
                    width: bw.min(max_w - min_x as u32) as f32,
                    height: bh.min(max_h - min_y as u32) as f32,
                });
            }
        }
    }

    boxes
}

/// Greedy CTC decoder collapsing repeated indices and skipping blank index 0.
pub fn ctc_greedy_decode(
    logits: &[f32],
    steps: usize,
    classes: usize,
    dict: &[String],
) -> (String, f32) {
    if steps == 0 || classes == 0 || logits.len() < steps * classes {
        return (String::new(), 0.0);
    }

    let mut text = String::new();
    let mut prev_idx = 0usize;
    let mut conf_sum = 0.0f32;
    let mut conf_count = 0usize;

    for t in 0..steps {
        let row = &logits[t * classes..(t + 1) * classes];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }

        if best_idx != 0 && best_idx != prev_idx {
            if let Some(ch) = dict.get(best_idx) {
                text.push_str(ch);
            }
            conf_sum += best_val.clamp(0.0, 1.0);
            conf_count += 1;
        }
        prev_idx = best_idx;
    }

    let avg_conf = if conf_count > 0 {
        conf_sum / conf_count as f32
    } else {
        0.0
    };
    (text, avg_conf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_connected_box_from_prob_map() {
        let mut map = vec![0.0f32; 10 * 10];
        for y in 2..5 {
            for x in 3..8 {
                map[y * 10 + x] = 0.9;
            }
        }
        let boxes = extract_boxes_from_prob_map(&map, 10, 10, 10, 10, 0.5, 2);
        assert_eq!(boxes.len(), 1);
        assert_eq!(
            boxes[0],
            FrameRect {
                x: 3.0,
                y: 2.0,
                width: 5.0,
                height: 3.0,
            }
        );
    }

    #[test]
    fn ctc_decode_collapses_repeats_and_blanks() {
        let dict = vec!["".into(), "H".into(), "i".into()];
        // steps: H, H, blank, i -> "Hi"
        let logits = vec![0.1, 0.9, 0.0, 0.1, 0.8, 0.1, 0.9, 0.0, 0.1, 0.0, 0.1, 0.9];
        let (text, conf) = ctc_greedy_decode(&logits, 4, 3, &dict);
        assert_eq!(text, "Hi");
        assert!(conf > 0.8);
    }
}
