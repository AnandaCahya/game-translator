//! OCR provider trait, ONNX Runtime (DBNet + CRNN) provider, and normalized results.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use game_translator_common::{CapturedFrame, FrameRect, OcrResult, OcrTextBlock};
use game_translator_image_processing::{RgbImage, prepare_rgb};
use ort::environment::Environment;
use ort::session::Session;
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
            det_threshold: 0.30,
            min_box_size: 8,
            rec_height: 48,
            intra_threads: 4,
        }
    }
}

static ORT_ENV: Mutex<Option<Arc<Environment>>> = Mutex::new(None);

fn get_or_init_ort_env(runtime_dll: Option<PathBuf>) -> Result<Arc<Environment>, OcrError> {
    let mut guard = ORT_ENV
        .lock()
        .map_err(|_| OcrError::Runtime("ORT_ENV mutex poisoned".to_string()))?;
    if let Some(env) = guard.as_ref() {
        return Ok(Arc::clone(env));
    }
    let env_builder = if let Some(dll) = runtime_dll {
        ort::init_from(dll).map_err(|e| OcrError::Runtime(e.to_string()))?
    } else {
        ort::init()
    };
    let env = Arc::new(
        env_builder
            .build()
            .map_err(|e| OcrError::Runtime(e.to_string()))?,
    );
    *guard = Some(Arc::clone(&env));
    Ok(env)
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

        let runtime_dll = if std::env::var_os("ORT_DYLIB_PATH").is_none() {
            let cwd_dll = PathBuf::from("models/runtime/onnxruntime.dll");
            let sibling_dll = config
                .det_model_path
                .parent()
                .and_then(|p| p.parent())
                .map(|models_dir| models_dir.join("runtime/onnxruntime.dll"));
            if cwd_dll.exists() {
                Some(cwd_dll)
            } else {
                sibling_dll.filter(|p| p.exists())
            }
        } else {
            None
        };

        let env = get_or_init_ort_env(runtime_dll)?;

        let det_session = load_session(&env, &config.det_model_path, config.intra_threads)?;
        let rec_session = load_session(&env, &config.rec_model_path, config.intra_threads)?;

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
            if !trimmed.is_empty() && confidence >= 0.25 {
                let inset_x = if b.width > 12.0 { 2.0 } else { 0.0 };
                blocks.push(OcrTextBlock {
                    text: trimmed.to_string(),
                    confidence,
                    bounds: FrameRect {
                        x: b.x + offset_x + inset_x,
                        y: b.y + offset_y,
                        width: (b.width - inset_x * 2.0).max(1.0),
                        height: b.height.max(1.0),
                    },
                    line_height: Some(b.height.round().max(10.0) as u32),
                    language: None,
                });
            }
        }
        let blocks = merge_paragraph_blocks(blocks);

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
                line_height: Some(bounds.height.round().max(12.0) as u32),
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
                // PaddleOCR det expects BGR order.
                let v = rgb[s + (2 - c)] as f32 / 255.0;
                out[c * plane + d] = (v - MEAN[c]) / STD[c];
            }
        }
    }
    out
}

fn resize_rgb_to_nchw_rec(img: &RgbImage, dst_w: u32, dst_h: u32) -> Vec<f32> {
    let plane = (dst_w as usize) * (dst_h as usize);
    let mut out = vec![0.0f32; plane * 3];
    let scale_x = img.width as f32 / dst_w as f32;
    let scale_y = img.height as f32 / dst_h as f32;

    for y in 0..dst_h {
        let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (img.height - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(img.height as usize - 1);
        let wy = fy - y0 as f32;

        for x in 0..dst_w {
            let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (img.width - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(img.width as usize - 1);
            let wx = fx - x0 as f32;

            let p00 = (y0 * img.width as usize + x0) * 3;
            let p10 = (y0 * img.width as usize + x1) * 3;
            let p01 = (y1 * img.width as usize + x0) * 3;
            let p11 = (y1 * img.width as usize + x1) * 3;
            let d = (y as usize) * (dst_w as usize) + (x as usize);

            for c in 0..3 {
                // PaddleOCR rec expects BGR order with (pixel / 127.5) - 1.0.
                let ch = 2 - c;
                let v00 = img.data[p00 + ch] as f32;
                let v10 = img.data[p10 + ch] as f32;
                let v01 = img.data[p01 + ch] as f32;
                let v11 = img.data[p11 + ch] as f32;
                let v0 = v00 + (v10 - v00) * wx;
                let v1 = v01 + (v11 - v01) * wx;
                let v = v0 + (v1 - v0) * wy;
                out[c * plane + d] = (v / 127.5) - 1.0;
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
                // Unclip DBNet shrunk text box so top/bottom ascenders (like 'T') aren't clipped.
                let pad_x = (bh as f32 * 0.35).round().max(3.0);
                let pad_y = (bh as f32 * 0.28).round().max(3.0);
                let x0 = (min_x as f32 - pad_x).max(0.0);
                let y0 = (min_y as f32 - pad_y).max(0.0);
                let x1 = ((max_x + 1) as f32 + pad_x).min(max_w as f32);
                let y1 = ((max_y + 1) as f32 + pad_y).min(max_h as f32);
                boxes.push(FrameRect {
                    x: x0,
                    y: y0,
                    width: (x1 - x0).max(1.0),
                    height: (y1 - y0).max(1.0),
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

    let space_idx = dict.iter().rposition(|s| s == " ");

    // Pass 1: find best class per step and estimate intra-word space-probability baseline.
    let mut best_per_step = Vec::with_capacity(steps);
    let mut blank_sp_probs = Vec::new();
    let mut seen_char = false;
    let mut cur_max_sp = 0.0f32;
    let mut cur_blanks = 0usize;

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
        best_per_step.push((best_idx, best_val));

        if best_idx == 0 {
            if seen_char {
                cur_blanks += 1;
                if let Some(sp) = space_idx
                    && sp < classes
                {
                    cur_max_sp = cur_max_sp.max(row[sp]);
                }
            }
        } else {
            if seen_char && cur_blanks >= 2 {
                blank_sp_probs.push(cur_max_sp);
            }
            seen_char = dict.get(best_idx).is_some_and(|s| s != " ");
            cur_blanks = 0;
            cur_max_sp = 0.0;
        }
    }

    // Intra-word gaps dominate transitions; 40th percentile gives a robust per-line baseline
    // across different OCR models (ch vs en) and font kerning.
    let adaptive_sp_thresh = if blank_sp_probs.len() >= 4 {
        blank_sp_probs.sort_by(f32::total_cmp);
        let baseline = blank_sp_probs[(blank_sp_probs.len() * 2) / 5];
        (baseline * 6.0).clamp(0.0018, 0.08)
    } else {
        0.0022
    };

    // Pass 2: decode with adaptive space recovery.
    let mut text = String::new();
    let mut prev_idx = 0usize;
    let mut last_emitted_space = true;
    let mut blank_run = 0usize;
    let mut max_sp_in_blank = 0.0f32;
    let mut conf_sum = 0.0f32;
    let mut conf_count = 0usize;

    for (t, &(best_idx, best_val)) in best_per_step.iter().enumerate() {
        let row = &logits[t * classes..(t + 1) * classes];
        if best_idx == 0 {
            blank_run += 1;
            if let Some(sp) = space_idx
                && sp < classes
            {
                max_sp_in_blank = max_sp_in_blank.max(row[sp]);
            }
            if !last_emitted_space
                && (max_sp_in_blank >= 0.12
                    || (blank_run >= 2 && max_sp_in_blank >= adaptive_sp_thresh))
            {
                text.push(' ');
                last_emitted_space = true;
                blank_run = 0;
                max_sp_in_blank = 0.0;
                prev_idx = space_idx.unwrap_or(0);
                continue;
            }
            prev_idx = 0;
            continue;
        }

        blank_run = 0;
        max_sp_in_blank = 0.0;

        if best_idx != prev_idx {
            if let Some(ch) = dict.get(best_idx) {
                if ch == " " {
                    if !last_emitted_space {
                        text.push(' ');
                        last_emitted_space = true;
                    }
                } else {
                    text.push_str(ch);
                    last_emitted_space = false;
                }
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

/// Merges horizontally adjacent boxes on the same text line before recognition.
pub fn merge_same_line_boxes(mut boxes: Vec<FrameRect>) -> Vec<FrameRect> {
    boxes.sort_by(|a, b| a.y.total_cmp(&b.y).then_with(|| a.x.total_cmp(&b.x)));
    let mut merged: Vec<FrameRect> = Vec::new();

    for b in boxes {
        if let Some(prev) = merged.iter_mut().find(|p| same_line(p, &b)) {
            *prev = union_rect(*prev, b);
        } else {
            merged.push(b);
        }
    }
    merged
}

/// Merges horizontally adjacent OCR blocks on the same line, then vertically stacked paragraph lines.
pub fn merge_paragraph_blocks(mut blocks: Vec<OcrTextBlock>) -> Vec<OcrTextBlock> {
    blocks.sort_by(|a, b| {
        a.bounds
            .y
            .total_cmp(&b.bounds.y)
            .then_with(|| a.bounds.x.total_cmp(&b.bounds.x))
    });

    // First join blocks on the same line left-to-right with a space.
    let mut lines: Vec<OcrTextBlock> = Vec::new();
    for block in blocks {
        if let Some(prev) = lines
            .iter_mut()
            .find(|p| same_line(&p.bounds, &block.bounds))
        {
            if block.bounds.x >= prev.bounds.x {
                prev.text.push(' ');
                prev.text.push_str(&block.text);
            } else {
                prev.text = format!("{} {}", block.text, prev.text);
            }
            prev.confidence = prev.confidence.min(block.confidence);
            prev.bounds = union_rect(prev.bounds, block.bounds);
            prev.line_height = prev.line_height.max(block.line_height);
        } else {
            lines.push(block);
        }
    }

    // Then merge stacked lines belonging to the same sentence/paragraph.
    let mut merged: Vec<OcrTextBlock> = Vec::new();
    for block in lines {
        if let Some(prev) = merged.last_mut()
            && same_paragraph(&prev.bounds, &block.bounds, &prev.text)
        {
            prev.text.push(' ');
            prev.text.push_str(&block.text);
            prev.confidence = prev.confidence.min(block.confidence);
            prev.bounds = union_rect(prev.bounds, block.bounds);
            continue;
        }
        merged.push(block);
    }
    merged
}

fn same_line(a: &FrameRect, b: &FrameRect) -> bool {
    let overlap_y = (a.y + a.height).min(b.y + b.height) - a.y.max(b.y);
    let min_h = a.height.min(b.height).max(1.0);
    if overlap_y < min_h * 0.5 {
        return false;
    }
    let gap_x = (b.x - (a.x + a.width)).max(a.x - (b.x + b.width));
    gap_x <= a.height.max(b.height) * 1.2
}

fn ends_sentence(text: &str) -> bool {
    matches!(
        text.trim_end().chars().last(),
        Some('.' | '!' | '?' | '。' | '！' | '？')
    )
}

fn same_paragraph(a: &FrameRect, b: &FrameRect, prev_text: &str) -> bool {
    let line_h = a.height.max(b.height).max(1.0);
    let ratio = a.height.min(b.height) / line_h;
    if ratio < 0.65 {
        return false;
    }
    let gap_y = b.y - (a.y + a.height);
    let max_gap = if ends_sentence(prev_text) {
        line_h * 0.75
    } else {
        // Incomplete sentence wrapping onto a second line tolerates larger line spacing.
        line_h * 1.15
    };
    if gap_y < -line_h * 0.3 || gap_y > max_gap {
        return false;
    }
    let overlap_x = (a.x + a.width).min(b.x + b.width) - a.x.max(b.x);
    let center_a = a.x + a.width * 0.5;
    let center_b = b.x + b.width * 0.5;
    overlap_x > 0.0
        || (a.x - b.x).abs() <= line_h * 2.5
        || (center_a - center_b).abs() <= line_h * 3.0
}

fn union_rect(a: FrameRect, b: FrameRect) -> FrameRect {
    let x0 = a.x.min(b.x);
    let y0 = a.y.min(b.y);
    let x1 = (a.x + a.width).max(b.x + b.width);
    let y1 = (a.y + a.height).max(b.y + b.height);
    FrameRect {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    }
}

fn load_session(
    env: &Environment,
    path: &std::path::Path,
    intra_threads: usize,
) -> Result<Session, OcrError> {
    Session::builder(env)
        .map_err(|e| OcrError::Runtime(e.to_string()))?
        .with_intra_threads(intra_threads)
        .map_err(|e| OcrError::Runtime(e.to_string()))?
        .commit_from_file(path)
        .map_err(|e| OcrError::Runtime(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires downloaded models/ocr/* and ORT_DYLIB_PATH"]
    fn loads_onnx_models_from_disk() {
        let mut cfg = OnnxOcrConfig::default();
        if !cfg.det_model_path.exists() {
            cfg.det_model_path = PathBuf::from("../../models/ocr/det.onnx");
            cfg.rec_model_path = PathBuf::from("../../models/ocr/rec.onnx");
            cfg.dict_path = PathBuf::from("../../models/ocr/dict.txt");
        }
        OnnxOcrProvider::load(cfg).expect("ONNX models should load");
    }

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
                x: 0.0,
                y: 0.0,
                width: 10.0,
                height: 8.0,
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

    #[test]
    fn ctc_decode_recovers_space_near_blank() {
        let dict = vec!["".into(), "a".into(), "b".into(), " ".into()];
        // steps: "a", blank (with space prob 0.20), "b" -> "a b"
        let logits = vec![
            0.05, 0.90, 0.03, 0.02, // 'a'
            0.70, 0.05, 0.05, 0.20, // blank narrowly beats space
            0.05, 0.03, 0.90, 0.02, // 'b'
        ];
        let (text, _) = ctc_greedy_decode(&logits, 3, 4, &dict);
        assert_eq!(text, "a b");

        // Multi-step blank run with weak space signal (0.05) also recovers space.
        let logits_run = vec![
            0.05, 0.90, 0.03, 0.02, // 'a'
            0.88, 0.04, 0.03, 0.05, // blank run 1
            0.88, 0.03, 0.04, 0.05, // blank run 2
            0.05, 0.03, 0.90, 0.02, // 'b'
        ];
        let (text_run, _) = ctc_greedy_decode(&logits_run, 4, 4, &dict);
        assert_eq!(text_run, "a b");
    }

    #[test]
    fn merges_same_line_and_paragraph_blocks() {
        let line_boxes = merge_same_line_boxes(vec![
            FrameRect {
                x: 10.0,
                y: 10.0,
                width: 40.0,
                height: 20.0,
            },
            FrameRect {
                x: 58.0,
                y: 11.0,
                width: 45.0,
                height: 20.0,
            },
        ]);
        assert_eq!(line_boxes.len(), 1);

        let para = merge_paragraph_blocks(vec![
            OcrTextBlock {
                text: "Sign in with your account to".into(),
                confidence: 0.9,
                bounds: FrameRect {
                    x: 20.0,
                    y: 100.0,
                    width: 220.0,
                    height: 20.0,
                },
                line_height: Some(20),
                language: None,
            },
            OcrTextBlock {
                text: "link this phone.".into(),
                confidence: 0.88,
                bounds: FrameRect {
                    x: 20.0,
                    y: 125.0,
                    width: 140.0,
                    height: 20.0,
                },
                line_height: Some(20),
                language: None,
            },
        ]);
        assert_eq!(para.len(), 1);
        assert_eq!(
            para[0].text,
            "Sign in with your account to link this phone."
        );

        // Centered 2-line incomplete sentence with generous gap (30px = 1.0 * line_h) merges.
        let centered = merge_paragraph_blocks(vec![
            OcrTextBlock {
                text: "The district was so big that".into(),
                confidence: 0.9,
                bounds: FrameRect {
                    x: 100.0,
                    y: 200.0,
                    width: 400.0,
                    height: 30.0,
                },
                line_height: Some(30),
                language: None,
            },
            OcrTextBlock {
                text: "people got lost.".into(),
                confidence: 0.9,
                bounds: FrameRect {
                    x: 200.0,
                    y: 260.0,
                    width: 200.0,
                    height: 30.0,
                },
                line_height: Some(30),
                language: None,
            },
        ]);
        assert_eq!(centered.len(), 1);
        assert_eq!(
            centered[0].text,
            "The district was so big that people got lost."
        );

        // Complete sentence followed by another with large gap (27px = 0.9 * line_h) stays separate.
        let separate = merge_paragraph_blocks(vec![
            OcrTextBlock {
                text: "First sentence.".into(),
                confidence: 0.9,
                bounds: FrameRect {
                    x: 100.0,
                    y: 200.0,
                    width: 200.0,
                    height: 30.0,
                },
                line_height: Some(30),
                language: None,
            },
            OcrTextBlock {
                text: "Second sentence.".into(),
                confidence: 0.9,
                bounds: FrameRect {
                    x: 100.0,
                    y: 257.0,
                    width: 200.0,
                    height: 30.0,
                },
                line_height: Some(30),
                language: None,
            },
        ]);
        assert_eq!(separate.len(), 2);
    }

    #[test]
    fn ctc_decode_adapts_space_threshold_per_line() {
        let dict = vec!["".into(), "a".into(), "b".into(), " ".into()];
        // 4 intra-word blank runs with sp=0.004 (baseline=0.004 -> thresh=0.024)
        // plus 1 word boundary blank run with sp=0.030 -> "aaaaa b"
        let char_a = [0.05, 0.90, 0.03, 0.02];
        let char_b = [0.05, 0.03, 0.90, 0.02];
        let intra = [0.90, 0.05, 0.046, 0.004];
        let word_gap = [0.90, 0.04, 0.03, 0.030];

        let mut logits = Vec::new();
        for _ in 0..4 {
            logits.extend_from_slice(&char_a);
            logits.extend_from_slice(&intra);
            logits.extend_from_slice(&intra);
        }
        logits.extend_from_slice(&char_a);
        logits.extend_from_slice(&word_gap);
        logits.extend_from_slice(&word_gap);
        logits.extend_from_slice(&char_b);

        let steps = logits.len() / 4;
        let (text, _) = ctc_greedy_decode(&logits, steps, 4, &dict);
        assert_eq!(text, "aaaaa b");
    }
}
