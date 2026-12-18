//! Bounded capture -> diff -> OCR -> cache -> translation -> overlay pipeline.

use std::sync::Arc;
use std::time::Instant;

use game_translator_cache::{CacheKey, TranslationCache};
use game_translator_common::{
    CapturedFrame, FrameRect, FrameSeq, OverlayBox, SessionId, TranslationRequest,
    frame_rect_to_screen_rect, normalize_text,
};
use game_translator_image_processing::frame_diff_ratio;
use game_translator_ocr::OcrProvider;
use game_translator_translation::TranslationProvider;
use thiserror::Error;
use tokio::sync::{mpsc, watch};

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("OCR error: {0}")]
    Ocr(#[from] game_translator_ocr::OcrError),
    #[error("translation error: {0}")]
    Translation(#[from] game_translator_translation::TranslationError),
    #[error("cache error: {0}")]
    Cache(#[from] game_translator_cache::CacheError),
}

/// Runtime configuration for the translation pipeline.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub session_id: SessionId,
    pub source_lang: String,
    pub target_lang: String,
    pub roi: Option<FrameRect>,
    /// Minimum fraction of sampled pixels that must change before running OCR.
    pub diff_threshold: f32,
    pub diff_sample_step: usize,
    pub diff_channel_threshold: u8,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            session_id: SessionId(1),
            source_lang: "en".to_string(),
            target_lang: "id".to_string(),
            roi: None,
            diff_threshold: 0.015,
            diff_sample_step: 8,
            diff_channel_threshold: 12,
        }
    }
}

/// Runs the pipeline until `frame_rx` closes, publishing the latest `Vec<OverlayBox>` to `overlay_tx`.
pub async fn run_pipeline(
    config: PipelineConfig,
    mut frame_rx: mpsc::Receiver<CapturedFrame>,
    ocr: Arc<dyn OcrProvider>,
    translator: Arc<dyn TranslationProvider>,
    cache: Arc<TranslationCache>,
    overlay_tx: watch::Sender<Vec<OverlayBox>>,
) {
    let mut prev_frame_data: Option<(u32, u32, Arc<[u8]>)> = None;
    let mut last_normalized_blocks: Vec<String> = Vec::new();
    let mut latest_seq = FrameSeq(0);

    while let Some(mut frame) = frame_rx.recv().await {
        // Drain any queued frames so we always process the newest frame (drop stale frames).
        while let Ok(newer) = frame_rx.try_recv() {
            frame = newer;
        }

        if frame.session_id != config.session_id || frame.seq <= latest_seq {
            continue;
        }
        latest_seq = frame.seq;

        if let Some((pw, ph, ref pdata)) = prev_frame_data
            && pw == frame.width
            && ph == frame.height
        {
            let ratio = frame_diff_ratio(
                pdata,
                &frame.data,
                frame.width,
                frame.height,
                config.diff_sample_step,
                config.diff_channel_threshold,
            );
            if ratio < config.diff_threshold {
                continue;
            }
        }
        prev_frame_data = Some((frame.width, frame.height, Arc::clone(&frame.data)));

        let ocr_clone = Arc::clone(&ocr);
        let roi = config.roi;
        let frame_for_ocr = frame.clone();
        let ocr_res =
            match tokio::task::spawn_blocking(move || ocr_clone.recognize(&frame_for_ocr, roi))
                .await
            {
                Ok(Ok(res)) => res,
                Ok(Err(err)) => {
                    tracing::warn!(seq = frame.seq.0, error = %err, "OCR failed");
                    continue;
                }
                Err(err) => {
                    tracing::warn!(seq = frame.seq.0, error = %err, "OCR task panicked");
                    continue;
                }
            };

        if ocr_res.blocks.is_empty() {
            if !last_normalized_blocks.is_empty() {
                last_normalized_blocks.clear();
                let _ = overlay_tx.send(Vec::new());
            }
            continue;
        }

        let current_normalized: Vec<String> = ocr_res
            .blocks
            .iter()
            .map(|b| normalize_text(&b.text))
            .filter(|s| !s.is_empty())
            .collect();

        if current_normalized == last_normalized_blocks {
            continue;
        }

        let translate_start = Instant::now();
        let mut overlay_boxes = Vec::with_capacity(ocr_res.blocks.len());
        let opts_fp = translator.options_fingerprint();

        for block in &ocr_res.blocks {
            let norm = normalize_text(&block.text);
            if norm.is_empty() {
                continue;
            }

            let key = CacheKey {
                source_text: &norm,
                source_lang: &config.source_lang,
                target_lang: &config.target_lang,
                provider_id: translator.id(),
                options_fingerprint: &opts_fp,
            };

            let translated = match cache.get(&key) {
                Ok(Some(hit)) => hit,
                _ => {
                    let req = TranslationRequest {
                        session_id: frame.session_id,
                        seq: frame.seq,
                        source_text: norm.clone(),
                        source_lang: config.source_lang.clone(),
                        target_lang: config.target_lang.clone(),
                    };
                    match translator.translate(&req).await {
                        Ok(res) => {
                            if let Err(err) = cache.put(&key, &res.translated_text) {
                                tracing::warn!(error = %err, "cache write failed");
                            }
                            res.translated_text
                        }
                        Err(err) => {
                            tracing::warn!(seq = frame.seq.0, error = %err, "translation failed");
                            continue;
                        }
                    }
                }
            };

            let screen_rect = frame_rect_to_screen_rect(
                block.bounds,
                ocr_res.origin,
                (ocr_res.frame_width, ocr_res.frame_height),
                (ocr_res.frame_width, ocr_res.frame_height),
            );

            overlay_boxes.push(OverlayBox {
                session_id: frame.session_id,
                seq: frame.seq,
                screen_rect,
                translated_text: translated,
                source_text: block.text.clone(),
            });
        }

        tracing::debug!(
            seq = frame.seq.0,
            ocr_ms = ocr_res.elapsed_ms,
            translate_ms = translate_start.elapsed().as_millis() as u64,
            boxes = overlay_boxes.len(),
            "pipeline frame completed"
        );

        last_normalized_blocks = current_normalized;
        let _ = overlay_tx.send(overlay_boxes);
    }
}

#[cfg(test)]
mod tests {
    use game_translator_common::{CaptureOrigin, PixelFormat};
    use game_translator_ocr::StubOcrProvider;
    use game_translator_translation::EchoTranslationProvider;

    use super::*;

    #[tokio::test]
    async fn pipeline_processes_frame_and_publishes_overlay_box() {
        let (frame_tx, frame_rx) = mpsc::channel(2);
        let (overlay_tx, overlay_rx) = watch::channel(Vec::new());

        let ocr: Arc<dyn OcrProvider> = Arc::new(StubOcrProvider {
            fixed_text: "Hello Hero".to_string(),
        });
        let translator: Arc<dyn TranslationProvider> = Arc::new(EchoTranslationProvider);
        let cache = Arc::new(TranslationCache::open_in_memory().expect("cache"));

        let handle = tokio::spawn(run_pipeline(
            PipelineConfig::default(),
            frame_rx,
            ocr,
            translator,
            cache,
            overlay_tx,
        ));

        let frame = CapturedFrame {
            session_id: SessionId(1),
            seq: FrameSeq(1),
            timestamp_ms: 0,
            width: 100,
            height: 100,
            dpi_scale: 1.0,
            origin: CaptureOrigin { x: 50, y: 60 },
            format: PixelFormat::Bgra8,
            data: Arc::from(vec![200u8; 100 * 100 * 4]),
        };

        frame_tx.send(frame).await.expect("send frame");
        drop(frame_tx);
        handle.await.expect("pipeline task");

        let boxes = overlay_rx.borrow();
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].translated_text, "[id] Hello Hero");
        assert_eq!(boxes[0].screen_rect.x, 60); // 50 + 0.1 * 100
        assert_eq!(boxes[0].screen_rect.y, 135); // 60 + 0.75 * 100
    }
}
