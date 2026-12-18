//! Bounded capture -> diff -> OCR -> cache -> translation -> overlay pipeline.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use game_translator_cache::{CacheKey, TranslationCache};
use game_translator_common::{
    CapturedFrame, FrameRect, FrameSeq, OverlayBox, OverlayState, ScreenRect, SessionId,
    TranslationRequest, frame_rect_to_screen_rect, normalize_text,
};
use game_translator_glossary::Glossary;
use game_translator_history::{NewHistoryEntry, TranslationHistory};
use game_translator_image_processing::frame_diff_ratio;
use game_translator_ocr::OcrProvider;
use game_translator_translation::TranslationProvider;
use thiserror::Error;
use tokio::sync::{Notify, mpsc, watch};

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("OCR error: {0}")]
    Ocr(#[from] game_translator_ocr::OcrError),
    #[error("translation error: {0}")]
    Translation(#[from] game_translator_translation::TranslationError),
    #[error("cache error: {0}")]
    Cache(#[from] game_translator_cache::CacheError),
}

/// Runtime controls for hiding/showing the overlay and forcing a retranslation.
#[derive(Debug, Default)]
pub struct PipelineControl {
    hidden: AtomicBool,
    retranslate_pending: AtomicBool,
    notify: Notify,
}

impl PipelineControl {
    pub fn is_hidden(&self) -> bool {
        self.hidden.load(Ordering::Acquire)
    }

    pub fn set_hidden(&self, hidden: bool) {
        self.hidden.store(hidden, Ordering::Release);
        self.notify.notify_waiters();
    }

    pub fn toggle_hidden(&self) -> bool {
        let prev = self.hidden.fetch_xor(true, Ordering::AcqRel);
        self.notify.notify_waiters();
        !prev
    }

    pub fn trigger_retranslate(&self) {
        self.retranslate_pending.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    fn take_retranslate(&self) -> bool {
        self.retranslate_pending.swap(false, Ordering::AcqRel)
    }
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
    /// Wait for text/position stability, translate 1-by-1, and cancel if screen text changes mid-flight.
    pub optimal: bool,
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
            optimal: false,
        }
    }
}

struct TranslationJob {
    idx: usize,
    screen_rect: ScreenRect,
    line_h: Option<u32>,
    norm: String,
    raw_src: String,
}

/// Runs the pipeline until `frame_rx` closes, publishing the latest `OverlayState` to `overlay_tx`.
#[allow(clippy::too_many_arguments)]
pub async fn run_pipeline(
    config: PipelineConfig,
    mut frame_rx: mpsc::Receiver<CapturedFrame>,
    ocr: Arc<dyn OcrProvider>,
    translator: Arc<dyn TranslationProvider>,
    cache: Arc<TranslationCache>,
    overlay_tx: watch::Sender<OverlayState>,
    glossary: Option<Arc<Glossary>>,
    history: Option<Arc<TranslationHistory>>,
    control: Option<Arc<PipelineControl>>,
) {
    let mut prev_frame_data: Option<(u32, u32, Arc<[u8]>)> = None;
    let mut last_frame: Option<CapturedFrame> = None;
    let mut last_normalized_blocks: Vec<String> = Vec::new();
    let mut pending_optimal: Vec<(ScreenRect, String)> = Vec::new();
    let mut has_unconfirmed_optimal = false;
    let mut active_boxes: Vec<OverlayBox> = Vec::new();
    let mut latest_seq = FrameSeq(0);
    let mut prefetched_frame: Option<CapturedFrame> = None;
    let mut was_hidden = control.as_deref().is_some_and(PipelineControl::is_hidden);

    loop {
        let mut force_retranslate = false;
        let mut frame = if let Some(f) = prefetched_frame.take() {
            f
        } else {
            tokio::select! {
                maybe = frame_rx.recv() => {
                    let Some(f) = maybe else { break; };
                    f
                }
                _ = wait_control(control.as_deref()) => {
                    let is_hidden = control.as_deref().is_some_and(PipelineControl::is_hidden);
                    if is_hidden != was_hidden {
                        was_hidden = is_hidden;
                        let _ = overlay_tx.send(if is_hidden {
                            OverlayState::default()
                        } else {
                            OverlayState {
                                boxes: active_boxes.clone(),
                                status: None,
                            }
                        });
                    }
                    if control.as_deref().is_some_and(PipelineControl::take_retranslate)
                        && let Some(prev) = last_frame.clone()
                    {
                        force_retranslate = true;
                        prev
                    } else {
                        continue;
                    }
                }
            }
        };

        // Drain any queued frames so we always process the newest frame (drop stale frames).
        while let Ok(newer) = frame_rx.try_recv() {
            frame = newer;
            force_retranslate = false;
        }

        if frame.session_id != config.session_id || (!force_retranslate && frame.seq <= latest_seq)
        {
            continue;
        }
        latest_seq = frame.seq;
        last_frame = Some(frame.clone());

        if !force_retranslate
            && let Some((pw, ph, ref pdata)) = prev_frame_data
            && pw == frame.width
            && ph == frame.height
            && !(config.optimal && has_unconfirmed_optimal)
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
            pending_optimal.clear();
            has_unconfirmed_optimal = false;
            if !last_normalized_blocks.is_empty() || !active_boxes.is_empty() {
                last_normalized_blocks.clear();
                active_boxes.clear();
                let _ = overlay_tx.send(OverlayState::default());
            }
            continue;
        }

        let current_normalized: Vec<String> = ocr_res
            .blocks
            .iter()
            .map(|b| normalize_text(&b.text))
            .filter(|s| !s.is_empty())
            .collect();

        if !force_retranslate && !config.optimal && current_normalized == last_normalized_blocks {
            continue;
        }

        let translate_start = Instant::now();
        let mut resolved: Vec<Option<OverlayBox>> = vec![None; ocr_res.blocks.len()];
        let mut next_pending_optimal = Vec::with_capacity(ocr_res.blocks.len());
        let mut any_unconfirmed = false;
        let opts_fp = translator.options_fingerprint();
        let mut jobs: Vec<TranslationJob> = Vec::new();

        for (idx, block) in ocr_res.blocks.iter().enumerate() {
            let norm = normalize_text(&block.text);
            if norm.is_empty() {
                continue;
            }

            let screen_rect = frame_rect_to_screen_rect(
                block.bounds,
                ocr_res.origin,
                (ocr_res.frame_width, ocr_res.frame_height),
                (ocr_res.frame_width, ocr_res.frame_height),
            );

            if config.optimal {
                next_pending_optimal.push((screen_rect, norm.clone()));
                let is_stable = pending_optimal.iter().any(|(pr, pt)| {
                    near_rect(*pr, screen_rect, 12) && text_similar(pt, &norm, 0.82)
                });
                if !is_stable {
                    any_unconfirmed = true;
                    continue;
                }
                if !force_retranslate
                    && let Some(reused) = active_boxes.iter().find(|ab| {
                        near_rect(ab.screen_rect, screen_rect, 12)
                            && text_similar(&normalize_text(&ab.source_text), &norm, 0.82)
                    })
                {
                    resolved[idx] = Some(OverlayBox {
                        session_id: frame.session_id,
                        seq: frame.seq,
                        screen_rect,
                        line_height: block.line_height,
                        translated_text: reused.translated_text.clone(),
                        source_text: reused.source_text.clone(),
                    });
                    continue;
                }
            }

            if let Some(ref g) = glossary
                && let Some(hit) = g.exact_match(&norm)
            {
                resolved[idx] = Some(OverlayBox {
                    session_id: frame.session_id,
                    seq: frame.seq,
                    screen_rect,
                    line_height: block.line_height,
                    translated_text: hit.to_string(),
                    source_text: block.text.clone(),
                });
                continue;
            }

            let key = CacheKey {
                source_text: &norm,
                source_lang: &config.source_lang,
                target_lang: &config.target_lang,
                provider_id: translator.id(),
                options_fingerprint: &opts_fp,
            };

            if !force_retranslate && let Ok(Some(hit)) = cache.get(&key) {
                resolved[idx] = Some(OverlayBox {
                    session_id: frame.session_id,
                    seq: frame.seq,
                    screen_rect,
                    line_height: block.line_height,
                    translated_text: hit,
                    source_text: block.text.clone(),
                });
                continue;
            }

            jobs.push(TranslationJob {
                idx,
                screen_rect,
                line_h: block.line_height,
                norm,
                raw_src: block.text.clone(),
            });
        }

        let mut cancelled = false;
        let total_jobs = jobs.len();

        if config.optimal {
            // Sequential 1-by-1 translation; cancel if a newer frame changes the screen (e.g. typing).
            for (pos, job) in jobs.into_iter().enumerate() {
                let current_boxes: Vec<OverlayBox> = resolved.iter().flatten().cloned().collect();
                publish_overlay(
                    &overlay_tx,
                    control.as_deref(),
                    OverlayState {
                        boxes: if current_boxes.is_empty() {
                            active_boxes.clone()
                        } else {
                            current_boxes
                        },
                        status: Some(format!("Menerjemahkan {}/{}", pos + 1, total_jobs)),
                    },
                );

                let req = TranslationRequest {
                    session_id: frame.session_id,
                    seq: frame.seq,
                    source_text: job.norm.clone(),
                    source_lang: config.source_lang.clone(),
                    target_lang: config.target_lang.clone(),
                };

                let result = loop {
                    let tr_fut = translator.translate(&req);
                    tokio::pin!(tr_fut);
                    tokio::select! {
                        res = &mut tr_fut => break Some(res),
                        maybe_next = frame_rx.recv() => {
                            let Some(newer) = maybe_next else {
                                break None;
                            };
                            if frame_diff_ratio(
                                &frame.data,
                                &newer.data,
                                frame.width,
                                frame.height,
                                config.diff_sample_step,
                                config.diff_channel_threshold,
                            ) >= config.diff_threshold {
                                prefetched_frame = Some(newer);
                                cancelled = true;
                                break None;
                            }
                        }
                    }
                };

                if cancelled {
                    tracing::debug!(
                        seq = frame.seq.0,
                        "optimal translation cancelled by screen change"
                    );
                    break;
                }

                if let Some(Ok(res)) = result {
                    let idx = job.idx;
                    resolved[idx] = Some(finalize_translation(
                        &config,
                        frame.session_id,
                        frame.seq,
                        job,
                        res.translated_text,
                        translator.id(),
                        &opts_fp,
                        &cache,
                        glossary.as_deref(),
                        history.as_deref(),
                    ));
                } else if let Some(Err(err)) = result {
                    tracing::warn!(seq = frame.seq.0, error = %err, "translation failed");
                }
            }
        } else if total_jobs > 0 {
            for (pos, job) in jobs.into_iter().enumerate() {
                let current_boxes: Vec<OverlayBox> = resolved.iter().flatten().cloned().collect();
                publish_overlay(
                    &overlay_tx,
                    control.as_deref(),
                    OverlayState {
                        boxes: if current_boxes.is_empty() {
                            active_boxes.clone()
                        } else {
                            current_boxes
                        },
                        status: Some(format!("Menerjemahkan {}/{}", pos + 1, total_jobs)),
                    },
                );

                let req = TranslationRequest {
                    session_id: frame.session_id,
                    seq: frame.seq,
                    source_text: job.norm.clone(),
                    source_lang: config.source_lang.clone(),
                    target_lang: config.target_lang.clone(),
                };
                match translator.translate(&req).await {
                    Ok(res) => {
                        let idx = job.idx;
                        resolved[idx] = Some(finalize_translation(
                            &config,
                            frame.session_id,
                            frame.seq,
                            job,
                            res.translated_text,
                            translator.id(),
                            &opts_fp,
                            &cache,
                            glossary.as_deref(),
                            history.as_deref(),
                        ));
                    }
                    Err(err) => {
                        tracing::warn!(seq = frame.seq.0, error = %err, "translation failed");
                    }
                }
            }
        }

        if cancelled {
            pending_optimal = next_pending_optimal;
            has_unconfirmed_optimal = true;
            publish_overlay(
                &overlay_tx,
                control.as_deref(),
                OverlayState {
                    boxes: active_boxes.clone(),
                    status: None,
                },
            );
            continue;
        }

        let overlay_boxes: Vec<OverlayBox> = resolved.into_iter().flatten().collect();

        tracing::debug!(
            seq = frame.seq.0,
            ocr_ms = ocr_res.elapsed_ms,
            translate_ms = translate_start.elapsed().as_millis() as u64,
            boxes = overlay_boxes.len(),
            optimal = config.optimal,
            "pipeline frame completed"
        );

        last_normalized_blocks = current_normalized;
        if config.optimal {
            pending_optimal = next_pending_optimal;
            has_unconfirmed_optimal = any_unconfirmed;
            if (any_unconfirmed && overlay_boxes.is_empty() && !active_boxes.is_empty())
                || (overlay_boxes_unchanged(&active_boxes, &overlay_boxes) && total_jobs == 0)
            {
                continue;
            }
        }
        active_boxes = overlay_boxes.clone();
        publish_overlay(
            &overlay_tx,
            control.as_deref(),
            OverlayState {
                boxes: overlay_boxes,
                status: None,
            },
        );
    }
}

async fn wait_control(control: Option<&PipelineControl>) {
    match control {
        Some(c) => c.notify.notified().await,
        None => std::future::pending::<()>().await,
    }
}

fn publish_overlay(
    overlay_tx: &watch::Sender<OverlayState>,
    control: Option<&PipelineControl>,
    state: OverlayState,
) {
    if control.is_some_and(PipelineControl::is_hidden) {
        let _ = overlay_tx.send(OverlayState::default());
    } else {
        let _ = overlay_tx.send(state);
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_translation(
    config: &PipelineConfig,
    session_id: SessionId,
    seq: FrameSeq,
    job: TranslationJob,
    raw_translated: String,
    provider_id: &str,
    opts_fp: &str,
    cache: &TranslationCache,
    glossary: Option<&Glossary>,
    history: Option<&TranslationHistory>,
) -> OverlayBox {
    let translated = match glossary {
        Some(g) => g.apply_terms(&raw_translated),
        None => raw_translated,
    };
    let key = CacheKey {
        source_text: &job.norm,
        source_lang: &config.source_lang,
        target_lang: &config.target_lang,
        provider_id,
        options_fingerprint: opts_fp,
    };
    if let Err(err) = cache.put(&key, &translated) {
        tracing::warn!(error = %err, "cache write failed");
    }
    if let Some(h) = history
        && let Err(err) = h.record(&NewHistoryEntry {
            source_lang: &config.source_lang,
            target_lang: &config.target_lang,
            source_text: &job.raw_src,
            translated_text: &translated,
            provider_id,
        })
    {
        tracing::warn!(error = %err, "history write failed");
    }
    OverlayBox {
        session_id,
        seq,
        screen_rect: job.screen_rect,
        line_height: job.line_h,
        translated_text: translated,
        source_text: job.raw_src,
    }
}

fn near_rect(a: ScreenRect, b: ScreenRect, tol_px: i32) -> bool {
    (a.x - b.x).abs() <= tol_px
        && (a.y - b.y).abs() <= tol_px
        && (a.width as i32 - b.width as i32).abs() <= tol_px * 2
        && (a.height as i32 - b.height as i32).abs() <= tol_px * 2
}

fn overlay_boxes_unchanged(prev: &[OverlayBox], next: &[OverlayBox]) -> bool {
    if prev.len() != next.len() {
        return false;
    }
    prev.iter().zip(next.iter()).all(|(a, b)| {
        a.translated_text == b.translated_text && near_rect(a.screen_rect, b.screen_rect, 4)
    })
}

fn strip_ocr_noise(s: &str) -> String {
    s.trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase()
}

/// Returns `true` when two OCR strings are within `min_ratio` normalized Levenshtein similarity.
fn text_similar(a: &str, b: &str, min_ratio: f32) -> bool {
    let ca: Vec<char> = strip_ocr_noise(a).chars().collect();
    let cb: Vec<char> = strip_ocr_noise(b).chars().collect();
    if ca.is_empty() && cb.is_empty() {
        return true;
    }
    if ca == cb {
        return true;
    }
    let max_len = ca.len().max(cb.len());
    if max_len == 0 {
        return true;
    }
    let mut prev: Vec<usize> = (0..=cb.len()).collect();
    let mut curr = vec![0usize; cb.len() + 1];
    for (i, &ac) in ca.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in cb.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    let dist = prev[cb.len()];
    (1.0 - (dist as f32 / max_len as f32)) >= min_ratio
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
        let (overlay_tx, overlay_rx) = watch::channel(OverlayState::default());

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
            None,
            None,
            None,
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

        let state = overlay_rx.borrow();
        assert_eq!(state.boxes.len(), 1);
        assert_eq!(state.boxes[0].translated_text, "[id] Hello Hero");
        assert_eq!(state.boxes[0].screen_rect.x, 60); // 50 + 0.1 * 100
        assert_eq!(state.boxes[0].screen_rect.y, 135); // 60 + 0.75 * 100
        assert_eq!(state.status, None);
    }

    #[tokio::test]
    async fn optimal_mode_waits_for_stable_text_across_two_frames() {
        let (frame_tx, frame_rx) = mpsc::channel(4);
        let (overlay_tx, mut overlay_rx) = watch::channel(OverlayState::default());

        let ocr: Arc<dyn OcrProvider> = Arc::new(StubOcrProvider {
            fixed_text: "Steady text".to_string(),
        });
        let translator: Arc<dyn TranslationProvider> = Arc::new(EchoTranslationProvider);
        let cache = Arc::new(TranslationCache::open_in_memory().expect("cache"));

        let cfg = PipelineConfig {
            optimal: true,
            ..PipelineConfig::default()
        };
        let handle = tokio::spawn(run_pipeline(
            cfg, frame_rx, ocr, translator, cache, overlay_tx, None, None, None,
        ));

        let mk_frame = |seq: u64| CapturedFrame {
            session_id: SessionId(1),
            seq: FrameSeq(seq),
            timestamp_ms: 0,
            width: 100,
            height: 100,
            dpi_scale: 1.0,
            origin: CaptureOrigin { x: 0, y: 0 },
            format: PixelFormat::Bgra8,
            data: Arc::from(vec![128u8; 100 * 100 * 4]),
        };

        // Frame 1: unconfirmed -> overlay stays empty
        frame_tx.send(mk_frame(1)).await.expect("send 1");
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        assert!(overlay_rx.borrow().boxes.is_empty());

        // Frame 2 (same pixel buffer, but unconfirmed optimal triggers OCR): confirmed -> published
        frame_tx.send(mk_frame(2)).await.expect("send 2");
        while overlay_rx.changed().await.is_ok() {
            if !overlay_rx.borrow().boxes.is_empty() && overlay_rx.borrow().status.is_none() {
                break;
            }
        }
        assert_eq!(overlay_rx.borrow().boxes.len(), 1);
        assert_eq!(
            overlay_rx.borrow().boxes[0].translated_text,
            "[id] Steady text"
        );

        drop(frame_tx);
        handle.await.expect("pipeline task");
    }

    #[test]
    fn text_similar_tolerates_trailing_ocr_noise() {
        assert!(text_similar("Link your phone", "Link your phone.", 0.82));
        assert!(text_similar("17:15", "17:15 |", 0.82));
        assert!(!text_similar("Home", "Settings", 0.82));
    }

    #[tokio::test]
    async fn control_hides_shows_and_retranslates() {
        let (frame_tx, frame_rx) = mpsc::channel(4);
        let (overlay_tx, mut overlay_rx) = watch::channel(OverlayState::default());

        let ocr: Arc<dyn OcrProvider> = Arc::new(StubOcrProvider {
            fixed_text: "Hello".to_string(),
        });
        let translator: Arc<dyn TranslationProvider> = Arc::new(EchoTranslationProvider);
        let cache = Arc::new(TranslationCache::open_in_memory().expect("cache"));
        let control = Arc::new(PipelineControl::default());

        let handle = tokio::spawn(run_pipeline(
            PipelineConfig::default(),
            frame_rx,
            ocr,
            translator,
            cache,
            overlay_tx,
            None,
            None,
            Some(Arc::clone(&control)),
        ));

        let frame = CapturedFrame {
            session_id: SessionId(1),
            seq: FrameSeq(1),
            timestamp_ms: 0,
            width: 64,
            height: 64,
            dpi_scale: 1.0,
            origin: CaptureOrigin { x: 0, y: 0 },
            format: PixelFormat::Bgra8,
            data: Arc::from(vec![100u8; 64 * 64 * 4]),
        };
        frame_tx.send(frame).await.expect("send");

        while overlay_rx.changed().await.is_ok() {
            if !overlay_rx.borrow().boxes.is_empty() && overlay_rx.borrow().status.is_none() {
                break;
            }
        }
        assert_eq!(overlay_rx.borrow().boxes.len(), 1);

        assert!(control.toggle_hidden());
        let _ = overlay_rx.changed().await;
        assert!(overlay_rx.borrow().boxes.is_empty());

        assert!(!control.toggle_hidden());
        let _ = overlay_rx.changed().await;
        assert_eq!(overlay_rx.borrow().boxes.len(), 1);

        control.trigger_retranslate();
        let _ = overlay_rx.changed().await;

        drop(frame_tx);
        handle.await.expect("pipeline");
    }
}
