//! Application lifecycle and service composition.

use std::path::PathBuf;
use std::sync::Arc;

use game_translator_cache::TranslationCache;
use game_translator_capture::{
    CaptureConfig, CaptureHandle, enumerate_windows, start_capture_session,
};
use game_translator_common::{OverlayState, SessionId, WindowInfo};
use game_translator_glossary::Glossary;
use game_translator_history::TranslationHistory;
use game_translator_ocr::{OcrProvider, OnnxOcrConfig, OnnxOcrProvider, StubOcrProvider};
use game_translator_overlay::{OverlayHandle, spawn_overlay};
use game_translator_pipeline::{PipelineConfig, PipelineControl, run_pipeline};
use game_translator_translation::{
    EchoTranslationProvider, OpenAiCompatibleConfig, OpenAiCompatibleProvider, TranslationProvider,
};
use thiserror::Error;
use tokio::sync::{mpsc, watch};

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("capture error: {0}")]
    Capture(#[from] game_translator_capture::CaptureError),
    #[error("OCR error: {0}")]
    Ocr(#[from] game_translator_ocr::OcrError),
    #[error("translation error: {0}")]
    Translation(#[from] game_translator_translation::TranslationError),
    #[error("cache error: {0}")]
    Cache(#[from] game_translator_cache::CacheError),
    #[error("glossary error: {0}")]
    Glossary(#[from] game_translator_glossary::GlossaryError),
    #[error("history error: {0}")]
    History(#[from] game_translator_history::HistoryError),
    #[error("overlay error: {0}")]
    Overlay(#[from] game_translator_overlay::OverlayError),
    #[error("no matching window found")]
    WindowNotFound,
    #[error("multiple windows matched; use --window-id instead:\n{0}")]
    AmbiguousWindow(String),
}

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub window_id: Option<u64>,
    pub window_title_query: Option<String>,
    pub target_fps: u32,
    pub source_lang: String,
    pub target_lang: String,
    pub translation_base_url: String,
    pub translation_model: String,
    pub translation_api_key: Option<String>,
    pub cache_db_path: PathBuf,
    pub glossary_path: PathBuf,
    pub history_db_path: PathBuf,
    pub onnx_ocr: OnnxOcrConfig,
    pub use_stub_ocr: bool,
    pub use_echo_translation: bool,
    pub optimal: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        let local = OpenAiCompatibleConfig::local_ollama("qwen2.5:3b");
        Self {
            window_id: None,
            window_title_query: None,
            target_fps: 4,
            source_lang: "en".to_string(),
            target_lang: "id".to_string(),
            translation_base_url: local.base_url,
            translation_model: local.model,
            translation_api_key: None,
            cache_db_path: PathBuf::from("data/translation_cache.sqlite"),
            glossary_path: PathBuf::from("data/glossary.json"),
            history_db_path: PathBuf::from("data/translation_history.sqlite"),
            onnx_ocr: OnnxOcrConfig::default(),
            use_stub_ocr: false,
            use_echo_translation: false,
            optimal: false,
        }
    }
}

pub fn list_capturable_windows() -> Result<Vec<WindowInfo>, CoreError> {
    Ok(enumerate_windows()?)
}

fn match_window(
    windows: Vec<WindowInfo>,
    window_id: Option<u64>,
    window_title_query: Option<&str>,
) -> Result<WindowInfo, CoreError> {
    if let Some(id) = window_id {
        return windows
            .into_iter()
            .find(|w| w.id == id)
            .ok_or(CoreError::WindowNotFound);
    }
    if let Some(query) = window_title_query {
        let q = query.to_lowercase();
        let mut matches: Vec<WindowInfo> = windows
            .into_iter()
            .filter(|w| {
                w.title.to_lowercase().contains(&q) || w.process_name.to_lowercase().contains(&q)
            })
            .collect();
        return match matches.len() {
            0 => Err(CoreError::WindowNotFound),
            1 => Ok(matches.remove(0)),
            _ => {
                let list = matches
                    .iter()
                    .map(|w| format!("  {} [{}] {}", w.id, w.process_name, w.title))
                    .collect::<Vec<_>>()
                    .join("\n");
                Err(CoreError::AmbiguousWindow(list))
            }
        };
    }
    Err(CoreError::WindowNotFound)
}

fn resolve_window(config: &AppConfig) -> Result<WindowInfo, CoreError> {
    let windows = enumerate_windows()?;
    match_window(
        windows,
        config.window_id,
        config.window_title_query.as_deref(),
    )
}

pub struct SessionHandle {
    pub window: WindowInfo,
    pub control: Arc<PipelineControl>,
    capture_handle: CaptureHandle,
    pipeline_task: tokio::task::JoinHandle<()>,
    overlay_handle: OverlayHandle,
}

impl SessionHandle {
    pub async fn stop(self) {
        self.capture_handle.stop();
        let _ = self.pipeline_task.await;
        self.overlay_handle.close();
    }
}

pub fn start_session(config: AppConfig) -> Result<SessionHandle, CoreError> {
    let target = resolve_window(&config)?;
    tracing::info!(
        window_id = target.id,
        title = %target.title,
        process = %target.process_name,
        "selected target window"
    );

    let session_id = SessionId(1);
    let cache = Arc::new(TranslationCache::open(&config.cache_db_path)?);
    let glossary = Arc::new(Glossary::load(&config.glossary_path)?);
    let history = Arc::new(TranslationHistory::open(&config.history_db_path)?);

    let ocr: Arc<dyn OcrProvider> = if config.use_stub_ocr {
        Arc::new(StubOcrProvider {
            fixed_text: "Sample game dialogue".to_string(),
        })
    } else {
        Arc::new(OnnxOcrProvider::load(config.onnx_ocr.clone())?)
    };

    let translator: Arc<dyn TranslationProvider> = if config.use_echo_translation {
        Arc::new(EchoTranslationProvider)
    } else {
        let mut tr_cfg = OpenAiCompatibleConfig::local_ollama(config.translation_model.clone());
        tr_cfg.base_url = config.translation_base_url.clone();
        tr_cfg.api_key = config.translation_api_key.clone();
        if tr_cfg.api_key.is_some() {
            tr_cfg.provider_id = "cloud-openai-compat".to_string();
        }
        Arc::new(OpenAiCompatibleProvider::new(tr_cfg)?)
    };

    let (overlay_tx, overlay_rx) = watch::channel(OverlayState::default());
    let overlay_handle = spawn_overlay(overlay_rx)?;

    // Bounded capacity 2: capture drops stale frames when pipeline is busy.
    let (frame_tx, frame_rx) = mpsc::channel(2);
    let capture_handle = start_capture_session(
        CaptureConfig {
            session_id,
            window_id: target.id,
            target_fps: config.target_fps,
        },
        frame_tx,
    )?;

    let control = Arc::new(PipelineControl::default());
    let pipeline_task = tokio::spawn(run_pipeline(
        PipelineConfig {
            session_id,
            source_lang: config.source_lang,
            target_lang: config.target_lang,
            optimal: config.optimal,
            ..PipelineConfig::default()
        },
        frame_rx,
        ocr,
        translator,
        cache,
        overlay_tx,
        Some(glossary),
        Some(history),
        Some(Arc::clone(&control)),
    ));

    Ok(SessionHandle {
        window: target,
        control,
        capture_handle,
        pipeline_task,
        overlay_handle,
    })
}

pub async fn run_session(config: AppConfig) -> Result<(), CoreError> {
    let handle = start_session(config)?;

    tracing::info!("translator running; press Ctrl+C to stop");
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("shutting down");

    handle.stop().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use game_translator_common::ScreenRect;

    use super::*;

    fn win(id: u64, title: &str, process_name: &str) -> WindowInfo {
        WindowInfo {
            id,
            title: title.to_string(),
            process_name: process_name.to_string(),
            bounds: ScreenRect {
                x: 0,
                y: 0,
                width: 1280,
                height: 720,
            },
            dpi_scale: 96,
        }
    }

    #[test]
    fn matches_window_by_id_title_or_process() {
        let list = vec![win(2819954, "scrcpy - ZTE 8045", "cmd.exe")];
        assert_eq!(
            match_window(list.clone(), Some(2819954), None)
                .ok()
                .map(|w| w.id),
            Some(2819954)
        );
        assert_eq!(
            match_window(list.clone(), None, Some("ZTE 8045"))
                .ok()
                .map(|w| w.id),
            Some(2819954)
        );
        assert_eq!(
            match_window(list.clone(), None, Some("cmd.exe"))
                .ok()
                .map(|w| w.id),
            Some(2819954)
        );
        assert!(matches!(
            match_window(list, None, Some("missing")),
            Err(CoreError::WindowNotFound)
        ));
    }
}
