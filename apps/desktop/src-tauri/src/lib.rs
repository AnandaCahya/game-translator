mod hotkeys;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};

use game_translator_common::WindowInfo;
use game_translator_core::{AppConfig, SessionHandle, list_capturable_windows, start_session};
use game_translator_glossary::Glossary;
use game_translator_history::{HistoryEntry, TranslationHistory};
use game_translator_pipeline::PipelineControl;
use hotkeys::HotkeyManager;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, State};
use tokio::sync::Mutex;
use tracing_subscriber::EnvFilter;

pub struct AppState {
    session: Mutex<Option<SessionHandle>>,
    hotkeys: Mutex<Option<HotkeyManager>>,
    active_control: Arc<StdMutex<Option<Arc<PipelineControl>>>>,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            session: Mutex::new(None),
            hotkeys: Mutex::new(None),
            active_control: Arc::new(StdMutex::new(None)),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StartRequest {
    pub window_id: u64,
    pub source_lang: String,
    pub target_lang: String,
    pub target_fps: u32,
    pub translation_base_url: String,
    pub translation_model: String,
    pub optimal: bool,
    pub use_stub_ocr: bool,
    pub use_echo_translation: bool,
    #[serde(default = "default_retranslate_hotkey")]
    pub retranslate_hotkey: String,
    #[serde(default = "default_toggle_hide_hotkey")]
    pub toggle_hide_hotkey: String,
}

fn default_retranslate_hotkey() -> String {
    "Ctrl+Shift+R".to_string()
}

fn default_toggle_hide_hotkey() -> String {
    "Ctrl+Shift+H".to_string()
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionStatus {
    pub running: bool,
    pub hidden: bool,
    pub window: Option<WindowInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Profile {
    pub name: String,
    pub source_lang: String,
    pub target_lang: String,
    pub target_fps: u32,
    pub translation_base_url: String,
    pub translation_model: String,
    pub optimal: bool,
    pub use_stub_ocr: bool,
    pub use_echo_translation: bool,
    #[serde(default)]
    pub window_query: String,
    #[serde(default = "default_retranslate_hotkey")]
    pub retranslate_hotkey: String,
    #[serde(default = "default_toggle_hide_hotkey")]
    pub toggle_hide_hotkey: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProfilesStore {
    pub active_profile: String,
    pub profiles: Vec<Profile>,
}

impl Default for ProfilesStore {
    fn default() -> Self {
        Self {
            active_profile: "Default".to_string(),
            profiles: vec![Profile {
                name: "Default".to_string(),
                source_lang: "en".to_string(),
                target_lang: "id".to_string(),
                target_fps: 4,
                translation_base_url: "http://127.0.0.1:11434/v1".to_string(),
                translation_model: "qwen2.5:3b".to_string(),
                optimal: false,
                use_stub_ocr: false,
                use_echo_translation: false,
                window_query: String::new(),
                retranslate_hotkey: default_retranslate_hotkey(),
                toggle_hide_hotkey: default_toggle_hide_hotkey(),
            }],
        }
    }
}

/// Resolves the directory containing `models/` (repo root in dev, exe dir or `%LOCALAPPDATA%\GameTranslator` when installed).
fn resolve_models_root() -> PathBuf {
    let candidates = [std::env::current_dir().ok(), std::env::current_exe().ok()];
    for start in candidates.into_iter().flatten() {
        for ancestor in start.ancestors() {
            if ancestor.join("models/ocr/det.onnx").exists() || ancestor.join("models").is_dir() {
                return ancestor.to_path_buf();
            }
        }
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        let app_dir = PathBuf::from(local_app_data).join("GameTranslator");
        if app_dir.join("models").is_dir() {
            return app_dir;
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// Resolves the writable `data/` directory: `<repo_root>/data` in dev, or `%LOCALAPPDATA%\GameTranslator\data` when installed.
fn resolve_data_dir() -> PathBuf {
    let candidates = [std::env::current_dir().ok(), std::env::current_exe().ok()];
    for start in candidates.into_iter().flatten() {
        for ancestor in start.ancestors() {
            if ancestor.join("Cargo.toml").exists() && ancestor.join("crates").is_dir() {
                return ancestor.join("data");
            }
        }
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local_app_data)
            .join("GameTranslator")
            .join("data");
    }
    PathBuf::from("data")
}

fn profiles_file_path() -> PathBuf {
    resolve_data_dir().join("profiles.json")
}

fn load_profiles_from_path(path: &Path) -> Result<ProfilesStore, String> {
    if !path.exists() {
        return Ok(ProfilesStore::default());
    }
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read profiles: {e}"))?;
    let store: ProfilesStore =
        serde_json::from_str(&raw).map_err(|e| format!("parse profiles: {e}"))?;
    if store.profiles.is_empty() {
        return Ok(ProfilesStore::default());
    }
    Ok(store)
}

fn save_profiles_to_path(path: &Path, mut store: ProfilesStore) -> Result<ProfilesStore, String> {
    for p in &mut store.profiles {
        p.name = p.name.trim().to_string();
        if p.name.is_empty() {
            return Err("Profile name cannot be empty.".to_string());
        }
    }
    if store.profiles.is_empty() {
        return Err("At least one profile is required.".to_string());
    }
    if !store
        .profiles
        .iter()
        .any(|p| p.name == store.active_profile)
    {
        store.active_profile = store.profiles[0].name.clone();
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create profiles dir: {e}"))?;
    }
    let json = serde_json::to_string_pretty(&store).map_err(|e| format!("encode profiles: {e}"))?;
    std::fs::write(path, json).map_err(|e| format!("write profiles: {e}"))?;
    Ok(store)
}

fn validate_and_build_config(req: StartRequest) -> Result<AppConfig, String> {
    if req.window_id == 0 {
        return Err("Select a target window first.".to_string());
    }
    let source_lang = req.source_lang.trim().to_string();
    let target_lang = req.target_lang.trim().to_string();
    if source_lang.is_empty() || target_lang.is_empty() {
        return Err("Source and target languages cannot be empty.".to_string());
    }
    if !(1..=60).contains(&req.target_fps) {
        return Err("FPS must be between 1 and 60.".to_string());
    }

    let base_url = req.translation_base_url.trim().to_string();
    let model = req.translation_model.trim().to_string();
    if !req.use_echo_translation {
        if !(base_url.starts_with("http://") || base_url.starts_with("https://")) {
            return Err("Translation base URL must start with http:// or https://.".to_string());
        }
        if model.is_empty() {
            return Err("Translation model cannot be empty.".to_string());
        }
    }

    let models_root = resolve_models_root();
    let data_dir = resolve_data_dir();
    let mut onnx_ocr = AppConfig::default().onnx_ocr;
    onnx_ocr.det_model_path = models_root.join("models/ocr/det.onnx");
    onnx_ocr.rec_model_path = models_root.join("models/ocr/rec.onnx");
    onnx_ocr.dict_path = models_root.join("models/ocr/dict.txt");

    Ok(AppConfig {
        window_id: Some(req.window_id),
        target_fps: req.target_fps,
        source_lang,
        target_lang,
        translation_base_url: base_url,
        translation_model: model,
        translation_api_key: std::env::var("GAME_TRANSLATOR_API_KEY").ok(),
        cache_db_path: data_dir.join("translation_cache.sqlite"),
        glossary_path: data_dir.join("glossary.json"),
        history_db_path: data_dir.join("translation_history.sqlite"),
        onnx_ocr,
        optimal: req.optimal,
        use_stub_ocr: req.use_stub_ocr,
        use_echo_translation: req.use_echo_translation,
        ..AppConfig::default()
    })
}

#[tauri::command]
async fn list_windows() -> Result<Vec<WindowInfo>, String> {
    tokio::task::spawn_blocking(list_capturable_windows)
        .await
        .map_err(|e| format!("failed to join window list task: {e}"))?
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn get_status(state: State<'_, AppState>) -> Result<SessionStatus, String> {
    let guard = state.session.lock().await;
    Ok(SessionStatus {
        running: guard.is_some(),
        hidden: guard.as_ref().is_some_and(|h| h.control.is_hidden()),
        window: guard.as_ref().map(|h| h.window.clone()),
    })
}

#[tauri::command]
async fn load_profiles() -> Result<ProfilesStore, String> {
    let path = profiles_file_path();
    tokio::task::spawn_blocking(move || load_profiles_from_path(&path))
        .await
        .map_err(|e| format!("failed to join load_profiles task: {e}"))?
}

#[tauri::command]
async fn save_profiles(store: ProfilesStore) -> Result<ProfilesStore, String> {
    let path = profiles_file_path();
    tokio::task::spawn_blocking(move || save_profiles_to_path(&path, store))
        .await
        .map_err(|e| format!("failed to join save_profiles task: {e}"))?
}

#[tauri::command]
async fn load_glossary() -> Result<Glossary, String> {
    let path = resolve_data_dir().join("glossary.json");
    tokio::task::spawn_blocking(move || Glossary::load(&path).map_err(|e| e.to_string()))
        .await
        .map_err(|e| format!("failed to join load_glossary task: {e}"))?
}

#[tauri::command]
async fn save_glossary(glossary: Glossary) -> Result<Glossary, String> {
    let path = resolve_data_dir().join("glossary.json");
    tokio::task::spawn_blocking(move || {
        glossary.save(&path).map_err(|e| e.to_string())?;
        Ok(glossary)
    })
    .await
    .map_err(|e| format!("failed to join save_glossary task: {e}"))?
}

#[tauri::command]
async fn list_history(
    search: Option<String>,
    limit: Option<usize>,
) -> Result<Vec<HistoryEntry>, String> {
    let path = resolve_data_dir().join("translation_history.sqlite");
    tokio::task::spawn_blocking(move || {
        let history = TranslationHistory::open(&path).map_err(|e| e.to_string())?;
        history
            .recent(limit.unwrap_or(100), search.as_deref())
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("failed to join list_history task: {e}"))?
}

#[tauri::command]
async fn clear_history() -> Result<(), String> {
    let path = resolve_data_dir().join("translation_history.sqlite");
    tokio::task::spawn_blocking(move || {
        let history = TranslationHistory::open(&path).map_err(|e| e.to_string())?;
        history.clear().map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("failed to join clear_history task: {e}"))?
}

#[tauri::command]
async fn export_history_tsv(search: Option<String>) -> Result<String, String> {
    let path = resolve_data_dir().join("translation_history.sqlite");
    tokio::task::spawn_blocking(move || {
        let history = TranslationHistory::open(&path).map_err(|e| e.to_string())?;
        let entries = history
            .recent(500, search.as_deref())
            .map_err(|e| e.to_string())?;
        Ok(TranslationHistory::export_tsv(&entries))
    })
    .await
    .map_err(|e| format!("failed to join export_history_tsv task: {e}"))?
}

async fn apply_hotkey_registration(
    state: &AppState,
    app: &AppHandle,
    retranslate_hotkey: &str,
    toggle_hide_hotkey: &str,
) -> Result<(), String> {
    let mut hk_guard = state.hotkeys.lock().await;
    if let Some(prev) = hk_guard.take() {
        prev.stop();
    }

    let ctrl_for_retranslate = Arc::clone(&state.active_control);
    let ctrl_for_hide = Arc::clone(&state.active_control);
    let app_for_hide = app.clone();

    let manager = HotkeyManager::start(
        retranslate_hotkey,
        toggle_hide_hotkey,
        Arc::new(move || {
            if let Ok(guard) = ctrl_for_retranslate.lock()
                && let Some(c) = guard.as_ref()
            {
                c.trigger_retranslate();
            }
        }),
        Arc::new(move || {
            if let Ok(guard) = ctrl_for_hide.lock()
                && let Some(c) = guard.as_ref()
            {
                let hidden = c.toggle_hidden();
                let _ = app_for_hide.emit("overlay-visibility", hidden);
            }
        }),
    )?;
    *hk_guard = Some(manager);
    Ok(())
}

#[tauri::command]
async fn start_translation(
    app: AppHandle,
    state: State<'_, AppState>,
    req: StartRequest,
) -> Result<SessionStatus, String> {
    let retranslate_hotkey = req.retranslate_hotkey.clone();
    let toggle_hide_hotkey = req.toggle_hide_hotkey.clone();
    hotkeys::validate_hotkey_pair(&retranslate_hotkey, &toggle_hide_hotkey)?;

    let config = validate_and_build_config(req)?;
    let mut guard = state.session.lock().await;

    if let Some(prev) = guard.take() {
        if let Ok(mut ctrl_guard) = state.active_control.lock() {
            *ctrl_guard = None;
        }
        prev.stop().await;
    }

    let handle = tokio::task::spawn_blocking(move || start_session(config))
        .await
        .map_err(|e| format!("failed to join session start task: {e}"))?
        .map_err(|e| e.to_string())?;

    if let Ok(mut ctrl_guard) = state.active_control.lock() {
        *ctrl_guard = Some(Arc::clone(&handle.control));
    }

    if let Err(err) =
        apply_hotkey_registration(&state, &app, &retranslate_hotkey, &toggle_hide_hotkey).await
    {
        if let Ok(mut ctrl_guard) = state.active_control.lock() {
            *ctrl_guard = None;
        }
        handle.stop().await;
        return Err(err);
    }

    let status = SessionStatus {
        running: true,
        hidden: handle.control.is_hidden(),
        window: Some(handle.window.clone()),
    };
    *guard = Some(handle);
    Ok(status)
}

#[tauri::command]
async fn stop_translation(state: State<'_, AppState>) -> Result<SessionStatus, String> {
    if let Ok(mut ctrl_guard) = state.active_control.lock() {
        *ctrl_guard = None;
    }
    if let Some(hk) = state.hotkeys.lock().await.take() {
        hk.stop();
    }
    let handle = {
        let mut guard = state.session.lock().await;
        guard.take()
    };
    if let Some(h) = handle {
        h.stop().await;
    }
    Ok(SessionStatus {
        running: false,
        hidden: false,
        window: None,
    })
}

#[tauri::command]
async fn retranslate_now(state: State<'_, AppState>) -> Result<(), String> {
    let guard = state.session.lock().await;
    let handle = guard
        .as_ref()
        .ok_or_else(|| "Translation session is not running.".to_string())?;
    handle.control.trigger_retranslate();
    Ok(())
}

#[tauri::command]
async fn toggle_overlay_visibility(state: State<'_, AppState>) -> Result<SessionStatus, String> {
    let guard = state.session.lock().await;
    let handle = guard
        .as_ref()
        .ok_or_else(|| "Translation session is not running.".to_string())?;
    let hidden = handle.control.toggle_hidden();
    Ok(SessionStatus {
        running: true,
        hidden,
        window: Some(handle.window.clone()),
    })
}

#[tauri::command]
async fn update_hotkeys(
    app: AppHandle,
    state: State<'_, AppState>,
    retranslate_hotkey: String,
    toggle_hide_hotkey: String,
) -> Result<(), String> {
    hotkeys::validate_hotkey_pair(&retranslate_hotkey, &toggle_hide_hotkey)?;
    let is_running = state.session.lock().await.is_some();
    if is_running {
        apply_hotkey_registration(&state, &app, &retranslate_hotkey, &toggle_hide_hotkey).await?;
    }
    Ok(())
}

pub fn run() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .try_init();

    tauri::Builder::default()
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            list_windows,
            get_status,
            load_profiles,
            save_profiles,
            load_glossary,
            save_glossary,
            list_history,
            clear_history,
            export_history_tsv,
            start_translation,
            stop_translation,
            retranslate_now,
            toggle_overlay_visibility,
            update_hotkeys
        ])
        .run(tauri::generate_context!())
        .unwrap_or_else(|err| {
            tracing::error!(%err, "error while running tauri application");
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_req() -> StartRequest {
        StartRequest {
            window_id: 12345,
            source_lang: "en".to_string(),
            target_lang: "id".to_string(),
            target_fps: 4,
            translation_base_url: "http://127.0.0.1:11434/v1".to_string(),
            translation_model: "qwen2.5:3b".to_string(),
            optimal: true,
            use_stub_ocr: false,
            use_echo_translation: false,
            retranslate_hotkey: default_retranslate_hotkey(),
            toggle_hide_hotkey: default_toggle_hide_hotkey(),
        }
    }

    #[test]
    fn accepts_valid_start_request() {
        let cfg = validate_and_build_config(valid_req()).expect("valid request");
        assert_eq!(cfg.window_id, Some(12345));
        assert_eq!(cfg.target_fps, 4);
        assert!(cfg.optimal);
    }

    #[test]
    fn rejects_invalid_start_requests() {
        let mut req = valid_req();
        req.window_id = 0;
        assert!(validate_and_build_config(req).is_err());

        let mut req = valid_req();
        req.source_lang = "  ".to_string();
        assert!(validate_and_build_config(req).is_err());

        let mut req = valid_req();
        req.target_fps = 0;
        assert!(validate_and_build_config(req).is_err());

        let mut req = valid_req();
        req.target_fps = 61;
        assert!(validate_and_build_config(req).is_err());

        let mut req = valid_req();
        req.translation_base_url = "ftp://localhost".to_string();
        assert!(validate_and_build_config(req).is_err());

        let mut req = valid_req();
        req.use_echo_translation = true;
        req.translation_base_url = String::new();
        req.translation_model = String::new();
        assert!(validate_and_build_config(req).is_ok());
    }

    #[test]
    fn saves_and_loads_profiles() {
        let temp_dir = std::env::temp_dir().join(format!(
            "gt_profiles_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let path = temp_dir.join("profiles.json");

        let mut store = ProfilesStore::default();
        store.profiles.push(Profile {
            name: "ZTE 8045".to_string(),
            source_lang: "ja".to_string(),
            target_lang: "id".to_string(),
            target_fps: 3,
            translation_base_url: "http://127.0.0.1:11434/v1".to_string(),
            translation_model: "qwen2.5:3b".to_string(),
            optimal: true,
            use_stub_ocr: false,
            use_echo_translation: false,
            window_query: "ZTE 8045".to_string(),
            retranslate_hotkey: default_retranslate_hotkey(),
            toggle_hide_hotkey: default_toggle_hide_hotkey(),
        });
        store.active_profile = "ZTE 8045".to_string();

        let saved = save_profiles_to_path(&path, store).expect("save profiles");
        let loaded = load_profiles_from_path(&path).expect("load profiles");
        assert_eq!(loaded, saved);
        assert_eq!(loaded.active_profile, "ZTE 8045");

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
