//! Non-invasive game window enumeration and frame capture.
//!
//! Platform-specific Windows APIs are isolated in the `win` module.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

use game_translator_common::{CapturedFrame, FrameSeq, SessionId, WindowInfo};
use thiserror::Error;
use tokio::sync::mpsc;

#[cfg(windows)]
mod win;

#[derive(Debug, Error)]
pub enum CaptureError {
    #[error("capture is only supported on Windows")]
    UnsupportedPlatform,
    #[error("window {0} not found or no longer valid")]
    WindowNotFound(u64),
    #[error("window {0} is minimized or has zero area")]
    WindowUnavailable(u64),
    #[error("capture failed: {0}")]
    Platform(String),
}

/// Configuration for a bounded capture session.
#[derive(Debug, Clone)]
pub struct CaptureConfig {
    pub session_id: SessionId,
    pub window_id: u64,
    pub target_fps: u32,
}

/// Handle to stop an active capture session.
pub struct CaptureHandle {
    stop_flag: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl CaptureHandle {
    /// Signals the capture thread to stop and waits for it to exit.
    pub fn stop(mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for CaptureHandle {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
    }
}

/// Enumerates visible top-level windows (including minimized) with non-empty titles.
pub fn enumerate_windows() -> Result<Vec<WindowInfo>, CaptureError> {
    #[cfg(windows)]
    {
        win::enumerate_windows()
    }
    #[cfg(not(windows))]
    {
        Err(CaptureError::UnsupportedPlatform)
    }
}

/// Captures a single frame from `window_id`.
///
/// `shortcut: uses PrintWindow(PW_RENDERFULLCONTENT) as initial capture path; upgrade to Windows Graphics Capture (WGC) frame pool when adding D3D11 staging.`
pub fn capture_window_once(
    window_id: u64,
    session_id: SessionId,
    seq: FrameSeq,
) -> Result<CapturedFrame, CaptureError> {
    #[cfg(windows)]
    {
        win::capture_window_once(window_id, session_id, seq)
    }
    #[cfg(not(windows))]
    {
        let _ = (window_id, session_id, seq);
        Err(CaptureError::UnsupportedPlatform)
    }
}

/// Starts a bounded background capture loop that drops stale frames when `tx` is full.
pub fn start_capture_session(
    config: CaptureConfig,
    tx: mpsc::Sender<CapturedFrame>,
) -> Result<CaptureHandle, CaptureError> {
    let fps = config.target_fps.clamp(1, 60);
    let interval = Duration::from_secs_f64(1.0 / fps as f64);
    let stop_flag = Arc::new(AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop_flag);

    let join = std::thread::Builder::new()
        .name(format!("capture-{}", config.session_id.0))
        .spawn(move || {
            let mut seq = 1u64;
            while !thread_stop.load(Ordering::Relaxed) {
                let tick_start = Instant::now();
                match capture_window_once(config.window_id, config.session_id, FrameSeq(seq)) {
                    Ok(frame) => {
                        seq = seq.saturating_add(1);
                        if let Err(mpsc::error::TrySendError::Closed(_)) = tx.try_send(frame) {
                            break;
                        }
                    }
                    Err(err) => {
                        tracing::debug!(window_id = config.window_id, error = %err, "capture tick skipped");
                    }
                }

                let elapsed = tick_start.elapsed();
                if elapsed < interval {
                    std::thread::sleep(interval - elapsed);
                }
            }
        })
        .map_err(|e| CaptureError::Platform(e.to_string()))?;

    Ok(CaptureHandle {
        stop_flag,
        join: Some(join),
    })
}
