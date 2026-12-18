//! Native transparent click-through floating-box overlay.

use game_translator_common::OverlayBox;
use thiserror::Error;
use tokio::sync::watch;

#[cfg(windows)]
mod win;

#[derive(Debug, Error)]
pub enum OverlayError {
    #[error("native overlay is only supported on Windows")]
    UnsupportedPlatform,
    #[error("overlay window error: {0}")]
    Platform(String),
}

/// Handle to signal the native overlay window to close.
pub struct OverlayHandle {
    #[cfg(windows)]
    hwnd_raw: usize,
    join: Option<std::thread::JoinHandle<()>>,
}

impl OverlayHandle {
    /// Closes the overlay window and waits for its UI thread to exit.
    pub fn close(mut self) {
        #[cfg(windows)]
        win::post_close(self.hwnd_raw);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for OverlayHandle {
    fn drop(&mut self) {
        #[cfg(windows)]
        win::post_close(self.hwnd_raw);
    }
}

/// Spawns the native transparent click-through overlay window on a dedicated Win32 message-loop thread.
pub fn spawn_overlay(
    overlay_rx: watch::Receiver<Vec<OverlayBox>>,
) -> Result<OverlayHandle, OverlayError> {
    #[cfg(windows)]
    {
        win::spawn_overlay(overlay_rx)
    }
    #[cfg(not(windows))]
    {
        let _ = overlay_rx;
        Err(OverlayError::UnsupportedPlatform)
    }
}
