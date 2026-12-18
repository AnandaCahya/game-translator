use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::sync::{Arc, mpsc as std_mpsc};
use std::thread::JoinHandle;

use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    HOT_KEY_MODIFIERS, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, MOD_WIN, RegisterHotKey,
    UnregisterHotKey,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW, HWND_MESSAGE,
    MSG, PostMessageW, PostQuitMessage, RegisterClassW, TranslateMessage, WM_CLOSE, WM_DESTROY,
    WM_HOTKEY, WNDCLASSW,
};
use windows::core::PCWSTR;

const HOTKEY_RETRANSLATE_ID: i32 = 1;
const HOTKEY_TOGGLE_HIDE_ID: i32 = 2;

pub type HotkeySpec = (u32, u32);

pub fn parse_hotkey(spec: &str) -> Result<HotkeySpec, String> {
    let parts: Vec<&str> = spec
        .split('+')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        return Err("Keybind cannot be empty.".to_string());
    }

    let mut mods = MOD_NOREPEAT.0;
    let mut main_vk: Option<u32> = None;

    for part in parts {
        match part.to_ascii_uppercase().as_str() {
            "CTRL" | "CONTROL" => mods |= MOD_CONTROL.0,
            "ALT" => mods |= MOD_ALT.0,
            "SHIFT" => mods |= MOD_SHIFT.0,
            "WIN" | "SUPER" => mods |= MOD_WIN.0,
            key => {
                if main_vk.is_some() {
                    return Err(format!("Keybind '{spec}' has multiple non-modifier keys."));
                }
                main_vk = Some(parse_vk(key)?);
            }
        }
    }

    let vk = main_vk.ok_or_else(|| format!("Keybind '{spec}' is missing a main key."))?;
    let is_fn_key = (0x70..=0x7B).contains(&vk);
    if mods == MOD_NOREPEAT.0 && !is_fn_key {
        return Err(format!(
            "Keybind '{spec}' needs a modifier (Ctrl, Alt, Shift) or F1–F12."
        ));
    }

    Ok((mods, vk))
}

fn parse_vk(key: &str) -> Result<u32, String> {
    if key.len() == 1 {
        let b = key.as_bytes()[0];
        if b.is_ascii_uppercase() || b.is_ascii_digit() {
            return Ok(b as u32);
        }
    }
    match key {
        "F1" => Ok(0x70),
        "F2" => Ok(0x71),
        "F3" => Ok(0x72),
        "F4" => Ok(0x73),
        "F5" => Ok(0x74),
        "F6" => Ok(0x75),
        "F7" => Ok(0x76),
        "F8" => Ok(0x77),
        "F9" => Ok(0x78),
        "F10" => Ok(0x79),
        "F11" => Ok(0x7A),
        "F12" => Ok(0x7B),
        "SPACE" => Ok(0x20),
        "TAB" => Ok(0x09),
        "ENTER" | "RETURN" => Ok(0x0D),
        "ESC" | "ESCAPE" => Ok(0x1B),
        "INSERT" => Ok(0x2D),
        "DELETE" | "DEL" => Ok(0x2E),
        "HOME" => Ok(0x24),
        "END" => Ok(0x23),
        "PAGEUP" | "PGUP" => Ok(0x21),
        "PAGEDOWN" | "PGDN" => Ok(0x22),
        "LEFT" => Ok(0x25),
        "UP" => Ok(0x26),
        "RIGHT" => Ok(0x27),
        "DOWN" => Ok(0x28),
        other => Err(format!("Unsupported key '{other}' in keybind.")),
    }
}

pub fn validate_hotkey_pair(
    retranslate_spec: &str,
    toggle_hide_spec: &str,
) -> Result<(HotkeySpec, HotkeySpec), String> {
    let a = parse_hotkey(retranslate_spec)?;
    let b = parse_hotkey(toggle_hide_spec)?;
    if a == b {
        return Err("Retranslate and Hide/Show keybinds cannot be the same.".to_string());
    }
    Ok((a, b))
}

pub struct HotkeyManager {
    hwnd_raw: usize,
    join: Option<JoinHandle<()>>,
}

impl HotkeyManager {
    pub fn start(
        retranslate_spec: &str,
        toggle_hide_spec: &str,
        on_retranslate: Arc<dyn Fn() + Send + Sync>,
        on_toggle_hide: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<Self, String> {
        let ((mods_r, vk_r), (mods_h, vk_h)) =
            validate_hotkey_pair(retranslate_spec, toggle_hide_spec)?;
        let retranslate_label = retranslate_spec.to_string();
        let toggle_hide_label = toggle_hide_spec.to_string();

        let (init_tx, init_rx) = std_mpsc::sync_channel::<Result<usize, String>>(1);

        let join = std::thread::Builder::new()
            .name("global-hotkeys".to_string())
            .spawn(move || {
                let class_name: Vec<u16> = OsStr::new("GameTranslatorHotkeyWindow")
                    .encode_wide()
                    .chain(std::iter::once(0))
                    .collect();

                // SAFETY: Registers a hidden message-only window and global hotkeys on this thread.
                let hwnd = unsafe {
                    let wc = WNDCLASSW {
                        lpfnWndProc: Some(hotkey_wnd_proc),
                        lpszClassName: PCWSTR(class_name.as_ptr()),
                        ..Default::default()
                    };
                    RegisterClassW(&wc);

                    match CreateWindowExW(
                        Default::default(),
                        PCWSTR(class_name.as_ptr()),
                        PCWSTR::null(),
                        Default::default(),
                        0,
                        0,
                        0,
                        0,
                        HWND_MESSAGE,
                        None,
                        None,
                        None,
                    ) {
                        Ok(h) => h,
                        Err(e) => {
                            let _ = init_tx.send(Err(format!("CreateWindowExW failed: {e}")));
                            return;
                        }
                    }
                };

                // SAFETY: `hwnd` is owned by this thread; unregister on error before destroying.
                unsafe {
                    if let Err(e) = RegisterHotKey(
                        hwnd,
                        HOTKEY_RETRANSLATE_ID,
                        HOT_KEY_MODIFIERS(mods_r),
                        vk_r,
                    ) {
                        let _ = DestroyWindow(hwnd);
                        let _ = init_tx.send(Err(format!(
                            "Failed to register Retranslate keybind '{retranslate_label}' (already in use?): {e}"
                        )));
                        return;
                    }
                    if let Err(e) = RegisterHotKey(
                        hwnd,
                        HOTKEY_TOGGLE_HIDE_ID,
                        HOT_KEY_MODIFIERS(mods_h),
                        vk_h,
                    ) {
                        let _ = UnregisterHotKey(hwnd, HOTKEY_RETRANSLATE_ID);
                        let _ = DestroyWindow(hwnd);
                        let _ = init_tx.send(Err(format!(
                            "Failed to register Hide/Show keybind '{toggle_hide_label}' (already in use?): {e}"
                        )));
                        return;
                    }
                }

                let _ = init_tx.send(Ok(hwnd.0 as usize));

                // SAFETY: Standard Win32 message loop for hotkey events on this thread.
                unsafe {
                    let mut msg = MSG::default();
                    while GetMessageW(&mut msg, HWND::default(), 0, 0).as_bool() {
                        if msg.message == WM_HOTKEY {
                            match msg.wParam.0 as i32 {
                                HOTKEY_RETRANSLATE_ID => on_retranslate(),
                                HOTKEY_TOGGLE_HIDE_ID => on_toggle_hide(),
                                _ => {}
                            }
                            continue;
                        }
                        let _ = TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                    let _ = UnregisterHotKey(hwnd, HOTKEY_RETRANSLATE_ID);
                    let _ = UnregisterHotKey(hwnd, HOTKEY_TOGGLE_HIDE_ID);
                }
            })
            .map_err(|e| format!("failed to spawn hotkey thread: {e}"))?;

        let hwnd_raw = init_rx
            .recv()
            .map_err(|e| format!("hotkey thread init failed: {e}"))??;

        Ok(Self {
            hwnd_raw,
            join: Some(join),
        })
    }

    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        if self.hwnd_raw != 0 {
            let hwnd = HWND(self.hwnd_raw as *mut core::ffi::c_void);
            self.hwnd_raw = 0;
            // SAFETY: `PostMessageW` is thread-safe for posting `WM_CLOSE`.
            unsafe {
                let _ = PostMessageW(hwnd, WM_CLOSE, WPARAM(0), LPARAM(0));
            }
        }
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for HotkeyManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

unsafe extern "system" fn hotkey_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: Handles window teardown for the message-only hotkey window.
    unsafe {
        if msg == WM_DESTROY {
            PostQuitMessage(0);
            return LRESULT(0);
        }
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_three_key_combinations() {
        let (mods, vk) = parse_hotkey("Ctrl+Shift+R").expect("3-key combo");
        assert_eq!(mods, MOD_CONTROL.0 | MOD_SHIFT.0 | MOD_NOREPEAT.0);
        assert_eq!(vk, b'R' as u32);

        let (mods2, vk2) = parse_hotkey("ctrl + alt + f9").expect("3-key fn combo");
        assert_eq!(mods2, MOD_CONTROL.0 | MOD_ALT.0 | MOD_NOREPEAT.0);
        assert_eq!(vk2, 0x78);

        let (mods3, vk3) = parse_hotkey("Ctrl+Alt+Shift+H").expect("4-key combo");
        assert_eq!(
            mods3,
            MOD_CONTROL.0 | MOD_ALT.0 | MOD_SHIFT.0 | MOD_NOREPEAT.0
        );
        assert_eq!(vk3, b'H' as u32);
    }

    #[test]
    fn rejects_invalid_or_duplicate_hotkeys() {
        assert!(parse_hotkey("").is_err());
        assert!(parse_hotkey("Ctrl+Shift").is_err());
        assert!(parse_hotkey("R").is_err());
        assert!(validate_hotkey_pair("Ctrl+Shift+R", "ctrl+shift+r").is_err());
        assert!(validate_hotkey_pair("Ctrl+Shift+R", "Ctrl+Shift+H").is_ok());
    }
}
