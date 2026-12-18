use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::sync::{Arc, Mutex, mpsc as std_mpsc};

use game_translator_common::OverlayState;
use tokio::sync::watch;
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    BeginPaint, CreateFontW, CreateSolidBrush, DT_CALCRECT, DT_LEFT, DT_TOP, DT_WORDBREAK,
    DeleteObject, DrawTextW, EndPaint, FillRect, FrameRect, InvalidateRect, PAINTSTRUCT,
    SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, GWLP_USERDATA, GetMessageW,
    GetSystemMetrics, GetWindowLongPtrW, LWA_COLORKEY, MSG, PostMessageW, PostQuitMessage,
    RegisterClassW, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
    SW_SHOWNOACTIVATE, SetLayeredWindowAttributes, SetWindowLongPtrW, ShowWindow, TranslateMessage,
    WM_APP, WM_CLOSE, WM_DESTROY, WM_PAINT, WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};
use windows::core::PCWSTR;

use crate::{OverlayError, OverlayHandle};

const WM_APP_REDRAW: u32 = WM_APP + 1;

struct OverlayStateData {
    snapshot: Arc<Mutex<OverlayState>>,
    vx: i32,
    vy: i32,
}

fn to_wide(s: &str) -> Vec<u16> {
    OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

pub fn post_close(hwnd_raw: usize) {
    if hwnd_raw == 0 {
        return;
    }
    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    // SAFETY: `PostMessageW` is thread-safe for posting `WM_CLOSE` to an existing HWND.
    unsafe {
        let _ = PostMessageW(hwnd, WM_CLOSE, WPARAM(0), LPARAM(0));
    }
}

pub fn spawn_overlay(
    mut overlay_rx: watch::Receiver<OverlayState>,
) -> Result<OverlayHandle, OverlayError> {
    // SAFETY: Ensure virtual screen metrics and overlay coordinates use physical pixels.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    let (init_tx, init_rx) = std_mpsc::sync_channel::<Result<usize, String>>(1);
    let snapshot_shared = Arc::new(Mutex::new(OverlayState::default()));
    let snapshot_ui = Arc::clone(&snapshot_shared);

    let join = std::thread::Builder::new()
        .name("native-overlay".to_string())
        .spawn(move || {
            let class_name = to_wide("GameTranslatorOverlayClass");
            let window_title = to_wide("Game Translator Overlay");

            // SAFETY: Registers a Win32 window class and creates a layered, topmost, click-through popup window.
            let (hwnd, vx, vy) = unsafe {
                let wc = WNDCLASSW {
                    lpfnWndProc: Some(overlay_wnd_proc),
                    lpszClassName: PCWSTR(class_name.as_ptr()),
                    hbrBackground: CreateSolidBrush(COLORREF(0x00000000)),
                    ..Default::default()
                };
                RegisterClassW(&wc);

                let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
                let vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
                let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1);
                let vh = GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1);

                let state = Box::new(OverlayStateData {
                    snapshot: snapshot_ui,
                    vx,
                    vy,
                });
                let state_ptr = Box::into_raw(state);

                let hwnd = match CreateWindowExW(
                    WS_EX_LAYERED
                        | WS_EX_TRANSPARENT
                        | WS_EX_TOPMOST
                        | WS_EX_TOOLWINDOW
                        | WS_EX_NOACTIVATE,
                    PCWSTR(class_name.as_ptr()),
                    PCWSTR(window_title.as_ptr()),
                    WS_POPUP,
                    vx,
                    vy,
                    vw,
                    vh,
                    None,
                    None,
                    None,
                    Some(state_ptr as *const core::ffi::c_void),
                ) {
                    Ok(h) => h,
                    Err(e) => {
                        drop(Box::from_raw(state_ptr));
                        let _ = init_tx.send(Err(e.to_string()));
                        return;
                    }
                };

                SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr as isize);
                let _ = SetLayeredWindowAttributes(hwnd, COLORREF(0x00000000), 255, LWA_COLORKEY);
                let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                (hwnd, vx, vy)
            };

            let hwnd_raw = hwnd.0 as usize;
            let _ = init_tx.send(Ok(hwnd_raw));

            let snapshot_watcher = Arc::clone(&snapshot_shared);
            let watcher_join = std::thread::spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(_) => return,
                };
                rt.block_on(async move {
                    while overlay_rx.changed().await.is_ok() {
                        let latest = overlay_rx.borrow().clone();
                        if let Ok(mut guard) = snapshot_watcher.lock() {
                            *guard = latest;
                        }
                        let target = HWND(hwnd_raw as *mut core::ffi::c_void);
                        // SAFETY: `PostMessageW` is thread-safe.
                        unsafe {
                            let _ = PostMessageW(target, WM_APP_REDRAW, WPARAM(0), LPARAM(0));
                        }
                    }
                });
            });

            let _ = (vx, vy);
            // SAFETY: Standard Win32 message loop for the thread that created `hwnd`.
            unsafe {
                let mut msg = MSG::default();
                while GetMessageW(&mut msg, HWND::default(), 0, 0).as_bool() {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            let _ = watcher_join.join();
        })
        .map_err(|e| OverlayError::Platform(e.to_string()))?;

    let hwnd_raw = init_rx
        .recv()
        .map_err(|e| OverlayError::Platform(e.to_string()))?
        .map_err(OverlayError::Platform)?;

    Ok(OverlayHandle {
        hwnd_raw,
        join: Some(join),
    })
}

unsafe extern "system" fn overlay_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: Handles Win32 paint, redraw notification, and cleanup of `OverlayState` on `WM_DESTROY`.
    unsafe {
        match msg {
            WM_APP_REDRAW => {
                let _ = InvalidateRect(hwnd, None, true);
                LRESULT(0)
            }
            WM_PAINT => {
                let mut ps = PAINTSTRUCT::default();
                let hdc = BeginPaint(hwnd, &mut ps);
                let state_ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const OverlayStateData;
                if !state_ptr.is_null() {
                    let state = &*state_ptr;
                    if let Ok(snapshot) = state.snapshot.lock() {
                        let bg_brush = CreateSolidBrush(COLORREF(0x001E1612)); // BGR: RGB(18, 22, 30)
                        let border_brush = CreateSolidBrush(COLORREF(0x00FF8C50)); // BGR: RGB(80, 140, 255)
                        let font_name = to_wide("Segoe UI");
                        SetBkMode(hdc, TRANSPARENT);
                        SetTextColor(hdc, COLORREF(0x00FFF8F5));

                        for item in snapshot.boxes.iter() {
                            let left = item.screen_rect.x - state.vx;
                            let top = item.screen_rect.y - state.vy;
                            let box_w = item.screen_rect.width.max(40) as i32;
                            let min_h = item.screen_rect.height.max(18) as i32;
                            let font_h = item
                                .line_height
                                .unwrap_or(item.screen_rect.height)
                                .clamp(12, 30) as i32;

                            let font = CreateFontW(
                                font_h,
                                0,
                                0,
                                0,
                                600,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                PCWSTR(font_name.as_ptr()),
                            );
                            let old_font = SelectObject(hdc, font);

                            let mut text_w = OsStr::new(&item.translated_text)
                                .encode_wide()
                                .collect::<Vec<u16>>();

                            let mut calc_rect = RECT {
                                left: 0,
                                top: 0,
                                right: (box_w - 8).max(24),
                                bottom: 0,
                            };
                            DrawTextW(
                                hdc,
                                &mut text_w,
                                &mut calc_rect,
                                DT_CALCRECT | DT_LEFT | DT_TOP | DT_WORDBREAK,
                            );

                            let needed_w = (calc_rect.right - calc_rect.left) + 8;
                            let final_w = box_w.max(needed_w);
                            let needed_h = (calc_rect.bottom - calc_rect.top) + 4;
                            let mut rect = RECT {
                                left,
                                top,
                                right: left + final_w,
                                bottom: top + min_h.max(needed_h),
                            };
                            FillRect(hdc, &rect, bg_brush);
                            FrameRect(hdc, &rect, border_brush);

                            rect.left += 4;
                            rect.top += 2;
                            rect.right -= 4;
                            rect.bottom -= 2;

                            DrawTextW(hdc, &mut text_w, &mut rect, DT_LEFT | DT_TOP | DT_WORDBREAK);
                            SelectObject(hdc, old_font);
                            let _ = DeleteObject(font);
                        }

                        if let Some(status) = &snapshot.status {
                            let font = CreateFontW(
                                16,
                                0,
                                0,
                                0,
                                600,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                PCWSTR(font_name.as_ptr()),
                            );
                            let old_font = SelectObject(hdc, font);
                            let mut text_w = OsStr::new(status).encode_wide().collect::<Vec<u16>>();
                            let mut calc_rect = RECT::default();
                            DrawTextW(
                                hdc,
                                &mut text_w,
                                &mut calc_rect,
                                DT_CALCRECT | DT_LEFT | DT_TOP,
                            );
                            let mut pill = RECT {
                                left: 16 - state.vx,
                                top: 16 - state.vy,
                                right: (16 - state.vx) + (calc_rect.right - calc_rect.left) + 16,
                                bottom: (16 - state.vy) + (calc_rect.bottom - calc_rect.top) + 10,
                            };
                            FillRect(hdc, &pill, bg_brush);
                            FrameRect(hdc, &pill, border_brush);
                            pill.left += 8;
                            pill.top += 5;
                            DrawTextW(hdc, &mut text_w, &mut pill, DT_LEFT | DT_TOP);
                            SelectObject(hdc, old_font);
                            let _ = DeleteObject(font);
                        }

                        let _ = DeleteObject(bg_brush);
                        let _ = DeleteObject(border_brush);
                    }
                }
                let _ = EndPaint(hwnd, &ps);
                LRESULT(0)
            }
            WM_DESTROY => {
                let state_ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut OverlayStateData;
                if !state_ptr.is_null() {
                    SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                    drop(Box::from_raw(state_ptr));
                }
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }
}
