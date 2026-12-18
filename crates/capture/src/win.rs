use std::ffi::OsString;
use std::os::windows::ffi::OsStringExt;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use game_translator_common::{
    CaptureOrigin, CapturedFrame, FrameSeq, PixelFormat, ScreenRect, SessionId, WindowInfo,
};
use windows::Win32::Foundation::{BOOL, CloseHandle, HWND, LPARAM, RECT};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateCompatibleBitmap, CreateCompatibleDC,
    DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, GetDIBits, ReleaseDC, SelectObject,
};
use windows::Win32::Storage::Xps::{PRINT_WINDOW_FLAGS, PrintWindow};
use windows::Win32::System::Threading::{
    OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
};
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForWindow, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetWindowRect, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId,
    IsIconic, IsWindow, IsWindowVisible,
};
use windows::core::PWSTR;

use crate::CaptureError;

pub fn ensure_dpi_aware() {
    // SAFETY: Sets process-wide Per-Monitor DPI Awareness v2 so window rects and screen metrics
    // use physical pixels instead of virtualized 96-DPI coordinates.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

pub fn enumerate_windows() -> Result<Vec<WindowInfo>, CaptureError> {
    ensure_dpi_aware();
    let mut windows_list: Vec<WindowInfo> = Vec::new();
    let ptr = &mut windows_list as *mut Vec<WindowInfo>;

    // SAFETY: `ptr` points to `windows_list` on the stack for the synchronous duration of `EnumWindows`.
    let ok = unsafe { EnumWindows(Some(enum_window_proc), LPARAM(ptr as isize)) };
    if ok.is_err() {
        return Err(CaptureError::Platform("EnumWindows failed".to_string()));
    }

    Ok(windows_list)
}

unsafe extern "system" fn enum_window_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
    // SAFETY: `EnumWindows` guarantees valid `hwnd` and passes `lparam` from `enumerate_windows`.
    unsafe {
        // Keep minimized (IsIconic) windows selectable in the picker; capture_window_once
        // returns WindowUnavailable while minimized and resumes when restored.
        if !IsWindowVisible(hwnd).as_bool() {
            return BOOL(1);
        }

        let title_len = GetWindowTextLengthW(hwnd);
        if title_len <= 0 {
            return BOOL(1);
        }

        let mut buf = vec![0u16; (title_len as usize) + 1];
        let copied = GetWindowTextW(hwnd, &mut buf);
        if copied <= 0 {
            return BOOL(1);
        }
        let title = OsString::from_wide(&buf[..copied as usize])
            .to_string_lossy()
            .trim()
            .to_string();
        if title.is_empty() {
            return BOOL(1);
        }

        let mut rect = RECT::default();
        if GetWindowRect(hwnd, &mut rect).is_err() {
            return BOOL(1);
        }
        let width = (rect.right - rect.left).max(0) as u32;
        let height = (rect.bottom - rect.top).max(0) as u32;
        if width == 0 || height == 0 {
            return BOOL(1);
        }

        let dpi = GetDpiForWindow(hwnd);
        let process_name = query_process_name(hwnd).unwrap_or_default();

        let list = &mut *(lparam.0 as *mut Vec<WindowInfo>);
        list.push(WindowInfo {
            id: hwnd.0 as usize as u64,
            title,
            process_name,
            bounds: ScreenRect {
                x: rect.left,
                y: rect.top,
                width,
                height,
            },
            dpi_scale: if dpi == 0 { 96 } else { dpi },
        });
    }
    BOOL(1)
}

fn query_process_name(hwnd: HWND) -> Option<String> {
    let mut pid = 0u32;
    // SAFETY: `hwnd` is a valid window handle; `pid` is a valid mutable stack variable.
    unsafe {
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
    }
    if pid == 0 {
        return None;
    }

    // SAFETY: Opens process with limited query permission; handle is closed before returning.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }.ok()?;
    let mut buf = vec![0u16; 260];
    let mut len = buf.len() as u32;
    // SAFETY: `handle` is valid and `buf` has capacity `len`.
    let ok = unsafe {
        QueryFullProcessImageNameW(
            handle,
            PROCESS_NAME_WIN32,
            PWSTR(buf.as_mut_ptr()),
            &mut len,
        )
    };
    // SAFETY: `handle` is owned by this function.
    unsafe {
        let _ = CloseHandle(handle);
    }

    ok.ok()?;
    let full = OsString::from_wide(&buf[..len as usize])
        .to_string_lossy()
        .to_string();
    full.rsplit('\\').next().map(ToString::to_string)
}

pub fn capture_window_once(
    window_id: u64,
    session_id: SessionId,
    seq: FrameSeq,
) -> Result<CapturedFrame, CaptureError> {
    ensure_dpi_aware();
    let hwnd = HWND(window_id as usize as *mut core::ffi::c_void);

    // SAFETY: Checks window validity, visibility, and dimensions before allocating GDI resources.
    let (rect, dpi) = unsafe {
        if !IsWindow(hwnd).as_bool() {
            return Err(CaptureError::WindowNotFound(window_id));
        }
        if !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
            return Err(CaptureError::WindowUnavailable(window_id));
        }
        let mut rect = RECT::default();
        GetWindowRect(hwnd, &mut rect)
            .map_err(|e| CaptureError::Platform(format!("GetWindowRect: {e}")))?;
        let dpi = GetDpiForWindow(hwnd);
        (rect, if dpi == 0 { 96 } else { dpi })
    };

    let width = (rect.right - rect.left).max(0) as u32;
    let height = (rect.bottom - rect.top).max(0) as u32;
    if width == 0 || height == 0 {
        return Err(CaptureError::WindowUnavailable(window_id));
    }

    let mut pixels = vec![0u8; (width as usize) * (height as usize) * 4];

    // SAFETY: All GDI handles (`screen_dc`, `mem_dc`, `bitmap`) are checked for null and released before returning.
    unsafe {
        let screen_dc = GetDC(HWND::default());
        if screen_dc.is_invalid() {
            return Err(CaptureError::Platform("GetDC failed".to_string()));
        }

        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc.is_invalid() {
            ReleaseDC(HWND::default(), screen_dc);
            return Err(CaptureError::Platform(
                "CreateCompatibleDC failed".to_string(),
            ));
        }

        let bitmap = CreateCompatibleBitmap(screen_dc, width as i32, height as i32);
        if bitmap.is_invalid() {
            let _ = DeleteDC(mem_dc);
            ReleaseDC(HWND::default(), screen_dc);
            return Err(CaptureError::Platform(
                "CreateCompatibleBitmap failed".to_string(),
            ));
        }

        let old_obj = SelectObject(mem_dc, bitmap);
        const PW_RENDERFULLCONTENT: PRINT_WINDOW_FLAGS = PRINT_WINDOW_FLAGS(0x00000002);
        let printed = PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT).as_bool();
        if !printed {
            SelectObject(mem_dc, old_obj);
            let _ = DeleteObject(bitmap);
            let _ = DeleteDC(mem_dc);
            ReleaseDC(HWND::default(), screen_dc);
            return Err(CaptureError::Platform("PrintWindow failed".to_string()));
        }

        let mut bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width as i32,
                biHeight: -(height as i32), // top-down
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };

        let scanlines = GetDIBits(
            mem_dc,
            bitmap,
            0,
            height,
            Some(pixels.as_mut_ptr() as *mut core::ffi::c_void),
            &mut bmi,
            DIB_RGB_COLORS,
        );

        SelectObject(mem_dc, old_obj);
        let _ = DeleteObject(bitmap);
        let _ = DeleteDC(mem_dc);
        ReleaseDC(HWND::default(), screen_dc);

        if scanlines == 0 {
            return Err(CaptureError::Platform("GetDIBits failed".to_string()));
        }
    }

    let timestamp_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);

    Ok(CapturedFrame {
        session_id,
        seq,
        timestamp_ms,
        width,
        height,
        dpi_scale: dpi as f32 / 96.0,
        origin: CaptureOrigin {
            x: rect.left,
            y: rect.top,
        },
        format: PixelFormat::Bgra8,
        data: Arc::from(pixels),
    })
}
