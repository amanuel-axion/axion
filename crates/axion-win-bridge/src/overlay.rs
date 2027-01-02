//! Native Win32 transparent, click-through, topmost Skydive overlay.
//! Pure Rust + `user32.dll` / `gdi32.dll`, zero external crates, zero focus stealing.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct HighlightSpec {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub label: String,
    pub color_rgb: u32,
    pub expires_at: Option<Instant>,
}

#[derive(Clone, Debug, Default)]
pub struct OverlayState {
    pub highlight: Option<HighlightSpec>,
    pub caption: Option<(String, Option<Instant>)>,
}

impl OverlayState {
    #[must_use]
    pub fn has_active(&self, now: Instant) -> bool {
        let h_ok = self
            .highlight
            .as_ref()
            .is_some_and(|h| h.expires_at.is_none_or(|t| t > now));
        let c_ok = self
            .caption
            .as_ref()
            .is_some_and(|(_, exp)| exp.is_none_or(|t| t > now));
        h_ok || c_ok
    }

    pub fn prune_expired(&mut self, now: Instant) {
        if self
            .highlight
            .as_ref()
            .is_some_and(|h| h.expires_at.is_some_and(|t| t <= now))
        {
            self.highlight = None;
        }
        if self
            .caption
            .as_ref()
            .is_some_and(|(_, exp)| exp.is_some_and(|t| t <= now))
        {
            self.caption = None;
        }
    }
}

fn state_lock() -> &'static Mutex<OverlayState> {
    static STATE: OnceLock<Mutex<OverlayState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(OverlayState::default()))
}

/// Convert `0xRRGGBB` to Win32 `COLORREF` (`0x00BBGGRR`).
#[must_use]
pub const fn rgb_to_colorref(rgb: u32) -> u32 {
    let r = (rgb >> 16) & 0xff;
    let g = (rgb >> 8) & 0xff;
    let b = rgb & 0xff;
    (b << 16) | (g << 8) | r
}

#[cfg(windows)]
mod native {
    use super::{rgb_to_colorref, state_lock, HighlightSpec};
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::atomic::{AtomicIsize, Ordering};
    use std::sync::Once;
    use std::time::{Duration, Instant};

    const WS_POPUP: u32 = 0x8000_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_EX_LAYERED: u32 = 0x0008_0000;
    const WS_EX_TRANSPARENT: u32 = 0x0000_0020;
    const WS_EX_TOPMOST: u32 = 0x0000_0008;
    const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
    const WS_EX_NOACTIVATE: u32 = 0x0800_0000;

    const LWA_COLORKEY: u32 = 0x0000_0001;
    const SM_XVIRTUALSCREEN: i32 = 76;
    const SM_YVIRTUALSCREEN: i32 = 77;
    const SM_CXVIRTUALSCREEN: i32 = 78;
    const SM_CYVIRTUALSCREEN: i32 = 79;

    const WM_PAINT: u32 = 0x000F;
    const WM_ERASEBKGND: u32 = 0x0014;
    const PM_REMOVE: u32 = 0x0001;
    const PS_SOLID: i32 = 0;
    const NULL_BRUSH: i32 = 5;
    const TRANSPARENT_BK: i32 = 1;
    const DT_CENTER: u32 = 0x0001;
    const DT_VCENTER: u32 = 0x0004;
    const DT_SINGLELINE: u32 = 0x0020;
    const DT_NOPREFIX: u32 = 0x0800;
    const SW_SHOWNOACTIVATE: i32 = 4;
    const SW_HIDE: i32 = 0;

    static OVERLAY_HWND: AtomicIsize = AtomicIsize::new(0);
    static START_ONCE: Once = Once::new();

    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Msg {
        hwnd: *mut c_void,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt: Point,
        l_private: u32,
    }

    #[repr(C)]
    struct WndClassW {
        style: u32,
        lpfn_wnd_proc: extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: *mut c_void,
        h_icon: *mut c_void,
        h_cursor: *mut c_void,
        hbr_background: *mut c_void,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
    }

    #[repr(C)]
    struct PaintStruct {
        hdc: *mut c_void,
        f_erase: i32,
        rc_paint: Rect,
        f_restore: i32,
        f_inc_update: i32,
        rgb_reserved: [u8; 32],
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassW(lp_wnd_class: *const WndClassW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: *mut c_void,
            h_menu: *mut c_void,
            h_instance: *mut c_void,
            lp_param: *mut c_void,
        ) -> *mut c_void;
        fn DefWindowProcW(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> isize;
        fn SetLayeredWindowAttributes(
            hwnd: *mut c_void,
            cr_key: u32,
            b_alpha: u8,
            dw_flags: u32,
        ) -> i32;
        fn GetSystemMetrics(n_index: i32) -> i32;
        fn InvalidateRect(hwnd: *mut c_void, lp_rect: *const Rect, b_erase: i32) -> i32;
        fn BeginPaint(hwnd: *mut c_void, lp_paint: *mut PaintStruct) -> *mut c_void;
        fn EndPaint(hwnd: *mut c_void, lp_paint: *const PaintStruct) -> i32;
        fn FillRect(hdc: *mut c_void, lprc: *const Rect, hbr: *mut c_void) -> i32;
        fn DrawTextW(
            hdc: *mut c_void,
            lpch_text: *const u16,
            cch_text: i32,
            lprc: *mut Rect,
            format: u32,
        ) -> i32;
        fn ShowWindow(hwnd: *mut c_void, n_cmd_show: i32) -> i32;
        fn PeekMessageW(
            lp_msg: *mut Msg,
            hwnd: *mut c_void,
            w_msg_filter_min: u32,
            w_msg_filter_max: u32,
            w_remove_msg: u32,
        ) -> i32;
        fn TranslateMessage(lp_msg: *const Msg) -> i32;
        fn DispatchMessageW(lp_msg: *const Msg) -> isize;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateSolidBrush(color: u32) -> *mut c_void;
        fn CreatePen(i_style: i32, c_width: i32, color: u32) -> *mut c_void;
        fn SelectObject(hdc: *mut c_void, h: *mut c_void) -> *mut c_void;
        fn DeleteObject(ho: *mut c_void) -> i32;
        fn GetStockObject(i: i32) -> *mut c_void;
        fn RoundRect(
            hdc: *mut c_void,
            left: i32,
            top: i32,
            right: i32,
            bottom: i32,
            width: i32,
            height: i32,
        ) -> i32;
        fn SetBkMode(hdc: *mut c_void, mode: i32) -> i32;
        fn SetTextColor(hdc: *mut c_void, color: u32) -> u32;
        fn CreateFontW(
            c_height: i32,
            c_width: i32,
            c_escapement: i32,
            c_orientation: i32,
            c_weight: i32,
            b_italic: u32,
            b_underline: u32,
            b_strike_out: u32,
            i_char_set: u32,
            i_out_precision: u32,
            i_clip_precision: u32,
            i_quality: u32,
            i_pitch_and_family: u32,
            psz_face_name: *const u16,
        ) -> *mut c_void;
    }

    fn utf16_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    extern "system" fn wnd_proc(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> isize {
        match msg {
            WM_ERASEBKGND => 1,
            WM_PAINT => {
                let mut ps: PaintStruct = unsafe { std::mem::zeroed() };
                // SAFETY: paired with `EndPaint` at the end of `WM_PAINT`.
                let hdc = unsafe { BeginPaint(hwnd, &mut ps) };
                if !hdc.is_null() {
                    // Clear to pure black (0x000000 colorkey = 100% transparent).
                    // SAFETY: valid HDC and GDI objects cleaned up below.
                    unsafe {
                        let black_brush = CreateSolidBrush(0x0000_0000);
                        let _ = FillRect(hdc, &ps.rc_paint, black_brush);
                        let _ = DeleteObject(black_brush);

                        let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
                        let vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
                        let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1280);

                        let snapshot = state_lock().lock().ok().map(|s| s.clone());
                        if let Some(st) = snapshot {
                            let face = utf16_z("Segoe UI");
                            let font = CreateFontW(
                                -18, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr(),
                            );
                            let old_font = SelectObject(hdc, font);
                            let _ = SetBkMode(hdc, TRANSPARENT_BK);

                            if let Some(h) = st.highlight {
                                let lx = h.x - vx;
                                let ly = h.y - vy;
                                let pen = CreatePen(PS_SOLID, 4, rgb_to_colorref(h.color_rgb));
                                let old_pen = SelectObject(hdc, pen);
                                let old_brush = SelectObject(hdc, GetStockObject(NULL_BRUSH));
                                let _ = RoundRect(
                                    hdc,
                                    lx - 4,
                                    ly - 4,
                                    lx + h.w + 4,
                                    ly + h.h + 4,
                                    16,
                                    16,
                                );
                                let _ = SelectObject(hdc, old_brush);
                                let _ = SelectObject(hdc, old_pen);
                                let _ = DeleteObject(pen);

                                if !h.label.trim().is_empty() {
                                    let pill_w = (h.label.len() as i32 * 9 + 28).clamp(90, 420);
                                    let pill_top = (ly - 38).max(8);
                                    let mut pill = Rect {
                                        left: lx,
                                        top: pill_top,
                                        right: lx + pill_w,
                                        bottom: pill_top + 30,
                                    };
                                    let pill_bg = CreateSolidBrush(0x0018_1818);
                                    let pill_pen =
                                        CreatePen(PS_SOLID, 2, rgb_to_colorref(h.color_rgb));
                                    let op = SelectObject(hdc, pill_pen);
                                    let ob = SelectObject(hdc, pill_bg);
                                    let _ = RoundRect(
                                        hdc,
                                        pill.left,
                                        pill.top,
                                        pill.right,
                                        pill.bottom,
                                        12,
                                        12,
                                    );
                                    let _ = SelectObject(hdc, ob);
                                    let _ = SelectObject(hdc, op);
                                    let _ = DeleteObject(pill_bg);
                                    let _ = DeleteObject(pill_pen);

                                    let txt = utf16_z(&h.label);
                                    let _ = SetTextColor(hdc, 0x00FF_FFFF);
                                    let _ = DrawTextW(
                                        hdc,
                                        txt.as_ptr(),
                                        (txt.len().saturating_sub(1)) as i32,
                                        &mut pill,
                                        DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                                    );
                                }
                            }

                            if let Some((cap, _)) = st.caption {
                                if !cap.trim().is_empty() {
                                    let pill_w = (cap.len() as i32 * 9 + 44).clamp(180, 640);
                                    let left = (vw - pill_w) / 2;
                                    let mut pill = Rect {
                                        left,
                                        top: 22,
                                        right: left + pill_w,
                                        bottom: 60,
                                    };
                                    let bg = CreateSolidBrush(0x0014_1414);
                                    let pen = CreatePen(PS_SOLID, 2, rgb_to_colorref(0x10B981));
                                    let op = SelectObject(hdc, pen);
                                    let ob = SelectObject(hdc, bg);
                                    let _ = RoundRect(
                                        hdc,
                                        pill.left,
                                        pill.top,
                                        pill.right,
                                        pill.bottom,
                                        18,
                                        18,
                                    );
                                    let _ = SelectObject(hdc, ob);
                                    let _ = SelectObject(hdc, op);
                                    let _ = DeleteObject(bg);
                                    let _ = DeleteObject(pen);

                                    let txt = utf16_z(&cap);
                                    let _ = SetTextColor(hdc, 0x00F5_F5F5);
                                    let _ = DrawTextW(
                                        hdc,
                                        txt.as_ptr(),
                                        (txt.len().saturating_sub(1)) as i32,
                                        &mut pill,
                                        DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                                    );
                                }
                            }

                            let _ = SelectObject(hdc, old_font);
                            let _ = DeleteObject(font);
                        }
                    }
                }
                // SAFETY: matches `BeginPaint` above.
                unsafe {
                    let _ = EndPaint(hwnd, &ps);
                }
                0
            }
            _ => {
                // SAFETY: default Win32 message handling.
                unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
            }
        }
    }

    pub fn ensure_started() {
        START_ONCE.call_once(|| {
            std::thread::spawn(|| {
                let class_name = utf16_z("AxionSkydiveOverlay");
                let title = utf16_z("Axion Skydive Overlay");
                let wc = WndClassW {
                    style: 0,
                    lpfn_wnd_proc: wnd_proc,
                    cb_cls_extra: 0,
                    cb_wnd_extra: 0,
                    h_instance: ptr::null_mut(),
                    h_icon: ptr::null_mut(),
                    h_cursor: ptr::null_mut(),
                    hbr_background: ptr::null_mut(),
                    lpsz_menu_name: ptr::null(),
                    lpsz_class_name: class_name.as_ptr(),
                };
                // SAFETY: valid `WndClassW` on this thread's stack.
                let hwnd = unsafe {
                    let _ = RegisterClassW(&wc);
                    let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
                    let vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
                    let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1280);
                    let vh = GetSystemMetrics(SM_CYVIRTUALSCREEN).max(720);
                    let h = CreateWindowExW(
                        WS_EX_LAYERED
                            | WS_EX_TRANSPARENT
                            | WS_EX_TOPMOST
                            | WS_EX_TOOLWINDOW
                            | WS_EX_NOACTIVATE,
                        class_name.as_ptr(),
                        title.as_ptr(),
                        WS_POPUP | WS_VISIBLE,
                        vx,
                        vy,
                        vw,
                        vh,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                    );
                    if !h.is_null() {
                        let _ = SetLayeredWindowAttributes(h, 0x0000_0000, 0, LWA_COLORKEY);
                        let _ = ShowWindow(h, SW_HIDE);
                    }
                    h
                };
                if hwnd.is_null() {
                    return;
                }
                OVERLAY_HWND.store(hwnd as isize, Ordering::SeqCst);

                let mut msg: Msg = unsafe { std::mem::zeroed() };
                loop {
                    // SAFETY: standard non-blocking Win32 message pump for this thread's window.
                    unsafe {
                        while PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                            let _ = TranslateMessage(&msg);
                            let _ = DispatchMessageW(&msg);
                        }
                    }
                    let now = Instant::now();
                    let mut changed = false;
                    let mut active = false;
                    if let Ok(mut st) = state_lock().lock() {
                        let before = st.has_active(now);
                        st.prune_expired(now);
                        active = st.has_active(now);
                        changed = before && !active;
                    }
                    if changed {
                        // SAFETY: valid hwnd created on this thread.
                        unsafe {
                            let _ = InvalidateRect(hwnd, ptr::null(), 0);
                            let _ = ShowWindow(hwnd, SW_HIDE);
                        }
                    }
                    let _ = active;
                    std::thread::sleep(Duration::from_millis(25));
                }
            });
        });
    }

    fn trigger_repaint(show: bool) {
        let raw = OVERLAY_HWND.load(Ordering::SeqCst);
        if raw == 0 {
            return;
        }
        let hwnd = raw as *mut c_void;
        // SAFETY: hwnd is a valid topmost layered window for process lifetime.
        unsafe {
            let _ = ShowWindow(hwnd, if show { SW_SHOWNOACTIVATE } else { SW_HIDE });
            let _ = InvalidateRect(hwnd, ptr::null(), 0);
        }
    }

    pub fn highlight(x: i32, y: i32, w: i32, h: i32, label: String, duration_ms: u64) {
        ensure_started();
        let exp = if duration_ms == 0 {
            None
        } else {
            Some(Instant::now() + Duration::from_millis(duration_ms.clamp(200, 30_000)))
        };
        if let Ok(mut st) = state_lock().lock() {
            st.highlight = Some(HighlightSpec {
                x,
                y,
                w: w.max(20),
                h: h.max(20),
                label,
                color_rgb: 0x10B981,
                expires_at: exp,
            });
        }
        trigger_repaint(true);
    }

    pub fn caption(text: String, duration_ms: u64) {
        ensure_started();
        let exp = if duration_ms == 0 {
            None
        } else {
            Some(Instant::now() + Duration::from_millis(duration_ms.clamp(200, 30_000)))
        };
        if let Ok(mut st) = state_lock().lock() {
            st.caption = Some((text, exp));
        }
        trigger_repaint(true);
    }

    pub fn clear() {
        if let Ok(mut st) = state_lock().lock() {
            st.highlight = None;
            st.caption = None;
        }
        trigger_repaint(false);
    }
}

#[cfg(windows)]
pub use native::{caption, clear, ensure_started, highlight};

#[cfg(not(windows))]
pub fn ensure_started() {}

#[cfg(not(windows))]
pub fn highlight(_x: i32, _y: i32, _w: i32, _h: i32, _label: String, _duration_ms: u64) {}

#[cfg(not(windows))]
pub fn caption(_text: String, _duration_ms: u64) {}

#[cfg(not(windows))]
pub fn clear() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_rgb_to_win32_colorref() {
        assert_eq!(rgb_to_colorref(0xFF0000), 0x0000FF);
        assert_eq!(rgb_to_colorref(0x10B981), 0x81B910);
    }

    #[test]
    fn prunes_expired_overlay_items() {
        let now = Instant::now();
        let mut st = OverlayState {
            highlight: Some(HighlightSpec {
                x: 0,
                y: 0,
                w: 50,
                h: 50,
                label: "Click".to_string(),
                color_rgb: 0x10B981,
                expires_at: Some(now - Duration::from_millis(1)),
            }),
            caption: Some(("Live".to_string(), Some(now + Duration::from_secs(5)))),
        };
        assert!(st.has_active(now));
        st.prune_expired(now);
        assert!(st.highlight.is_none());
        assert!(st.caption.is_some());
    }
}
