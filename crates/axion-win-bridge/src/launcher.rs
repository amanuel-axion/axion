//! Native Windows 11 floating Skydive mini bar (`Ctrl+Space`).
//! Pure Rust + `user32.dll` / `gdi32.dll` / `dwmapi.dll`, zero browser tab, zero external crates.

#[must_use]
pub fn build_chat_payload(prompt: &str) -> String {
    let mut esc = String::with_capacity(prompt.len() + 8);
    for ch in prompt.chars() {
        match ch {
            '"' => esc.push_str(r#"\""#),
            '\\' => esc.push_str(r"\\"),
            '\n' => esc.push_str(r"\n"),
            '\r' => {}
            '\t' => esc.push_str(r"\t"),
            c => esc.push(c),
        }
    }
    format!(r#"{{"prompt":"{esc}","max_tokens":128}}"#)
}

#[cfg(windows)]
mod native {
    use super::build_chat_payload;
    use crate::{killswitch, overlay};
    use std::ffi::c_void;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
    use std::sync::Once;
    use std::time::Duration;

    const WS_POPUP: u32 = 0x8000_0000;
    const WS_CHILD: u32 = 0x4000_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_EX_TOPMOST: u32 = 0x0000_0008;
    const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;

    const ES_AUTOHSCROLL: u32 = 0x0080;
    const BS_PUSHBUTTON: u32 = 0x0000;

    const MOD_CONTROL: u32 = 0x0002;
    const MOD_NOREPEAT: u32 = 0x4000;
    const VK_SPACE: u32 = 0x20;
    const VK_RETURN: usize = 0x0D;
    const VK_ESCAPE: usize = 0x1B;
    const HOTKEY_TOGGLE_ID: i32 = 0xA202;

    const WM_HOTKEY: u32 = 0x0312;
    const WM_COMMAND: u32 = 0x0111;
    const WM_SETFONT: u32 = 0x0030;
    const WM_CTLCOLOREDIT: u32 = 0x0133;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_ERASEBKGND: u32 = 0x0014;
    const SW_SHOW: i32 = 5;
    const SW_HIDE: i32 = 0;

    const SM_CXSCREEN: i32 = 0;
    const SM_CYSCREEN: i32 = 1;
    const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
    const DWMWCP_ROUND: u32 = 2;

    const ID_EDIT: isize = 1001;
    const ID_STOP: isize = 1002;

    static BAR_HWND: AtomicIsize = AtomicIsize::new(0);
    static EDIT_HWND: AtomicIsize = AtomicIsize::new(0);
    static VISIBLE: AtomicBool = AtomicBool::new(false);
    static START_ONCE: Once = Once::new();
    static ORIG_EDIT_PROC: AtomicIsize = AtomicIsize::new(0);

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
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
        fn CallWindowProcW(
            prev: extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
            hwnd: *mut c_void,
            msg: u32,
            wp: usize,
            lp: isize,
        ) -> isize;
        fn SetWindowLongPtrW(hwnd: *mut c_void, n_index: i32, dw_new_long: isize) -> isize;
        fn RegisterHotKey(hwnd: *mut c_void, id: i32, fs_modifiers: u32, vk: u32) -> i32;
        fn GetMessageW(lp_msg: *mut Msg, hwnd: *mut c_void, min: u32, max: u32) -> i32;
        fn TranslateMessage(lp_msg: *const Msg) -> i32;
        fn DispatchMessageW(lp_msg: *const Msg) -> isize;
        fn ShowWindow(hwnd: *mut c_void, n_cmd_show: i32) -> i32;
        fn SetForegroundWindow(hwnd: *mut c_void) -> i32;
        fn SetFocus(hwnd: *mut c_void) -> *mut c_void;
        fn GetWindowTextW(hwnd: *mut c_void, lp_string: *mut u16, n_max_count: i32) -> i32;
        fn SetWindowTextW(hwnd: *mut c_void, lp_string: *const u16) -> i32;
        fn SendMessageW(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> isize;
        fn GetSystemMetrics(n_index: i32) -> i32;
        fn GetClientRect(hwnd: *mut c_void, lp_rect: *mut Rect) -> i32;
        fn FillRect(hdc: *mut c_void, lprc: *const Rect, hbr: *mut c_void) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateSolidBrush(color: u32) -> *mut c_void;
        fn DeleteObject(ho: *mut c_void) -> i32;
        fn SetBkColor(hdc: *mut c_void, color: u32) -> u32;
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

    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmSetWindowAttribute(
            hwnd: *mut c_void,
            dw_attribute: u32,
            pv_attribute: *const c_void,
            cb_attribute: u32,
        ) -> i32;
    }

    fn utf16_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn send_to_axion_server(prompt: String) {
        std::thread::spawn(move || {
            overlay::caption(format!("Axion: {prompt}"), 3000);
            let payload = build_chat_payload(&prompt);
            let req = format!(
                "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            let Ok(mut stream) = TcpStream::connect("127.0.0.1:8080") else {
                overlay::caption("Axion server offline (:8080)".to_string(), 2500);
                return;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
            if stream.write_all(req.as_bytes()).is_err() {
                return;
            }
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            overlay::caption("Done".to_string(), 1800);
        });
    }

    fn hide_bar() {
        let raw = BAR_HWND.load(Ordering::SeqCst);
        if raw != 0 {
            // SAFETY: valid popup window handle.
            unsafe {
                let _ = ShowWindow(raw as *mut c_void, SW_HIDE);
            }
            VISIBLE.store(false, Ordering::SeqCst);
        }
    }

    fn toggle_bar() {
        let raw = BAR_HWND.load(Ordering::SeqCst);
        let edit_raw = EDIT_HWND.load(Ordering::SeqCst);
        if raw == 0 {
            return;
        }
        let bar = raw as *mut c_void;
        if VISIBLE.load(Ordering::SeqCst) {
            hide_bar();
        } else {
            // SAFETY: shows and focuses the floating Skydive prompt bar.
            unsafe {
                let _ = ShowWindow(bar, SW_SHOW);
                let _ = SetForegroundWindow(bar);
                if edit_raw != 0 {
                    let _ = SetFocus(edit_raw as *mut c_void);
                }
            }
            VISIBLE.store(true, Ordering::SeqCst);
        }
    }

    extern "system" fn edit_subclass_proc(
        hwnd: *mut c_void,
        msg: u32,
        wp: usize,
        lp: isize,
    ) -> isize {
        if msg == WM_KEYDOWN {
            if wp == VK_ESCAPE {
                hide_bar();
                return 0;
            }
            if wp == VK_RETURN {
                let mut buf = vec![0u16; 512];
                // SAFETY: valid edit hwnd and stack-backed Vec buffer.
                let len = unsafe { GetWindowTextW(hwnd, buf.as_mut_ptr(), 512) };
                if len > 0 {
                    let text = String::from_utf16_lossy(&buf[..len as usize])
                        .trim()
                        .to_string();
                    let empty = utf16_z("");
                    unsafe {
                        let _ = SetWindowTextW(hwnd, empty.as_ptr());
                    }
                    hide_bar();
                    if !text.is_empty() {
                        send_to_axion_server(text);
                    }
                }
                return 0;
            }
        }
        let prev_raw = ORIG_EDIT_PROC.load(Ordering::SeqCst);
        if prev_raw != 0 {
            // SAFETY: forwards unhandled messages to the original Win32 EDIT proc.
            let prev: extern "system" fn(*mut c_void, u32, usize, isize) -> isize =
                unsafe { std::mem::transmute(prev_raw) };
            return unsafe { CallWindowProcW(prev, hwnd, msg, wp, lp) };
        }
        unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
    }

    extern "system" fn wnd_proc(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> isize {
        match msg {
            WM_ERASEBKGND => {
                let hdc = wp as *mut c_void;
                let mut rc = Rect {
                    left: 0,
                    top: 0,
                    right: 0,
                    bottom: 0,
                };
                // SAFETY: paints solid dark charcoal background on the floating bar.
                unsafe {
                    let _ = GetClientRect(hwnd, &mut rc);
                    let brush = CreateSolidBrush(0x001A_1614);
                    let _ = FillRect(hdc, &rc, brush);
                    let _ = DeleteObject(brush);
                }
                1
            }
            WM_CTLCOLOREDIT => {
                let hdc = wp as *mut c_void;
                // SAFETY: styles the prompt EDIT control in dark charcoal + crisp white text.
                unsafe {
                    let _ = SetTextColor(hdc, 0x00F5_F5F5);
                    let _ = SetBkColor(hdc, 0x001A_1614);
                    CreateSolidBrush(0x001A_1614) as isize
                }
            }
            WM_COMMAND => {
                let id = (wp & 0xFFFF) as isize;
                if id == ID_STOP {
                    killswitch::trigger();
                    overlay::caption("Stopped".to_string(), 2000);
                    hide_bar();
                }
                0
            }
            WM_HOTKEY => {
                if wp as i32 == HOTKEY_TOGGLE_ID {
                    toggle_bar();
                }
                0
            }
            _ => unsafe { DefWindowProcW(hwnd, msg, wp, lp) },
        }
    }

    pub fn start_launcher() {
        START_ONCE.call_once(|| {
            std::thread::spawn(|| {
                let class_name = utf16_z("AxionSkydiveBar");
                let title = utf16_z("Axion Skydive");
                let edit_cls = utf16_z("EDIT");
                let btn_cls = utf16_z("BUTTON");
                let stop_lbl = utf16_z("Stop");
                let hint = utf16_z("");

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

                // SAFETY: creates a native Windows 11 rounded floating pill bar + Ctrl+Space hotkey.
                let hwnd = unsafe {
                    let _ = RegisterClassW(&wc);
                    let sw = GetSystemMetrics(SM_CXSCREEN).max(1280);
                    let sh = GetSystemMetrics(SM_CYSCREEN).max(720);
                    let bw = 540;
                    let bh = 50;
                    let bx = (sw - bw) / 2;
                    let by = sh - 118;

                    let bar = CreateWindowExW(
                        WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
                        class_name.as_ptr(),
                        title.as_ptr(),
                        WS_POPUP,
                        bx,
                        by,
                        bw,
                        bh,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                    );
                    if bar.is_null() {
                        return;
                    }
                    let corner = DWMWCP_ROUND;
                    let _ = DwmSetWindowAttribute(
                        bar,
                        DWMWA_WINDOW_CORNER_PREFERENCE,
                        (&corner as *const u32).cast::<c_void>(),
                        std::mem::size_of::<u32>() as u32,
                    );

                    let face = utf16_z("Segoe UI");
                    let font = CreateFontW(
                        -17, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr(),
                    );

                    let edit = CreateWindowExW(
                        0,
                        edit_cls.as_ptr(),
                        hint.as_ptr(),
                        WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                        18,
                        13,
                        436,
                        26,
                        bar,
                        ID_EDIT as *mut c_void,
                        ptr::null_mut(),
                        ptr::null_mut(),
                    );
                    if !edit.is_null() {
                        let _ = SendMessageW(edit, WM_SETFONT, font as usize, 1);
                        let orig = SetWindowLongPtrW(
                            edit,
                            -4, // GWLP_WNDPROC
                            edit_subclass_proc as *const () as isize,
                        );
                        ORIG_EDIT_PROC.store(orig, Ordering::SeqCst);
                        EDIT_HWND.store(edit as isize, Ordering::SeqCst);
                    }

                    let stop = CreateWindowExW(
                        0,
                        btn_cls.as_ptr(),
                        stop_lbl.as_ptr(),
                        WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                        464,
                        10,
                        64,
                        30,
                        bar,
                        ID_STOP as *mut c_void,
                        ptr::null_mut(),
                        ptr::null_mut(),
                    );
                    if !stop.is_null() {
                        let _ = SendMessageW(stop, WM_SETFONT, font as usize, 1);
                    }

                    let _ = RegisterHotKey(
                        bar,
                        HOTKEY_TOGGLE_ID,
                        MOD_CONTROL | MOD_NOREPEAT,
                        VK_SPACE,
                    );
                    bar
                };

                BAR_HWND.store(hwnd as isize, Ordering::SeqCst);

                let mut msg: Msg = unsafe { std::mem::zeroed() };
                // SAFETY: blocking message loop dedicated to the floating launcher thread.
                unsafe {
                    while GetMessageW(&mut msg, ptr::null_mut(), 0, 0) > 0 {
                        let _ = TranslateMessage(&msg);
                        let _ = DispatchMessageW(&msg);
                    }
                }
            });
        });
    }
}

#[cfg(windows)]
pub use native::start_launcher;

#[cfg(not(windows))]
pub fn start_launcher() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_chat_prompt_json() {
        let p = build_chat_payload("open \"chrome\"\nnow");
        assert_eq!(p, r#"{"prompt":"open \"chrome\"\nnow","max_tokens":128}"#);
    }
}
