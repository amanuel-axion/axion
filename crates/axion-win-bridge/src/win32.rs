//! Direct Win32 FFI motor cortex (`user32.dll`, `gdi32.dll`) — zero shell, zero external crates.

#[cfg(windows)]
use crate::physics::{cubic_bezier_path, keystroke_delay_ms};
use crate::physics::Point;

/// Captured active window metadata.
#[derive(Debug, Clone)]
pub struct WindowSnapshot {
    pub title: String,
    pub width: i32,
    pub height: i32,
}

/// Parses a human shortcut string like `"ctrl+t"` or `"enter"` into `(modifier_vks, key_vk)`.
pub fn parse_key_combo(combo: &str) -> Result<(Vec<u16>, u16), String> {
    const VK_CONTROL: u16 = 0x11;
    const VK_MENU: u16 = 0x12; // Alt
    const VK_SHIFT: u16 = 0x10;
    const VK_LWIN: u16 = 0x5B;

    let mut mods = Vec::new();
    let mut main_vk: Option<u16> = None;

    for raw in combo.split('+') {
        let tok = raw.trim().to_ascii_lowercase();
        if tok.is_empty() {
            continue;
        }
        match tok.as_str() {
            "ctrl" | "control" => mods.push(VK_CONTROL),
            "alt" => mods.push(VK_MENU),
            "shift" => mods.push(VK_SHIFT),
            "win" | "meta" | "super" => mods.push(VK_LWIN),
            "enter" | "return" => main_vk = Some(0x0D),
            "esc" | "escape" => main_vk = Some(0x1B),
            "tab" => main_vk = Some(0x09),
            "backspace" | "bksp" => main_vk = Some(0x08),
            "delete" | "del" => main_vk = Some(0x2E),
            "space" => main_vk = Some(0x20),
            "up" => main_vk = Some(0x26),
            "down" => main_vk = Some(0x28),
            "left" => main_vk = Some(0x25),
            "right" => main_vk = Some(0x27),
            "home" => main_vk = Some(0x24),
            "end" => main_vk = Some(0x23),
            "pgup" => main_vk = Some(0x21),
            "pgdn" => main_vk = Some(0x22),
            "f5" => main_vk = Some(0x74),
            s if s.len() == 1 => {
                let ch = s.as_bytes()[0];
                if ch.is_ascii_lowercase() {
                    main_vk = Some(u16::from(ch.to_ascii_uppercase()));
                } else if ch.is_ascii_digit() {
                    main_vk = Some(u16::from(ch));
                } else {
                    return Err(format!("unsupported key token: `{s}`"));
                }
            }
            other => return Err(format!("unsupported key token: `{other}`")),
        }
    }

    main_vk
        .map(|vk| (mods, vk))
        .ok_or_else(|| format!("no primary key found in combo `{combo}`"))
}

#[cfg(windows)]
mod native {
    use std::ffi::c_void;
    use std::thread;
    use std::time::Duration;

    use super::{cubic_bezier_path, keystroke_delay_ms, parse_key_combo, Point, WindowSnapshot};
    use crate::killswitch;

    const INPUT_MOUSE: u32 = 0;
    const INPUT_KEYBOARD: u32 = 1;
    const MOUSEEVENTF_MOVE: u32 = 0x0001;
    const MOUSEEVENTF_LEFTDOWN: u32 = 0x0002;
    const MOUSEEVENTF_LEFTUP: u32 = 0x0004;
    const MOUSEEVENTF_RIGHTDOWN: u32 = 0x0008;
    const MOUSEEVENTF_RIGHTUP: u32 = 0x0010;
    const MOUSEEVENTF_WHEEL: u32 = 0x0800;
    const MOUSEEVENTF_VIRTUALDESK: u32 = 0x4000;
    const MOUSEEVENTF_ABSOLUTE: u32 = 0x8000;
    const KEYEVENTF_KEYUP: u32 = 0x0002;
    const KEYEVENTF_UNICODE: u32 = 0x0004;
    const SM_XVIRTUALSCREEN: i32 = 76;
    const SM_YVIRTUALSCREEN: i32 = 77;
    const SM_CXVIRTUALSCREEN: i32 = 78;
    const SM_CYVIRTUALSCREEN: i32 = 79;
    const SRCCOPY: u32 = 0x00CC_0020;
    const DIB_RGB_COLORS: u32 = 0;

    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MouseInput {
        dx: i32,
        dy: i32,
        mouse_data: u32,
        dw_flags: u32,
        time: u32,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct KeybdInput {
        w_vk: u16,
        w_scan: u16,
        dw_flags: u32,
        time: u32,
        dw_extra_info: usize,
    }

    #[repr(C)]
    union InputUnion {
        mi: MouseInput,
        ki: KeybdInput,
    }

    #[repr(C)]
    struct Input {
        input_type: u32,
        data: InputUnion,
    }

    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    struct BitmapInfo {
        bmi_header: BitmapInfoHeader,
        bmi_colors: [u32; 1],
    }

    #[link(name = "user32")]
    extern "system" {
        fn GetForegroundWindow() -> *mut c_void;
        fn GetWindowTextW(hwnd: *mut c_void, buf: *mut u16, max_count: i32) -> i32;
        fn GetWindowRect(hwnd: *mut c_void, rect: *mut Rect) -> i32;
        fn GetCursorPos(point: *mut Point) -> i32;
        fn GetSystemMetrics(index: i32) -> i32;
        fn SendInput(count: u32, inputs: *const Input, size: i32) -> u32;
        fn GetDC(hwnd: *mut c_void) -> *mut c_void;
        fn ReleaseDC(hwnd: *mut c_void, hdc: *mut c_void) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateCompatibleDC(hdc: *mut c_void) -> *mut c_void;
        fn CreateCompatibleBitmap(hdc: *mut c_void, cx: i32, cy: i32) -> *mut c_void;
        fn SelectObject(hdc: *mut c_void, obj: *mut c_void) -> *mut c_void;
        fn BitBlt(
            hdc: *mut c_void,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            src: *mut c_void,
            x1: i32,
            y1: i32,
            rop: u32,
        ) -> i32;
        fn GetDIBits(
            hdc: *mut c_void,
            hbmp: *mut c_void,
            start: u32,
            lines: u32,
            bits: *mut c_void,
            info: *mut BitmapInfo,
            usage: u32,
        ) -> i32;
        fn DeleteObject(obj: *mut c_void) -> i32;
        fn DeleteDC(hdc: *mut c_void) -> i32;
    }

    fn send_mouse(dx: i32, dy: i32, data: u32, flags: u32) -> u32 {
        let inp = Input {
            input_type: INPUT_MOUSE,
            data: InputUnion {
                mi: MouseInput {
                    dx,
                    dy,
                    mouse_data: data,
                    dw_flags: flags,
                    time: 0,
                    dw_extra_info: 0,
                },
            },
        };
        // SAFETY: `inp` is a properly initialized `Input` struct matching `size_of::<Input>()`.
        unsafe { SendInput(1, &inp, std::mem::size_of::<Input>() as i32) }
    }

    fn send_vk(vk: u16, key_up: bool) -> u32 {
        let inp = Input {
            input_type: INPUT_KEYBOARD,
            data: InputUnion {
                ki: KeybdInput {
                    w_vk: vk,
                    w_scan: 0,
                    dw_flags: if key_up { KEYEVENTF_KEYUP } else { 0 },
                    time: 0,
                    dw_extra_info: 0,
                },
            },
        };
        // SAFETY: `inp` is a properly initialized keyboard `Input` struct.
        unsafe { SendInput(1, &inp, std::mem::size_of::<Input>() as i32) }
    }

    fn move_bezier_to(target: Point) -> Result<usize, String> {
        let mut cur = Point { x: 0, y: 0 };
        // SAFETY: `cur` is a valid writable stack `Point`.
        unsafe {
            GetCursorPos(&mut cur);
        }
        // SAFETY: `GetSystemMetrics` has no pointer parameters.
        let vx = unsafe { GetSystemMetrics(SM_XVIRTUALSCREEN) };
        // SAFETY: `GetSystemMetrics` has no pointer parameters.
        let vy = unsafe { GetSystemMetrics(SM_YVIRTUALSCREEN) };
        // SAFETY: `GetSystemMetrics` has no pointer parameters.
        let vw = unsafe { GetSystemMetrics(SM_CXVIRTUALSCREEN) }.max(1);
        // SAFETY: `GetSystemMetrics` has no pointer parameters.
        let vh = unsafe { GetSystemMetrics(SM_CYVIRTUALSCREEN) }.max(1);

        let path = cubic_bezier_path(cur, target, 18);
        for pt in &path {
            if killswitch::is_killed() {
                return Err("aborted by kill-switch (Ctrl+Alt+Backspace)".to_string());
            }
            let abs_x =
                ((i64::from(pt.x - vx) * 65_535) / i64::from(vw)).clamp(0, 65_535) as i32;
            let abs_y =
                ((i64::from(pt.y - vy) * 65_535) / i64::from(vh)).clamp(0, 65_535) as i32;
            send_mouse(
                abs_x,
                abs_y,
                0,
                MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            );
            thread::sleep(Duration::from_millis(2));
        }
        Ok(path.len())
    }

    pub fn active_window() -> WindowSnapshot {
        // SAFETY: `GetForegroundWindow` takes no pointers and returns a handle or null.
        let hwnd = unsafe { GetForegroundWindow() };
        if hwnd.is_null() {
            return WindowSnapshot {
                title: String::new(),
                width: 0,
                height: 0,
            };
        }
        let mut buf = [0u16; 512];
        // SAFETY: `buf` is valid for 512 UTF-16 code units and `hwnd` is non-null.
        let len = unsafe { GetWindowTextW(hwnd, buf.as_mut_ptr(), 512) };
        let title = if len > 0 {
            String::from_utf16_lossy(&buf[..len as usize])
        } else {
            String::new()
        };
        let mut rect = Rect {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        // SAFETY: `rect` points to a valid initialized stack `Rect`.
        let ok = unsafe { GetWindowRect(hwnd, &mut rect) };
        let (width, height) = if ok != 0 {
            (rect.right - rect.left, rect.bottom - rect.top)
        } else {
            (0, 0)
        };
        WindowSnapshot {
            title,
            width,
            height,
        }
    }

    pub fn move_and_click(target: Point) -> Result<usize, String> {
        click_ex(target, false, false)
    }

    pub fn click_ex(target: Point, right: bool, double: bool) -> Result<usize, String> {
        let steps = move_bezier_to(target)?;
        let (down, up) = if right {
            (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP)
        } else {
            (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP)
        };
        let count = if double { 2 } else { 1 };
        for i in 0..count {
            if killswitch::is_killed() {
                return Err("aborted by kill-switch (Ctrl+Alt+Backspace)".to_string());
            }
            send_mouse(0, 0, 0, down);
            send_mouse(0, 0, 0, up);
            if i + 1 < count {
                thread::sleep(Duration::from_millis(60));
            }
        }
        Ok(steps)
    }

    pub fn drag_between(from: Point, to: Point) -> Result<usize, String> {
        let _ = move_bezier_to(from)?;
        if killswitch::is_killed() {
            return Err("aborted by kill-switch (Ctrl+Alt+Backspace)".to_string());
        }
        send_mouse(0, 0, 0, MOUSEEVENTF_LEFTDOWN);
        thread::sleep(Duration::from_millis(30));
        let steps = move_bezier_to(to);
        send_mouse(0, 0, 0, MOUSEEVENTF_LEFTUP);
        steps
    }

    pub fn scroll_wheel(delta: i32) -> Result<i32, String> {
        if killswitch::is_killed() {
            return Err("aborted by kill-switch (Ctrl+Alt+Backspace)".to_string());
        }
        let sent = send_mouse(0, 0, delta as u32, MOUSEEVENTF_WHEEL);
        if sent == 1 {
            Ok(delta)
        } else {
            Err("SendInput wheel event failed".to_string())
        }
    }

    pub fn press_combo(combo: &str) -> Result<String, String> {
        if killswitch::is_killed() {
            return Err("aborted by kill-switch (Ctrl+Alt+Backspace)".to_string());
        }
        let (mods, main_vk) = parse_key_combo(combo)?;
        for &m in &mods {
            send_vk(m, false);
        }
        send_vk(main_vk, false);
        thread::sleep(Duration::from_millis(18));
        send_vk(main_vk, true);
        for &m in mods.iter().rev() {
            send_vk(m, true);
        }
        Ok(combo.to_string())
    }

    pub fn type_unicode(text: &str) -> Result<usize, String> {
        let mut count = 0usize;
        for (i, ch) in text.chars().enumerate() {
            if killswitch::is_killed() {
                return Err("aborted by kill-switch (Ctrl+Alt+Backspace)".to_string());
            }
            let mut units = [0u16; 2];
            for &mut unit in ch.encode_utf16(&mut units) {
                let pair = [
                    Input {
                        input_type: INPUT_KEYBOARD,
                        data: InputUnion {
                            ki: KeybdInput {
                                w_vk: 0,
                                w_scan: unit,
                                dw_flags: KEYEVENTF_UNICODE,
                                time: 0,
                                dw_extra_info: 0,
                            },
                        },
                    },
                    Input {
                        input_type: INPUT_KEYBOARD,
                        data: InputUnion {
                            ki: KeybdInput {
                                w_vk: 0,
                                w_scan: unit,
                                dw_flags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                                time: 0,
                                dw_extra_info: 0,
                            },
                        },
                    },
                ];
                // SAFETY: `pair` contains 2 valid initialized keyboard `Input` structs.
                let sent =
                    unsafe { SendInput(2, pair.as_ptr(), std::mem::size_of::<Input>() as i32) };
                if sent != 2 {
                    return Err(format!("SendInput unicode sent {sent}/2 events"));
                }
                count += 1;
            }
            thread::sleep(Duration::from_millis(keystroke_delay_ms(i, ch)));
        }
        Ok(count)
    }

    pub fn capture_checksum(w: i32, h: i32) -> Result<u64, String> {
        let width = w.clamp(16, 256);
        let height = h.clamp(16, 256);
        // SAFETY: `GetDC(null)` acquires the primary screen device context.
        let screen = unsafe { GetDC(std::ptr::null_mut()) };
        if screen.is_null() {
            return Err("GetDC failed".to_string());
        }
        // SAFETY: `screen` is non-null; `mem_dc` and `bmp` are freed before return.
        let mem_dc = unsafe { CreateCompatibleDC(screen) };
        let bmp = unsafe { CreateCompatibleBitmap(screen, width, height) };
        if mem_dc.is_null() || bmp.is_null() {
            // SAFETY: Handles are checked before release/delete.
            unsafe {
                if !bmp.is_null() {
                    DeleteObject(bmp);
                }
                if !mem_dc.is_null() {
                    DeleteDC(mem_dc);
                }
                ReleaseDC(std::ptr::null_mut(), screen);
            }
            return Err("GDI surface allocation failed".to_string());
        }
        // SAFETY: All GDI handles are non-null and valid for the duration of this call.
        let old = unsafe { SelectObject(mem_dc, bmp) };
        let mut pixels = vec![0u8; (width as usize) * (height as usize) * 4];
        let mut bi = BitmapInfo {
            bmi_header: BitmapInfoHeader {
                bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                bi_width: width,
                bi_height: -height,
                bi_planes: 1,
                bi_bit_count: 32,
                bi_compression: 0,
                bi_size_image: pixels.len() as u32,
                bi_x_pels_per_meter: 0,
                bi_y_pels_per_meter: 0,
                bi_clr_used: 0,
                bi_clr_important: 0,
            },
            bmi_colors: [0],
        };
        // SAFETY: `pixels` buffer matches `width * height * 4` bytes and `bi` is initialized.
        unsafe {
            BitBlt(mem_dc, 0, 0, width, height, screen, 0, 0, SRCCOPY);
            GetDIBits(
                mem_dc,
                bmp,
                0,
                height as u32,
                pixels.as_mut_ptr().cast::<c_void>(),
                &mut bi,
                DIB_RGB_COLORS,
            );
            SelectObject(mem_dc, old);
            DeleteObject(bmp);
            DeleteDC(mem_dc);
            ReleaseDC(std::ptr::null_mut(), screen);
        }
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for b in pixels {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        Ok(hash)
    }
}

#[cfg(windows)]
pub use native::{
    active_window, capture_checksum, click_ex, drag_between, move_and_click, press_combo,
    scroll_wheel, type_unicode,
};

#[cfg(not(windows))]
pub const fn active_window() -> WindowSnapshot {
    WindowSnapshot {
        title: String::new(),
        width: 0,
        height: 0,
    }
}
#[cfg(not(windows))]
pub fn move_and_click(_target: Point) -> Result<usize, String> {
    Err("requires Windows".to_string())
}
#[cfg(not(windows))]
pub fn click_ex(_target: Point, _right: bool, _double: bool) -> Result<usize, String> {
    Err("requires Windows".to_string())
}
#[cfg(not(windows))]
pub fn drag_between(_from: Point, _to: Point) -> Result<usize, String> {
    Err("requires Windows".to_string())
}
#[cfg(not(windows))]
pub fn scroll_wheel(_delta: i32) -> Result<i32, String> {
    Err("requires Windows".to_string())
}
#[cfg(not(windows))]
pub fn press_combo(_combo: &str) -> Result<String, String> {
    Err("requires Windows".to_string())
}
#[cfg(not(windows))]
pub fn type_unicode(_text: &str) -> Result<usize, String> {
    Err("requires Windows".to_string())
}
#[cfg(not(windows))]
pub fn capture_checksum(_w: i32, _h: i32) -> Result<u64, String> {
    Err("requires Windows".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_key_combos() {
        let (mods, vk) = parse_key_combo("ctrl+shift+t").unwrap_or_default();
        assert_eq!(mods.len(), 2);
        assert_eq!(vk, u16::from(b'T'));
        assert!(parse_key_combo("enter").is_ok());
        assert!(parse_key_combo("alt+tab").is_ok());
    }
}
