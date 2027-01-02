//! Global hardware-level kill-switch (`Ctrl+Alt+Backspace`) backed by Win32 `RegisterHotKey`.

use std::sync::atomic::{AtomicBool, Ordering};

static KILLED: AtomicBool = AtomicBool::new(false);

/// Returns `true` if the global kill-switch has been tripped.
pub fn is_killed() -> bool {
    KILLED.load(Ordering::Acquire)
}

/// Trips the global kill-switch immediately.
pub fn trigger() {
    KILLED.store(true, Ordering::Release);
}

/// Clears the kill-switch so new actions may execute again.
pub fn reset() {
    KILLED.store(false, Ordering::Release);
}

#[cfg(windows)]
pub fn spawn_hotkey_watcher() {
    use std::ffi::c_void;
    use std::thread;

    const HOTKEY_ID: i32 = 1;
    const MOD_ALT: u32 = 0x0001;
    const MOD_CONTROL: u32 = 0x0002;
    const MOD_NOREPEAT: u32 = 0x4000;
    const VK_BACK: u32 = 0x08;
    const WM_HOTKEY: u32 = 0x0312;

    #[repr(C)]
    struct Msg {
        hwnd: *mut c_void,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt_x: i32,
        pt_y: i32,
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterHotKey(hwnd: *mut c_void, id: i32, modifiers: u32, vk: u32) -> i32;
        fn GetMessageW(msg: *mut Msg, hwnd: *mut c_void, min: u32, max: u32) -> i32;
    }

    let _ = thread::Builder::new()
        .name("axion-killswitch".to_string())
        .spawn(|| {
            // SAFETY: Registers a thread-scoped global hotkey (`hwnd = null`) for `Ctrl+Alt+Backspace`.
            let ok = unsafe {
                RegisterHotKey(
                    std::ptr::null_mut(),
                    HOTKEY_ID,
                    MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
                    VK_BACK,
                )
            };
            if ok == 0 {
                eprintln!("axion-win-bridge: Ctrl+Alt+Backspace hotkey registration failed");
                return;
            }
            println!("axion-win-bridge: global kill-switch active (Ctrl+Alt+Backspace)");
            let mut msg = Msg {
                hwnd: std::ptr::null_mut(),
                message: 0,
                w_param: 0,
                l_param: 0,
                time: 0,
                pt_x: 0,
                pt_y: 0,
            };
            // SAFETY: `msg` is a valid initialized stack `Msg` struct.
            while unsafe { GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) } > 0 {
                if msg.message == WM_HOTKEY && msg.w_param == HOTKEY_ID as usize {
                    trigger();
                    eprintln!("axion-win-bridge: KILL-SWITCH TRIGGERED (Ctrl+Alt+Backspace)");
                }
            }
        });
}

#[cfg(not(windows))]
pub const fn spawn_hotkey_watcher() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kill_switch_triggers_and_resets() {
        reset();
        assert!(!is_killed());
        trigger();
        assert!(is_killed());
        reset();
        assert!(!is_killed());
    }
}
