//! Hardware-level Skydive safety:
//! - Global `Ctrl+Alt+Backspace` (`RegisterHotKey`) instant kill-switch
//! - Double-`Esc` within 750 ms instant stop
//! - User-wins mouse takeover detector (`GetCursorPos` delta > 35 px)

use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::time::{Duration, Instant};

static KILLED: AtomicBool = AtomicBool::new(false);
static TAKEOVER: AtomicBool = AtomicBool::new(false);
static AGENT_ACTIVE: AtomicBool = AtomicBool::new(false);
static LAST_AGENT_X: AtomicI32 = AtomicI32::new(-1);
static LAST_AGENT_Y: AtomicI32 = AtomicI32::new(-1);

pub const DOUBLE_ESC_WINDOW_MS: u64 = 750;
pub const TAKEOVER_RADIUS_PX: i32 = 35;

#[must_use]
pub fn is_killed() -> bool {
    KILLED.load(Ordering::Relaxed)
}

#[must_use]
pub fn is_takeover() -> bool {
    TAKEOVER.load(Ordering::Relaxed)
}

pub fn trigger() {
    KILLED.store(true, Ordering::SeqCst);
}

pub fn reset() {
    KILLED.store(false, Ordering::SeqCst);
}

pub fn reset_takeover() {
    TAKEOVER.store(false, Ordering::SeqCst);
    LAST_AGENT_X.store(-1, Ordering::Relaxed);
    LAST_AGENT_Y.store(-1, Ordering::Relaxed);
}

#[allow(dead_code)]
pub fn mark_agent_cursor(x: i32, y: i32) {
    LAST_AGENT_X.store(x, Ordering::Relaxed);
    LAST_AGENT_Y.store(y, Ordering::Relaxed);
    AGENT_ACTIVE.store(true, Ordering::Relaxed);
}

#[must_use]
pub const fn exceeded_takeover_radius(ax: i32, ay: i32, ux: i32, uy: i32) -> bool {
    let dx = (ux - ax).abs();
    let dy = (uy - ay).abs();
    dx > TAKEOVER_RADIUS_PX || dy > TAKEOVER_RADIUS_PX
}

#[must_use]
pub fn is_double_esc(prev: Option<Instant>, now: Instant) -> bool {
    prev.is_some_and(|p| now.duration_since(p) <= Duration::from_millis(DOUBLE_ESC_WINDOW_MS))
}

#[cfg(windows)]
mod native {
    use super::{
        exceeded_takeover_radius, is_double_esc, trigger, AGENT_ACTIVE, LAST_AGENT_X, LAST_AGENT_Y,
        TAKEOVER,
    };
    use crate::overlay;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::atomic::Ordering;
    use std::sync::Once;
    use std::time::{Duration, Instant};

    const MOD_ALT: u32 = 0x0001;
    const MOD_CONTROL: u32 = 0x0002;
    const MOD_NOREPEAT: u32 = 0x4000;
    const VK_BACK: u32 = 0x08;
    const VK_ESCAPE: i32 = 0x1B;
    const WM_HOTKEY: u32 = 0x0312;
    const PM_REMOVE: u32 = 0x0001;
    const HOTKEY_ID: i32 = 0xA101;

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

    #[link(name = "user32")]
    extern "system" {
        fn RegisterHotKey(hwnd: *mut c_void, id: i32, fs_modifiers: u32, vk: u32) -> i32;
        fn PeekMessageW(
            lp_msg: *mut Msg,
            hwnd: *mut c_void,
            w_msg_filter_min: u32,
            w_msg_filter_max: u32,
            w_remove_msg: u32,
        ) -> i32;
        fn GetAsyncKeyState(v_key: i32) -> i16;
        fn GetCursorPos(lp_point: *mut Point) -> i32;
    }

    static START_ONCE: Once = Once::new();

    pub fn start_watcher() {
        START_ONCE.call_once(|| {
            std::thread::spawn(|| {
                // SAFETY: registers a thread-local hotkey (`hwnd = null`).
                unsafe {
                    let _ = RegisterHotKey(
                        ptr::null_mut(),
                        HOTKEY_ID,
                        MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
                        VK_BACK,
                    );
                }
                let mut msg: Msg = unsafe { std::mem::zeroed() };
                let mut prev_esc_down = false;
                let mut last_esc_tap: Option<Instant> = None;

                loop {
                    // 1. Hardware Ctrl+Alt+Backspace hotkey
                    // SAFETY: standard non-blocking message queue poll.
                    unsafe {
                        while PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                            if msg.message == WM_HOTKEY && msg.w_param as i32 == HOTKEY_ID {
                                trigger();
                                overlay::caption("Stopped — Ctrl+Alt+Backspace".to_string(), 2500);
                            }
                        }
                    }

                    // 2. Double-Esc stop (Skydive behavior)
                    // SAFETY: `GetAsyncKeyState` takes an integer virtual key code.
                    let esc_down = (unsafe { GetAsyncKeyState(VK_ESCAPE) } as u16 & 0x8000) != 0;
                    if esc_down && !prev_esc_down {
                        let now = Instant::now();
                        if is_double_esc(last_esc_tap, now) {
                            trigger();
                            last_esc_tap = None;
                            overlay::caption("Stopped — Esc x2".to_string(), 2500);
                        } else {
                            last_esc_tap = Some(now);
                        }
                    }
                    prev_esc_down = esc_down;

                    // 3. User-wins mouse takeover
                    if AGENT_ACTIVE.load(Ordering::Relaxed) && !TAKEOVER.load(Ordering::Relaxed) {
                        let ax = LAST_AGENT_X.load(Ordering::Relaxed);
                        let ay = LAST_AGENT_Y.load(Ordering::Relaxed);
                        if ax >= 0 && ay >= 0 {
                            let mut pt = Point { x: 0, y: 0 };
                            // SAFETY: valid stack `Point` pointer.
                            if unsafe { GetCursorPos(&mut pt) } != 0
                                && exceeded_takeover_radius(ax, ay, pt.x, pt.y)
                            {
                                TAKEOVER.store(true, Ordering::SeqCst);
                                AGENT_ACTIVE.store(false, Ordering::Relaxed);
                                overlay::caption(
                                    "Paused — you have control".to_string(),
                                    2500,
                                );
                            }
                        }
                    }

                    std::thread::sleep(Duration::from_millis(20));
                }
            });
        });
    }
}

#[cfg(windows)]
pub use native::start_watcher;

#[cfg(not(windows))]
pub fn start_watcher() {}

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

    #[test]
    fn detects_double_esc_within_window() {
        let t0 = Instant::now();
        assert!(!is_double_esc(None, t0));
        assert!(is_double_esc(Some(t0), t0 + Duration::from_millis(400)));
        assert!(!is_double_esc(Some(t0), t0 + Duration::from_millis(1200)));
    }

    #[test]
    fn detects_user_mouse_takeover_radius() {
        assert!(!exceeded_takeover_radius(500, 500, 520, 510));
        assert!(exceeded_takeover_radius(500, 500, 550, 500));
    }
}
