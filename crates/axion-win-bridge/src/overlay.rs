//! Native Win32 true-alpha (premultiplied ARGB) click-through Skydive overlay.
//! Pure Rust SDF anti-aliased renderer + `UpdateLayeredWindow`, zero external crates.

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

#[cfg_attr(not(windows), allow(dead_code))]
fn state_lock() -> &'static Mutex<OverlayState> {
    static STATE: OnceLock<Mutex<OverlayState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(OverlayState::default()))
}

#[must_use]
pub const fn rgb_to_colorref(rgb: u32) -> u32 {
    let r = (rgb >> 16) & 0xff;
    let g = (rgb >> 8) & 0xff;
    let b = rgb & 0xff;
    (b << 16) | (g << 8) | r
}

/// Signed distance from point `(px, py)` to a rounded rectangle centered at `(cx, cy)`.
#[must_use]
pub fn sd_round_rect(px: f32, py: f32, cx: f32, cy: f32, hw: f32, hh: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - (hw - r);
    let qy = (py - cy).abs() - (hh - r);
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
}

#[inline]
#[allow(dead_code)]
fn blend_premul(dst: &mut u32, r: u8, g: u8, b: u8, a: f32) {
    let sa = a.clamp(0.0, 1.0);
    if sa <= 0.002 {
        return;
    }
    let inv = 1.0 - sa;
    let db = (*dst & 0xff) as f32;
    let dg = ((*dst >> 8) & 0xff) as f32;
    let dr = ((*dst >> 16) & 0xff) as f32;
    let da = ((*dst >> 24) & 0xff) as f32;

    let oa = sa * 255.0 + da * inv;
    let ob = f32::from(b) * sa + db * inv;
    let og = f32::from(g) * sa + dg * inv;
    let or = f32::from(r) * sa + dr * inv;

    *dst = ((oa.clamp(0.0, 255.0) as u32) << 24)
        | ((or.clamp(0.0, 255.0) as u32) << 16)
        | ((og.clamp(0.0, 255.0) as u32) << 8)
        | (ob.clamp(0.0, 255.0) as u32);
}

#[cfg(windows)]
mod native {
    use super::{blend_premul, sd_round_rect, state_lock, HighlightSpec, OverlayState};
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::atomic::{AtomicIsize, Ordering};
    use std::sync::Once;
    use std::time::{Duration, Instant};

    const WS_POPUP: u32 = 0x8000_0000;
    const WS_EX_LAYERED: u32 = 0x0008_0000;
    const WS_EX_TRANSPARENT: u32 = 0x0000_0020;
    const WS_EX_TOPMOST: u32 = 0x0000_0008;
    const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
    const WS_EX_NOACTIVATE: u32 = 0x0800_0000;

    const ULW_ALPHA: u32 = 0x0000_0002;
    const AC_SRC_OVER: u8 = 0x00;
    const AC_SRC_ALPHA: u8 = 0x01;
    const DIB_RGB_COLORS: u32 = 0;
    const BI_RGB: u32 = 0;

    const SM_XVIRTUALSCREEN: i32 = 76;
    const SM_YVIRTUALSCREEN: i32 = 77;
    const SM_CXVIRTUALSCREEN: i32 = 78;
    const SM_CYVIRTUALSCREEN: i32 = 79;

    const PM_REMOVE: u32 = 0x0001;
    const TRANSPARENT_BK: i32 = 1;
    const DT_LEFT: u32 = 0x0000;
    const DT_CENTER: u32 = 0x0001;
    const DT_VCENTER: u32 = 0x0004;
    const DT_SINGLELINE: u32 = 0x0020;
    const DT_NOPREFIX: u32 = 0x0800;
    const SW_SHOWNOACTIVATE: i32 = 4;
    const SW_HIDE: i32 = 0;

    static OVERLAY_HWND: AtomicIsize = AtomicIsize::new(0);
    static START_ONCE: Once = Once::new();

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Size {
        cx: i32,
        cy: i32,
    }

    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct BlendFunction {
        blend_op: u8,
        blend_flags: u8,
        source_constant_alpha: u8,
        alpha_format: u8,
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
        fn GetDC(hwnd: *mut c_void) -> *mut c_void;
        fn ReleaseDC(hwnd: *mut c_void, hdc: *mut c_void) -> i32;
        fn GetSystemMetrics(n_index: i32) -> i32;
        fn UpdateLayeredWindow(
            hwnd: *mut c_void,
            hdc_dst: *mut c_void,
            ppt_dst: *const Point,
            psize: *const Size,
            hdc_src: *mut c_void,
            ppt_src: *const Point,
            cr_key: u32,
            pblend: *const BlendFunction,
            dw_flags: u32,
        ) -> i32;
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
        fn CreateCompatibleDC(hdc: *mut c_void) -> *mut c_void;
        fn DeleteDC(hdc: *mut c_void) -> i32;
        fn CreateDIBSection(
            hdc: *mut c_void,
            pbmi: *const BitmapInfo,
            usage: u32,
            ppv_bits: *mut *mut c_void,
            h_section: *mut c_void,
            offset: u32,
        ) -> *mut c_void;
        fn SelectObject(hdc: *mut c_void, h: *mut c_void) -> *mut c_void;
        fn DeleteObject(ho: *mut c_void) -> i32;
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

    fn draw_rounded_box(
        px: &mut [u32],
        stride: usize,
        height: usize,
        x0: i32,
        y0: i32,
        w: i32,
        h: i32,
        radius: f32,
        pad: i32,
        mut shader: impl FnMut(&mut u32, f32),
    ) {
        let min_x = (x0 - pad).max(0) as usize;
        let min_y = (y0 - pad).max(0) as usize;
        let max_x = ((x0 + w + pad).max(0) as usize).min(stride);
        let max_y = ((y0 + h + pad).max(0) as usize).min(height);
        let cx = x0 as f32 + w as f32 * 0.5;
        let cy = y0 as f32 + h as f32 * 0.5;
        let hw = w as f32 * 0.5;
        let hh = h as f32 * 0.5;

        for y in min_y..max_y {
            let fy = y as f32 + 0.5;
            let row = &mut px[y * stride..y * stride + stride];
            for x in min_x..max_x {
                let fx = x as f32 + 0.5;
                let d = sd_round_rect(fx, fy, cx, cy, hw, hh, radius);
                shader(&mut row[x], d);
            }
        }
    }

    fn draw_circle(
        px: &mut [u32],
        stride: usize,
        height: usize,
        cx: f32,
        cy: f32,
        radius: f32,
        r: u8,
        g: u8,
        b: u8,
        glow: f32,
    ) {
        let pad = (glow + radius + 2.0) as i32;
        let min_x = ((cx as i32) - pad).max(0) as usize;
        let min_y = ((cy as i32) - pad).max(0) as usize;
        let max_x = (((cx as i32) + pad).max(0) as usize).min(stride);
        let max_y = (((cy as i32) + pad).max(0) as usize).min(height);
        for y in min_y..max_y {
            let dy = y as f32 + 0.5 - cy;
            let row = &mut px[y * stride..y * stride + stride];
            for x in min_x..max_x {
                let dx = x as f32 + 0.5 - cx;
                let d = (dx * dx + dy * dy).sqrt() - radius;
                if d > 0.0 && d < glow {
                    let ga = (1.0 - d / glow).powi(2) * 0.45;
                    blend_premul(&mut row[x], r, g, b, ga);
                }
                if d < 1.0 {
                    let ca = (0.5 - d).clamp(0.0, 1.0);
                    blend_premul(&mut row[x], r, g, b, ca);
                }
            }
        }
    }

    fn render_frame(hwnd: *mut c_void, st: &OverlayState) {
        // SAFETY: Win32 screen metrics + compatible DC / DIB section lifecycle.
        unsafe {
            let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
            let vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1280);
            let vh = GetSystemMetrics(SM_CYVIRTUALSCREEN).max(720);

            let screen_dc = GetDC(ptr::null_mut());
            if screen_dc.is_null() {
                return;
            }
            let mem_dc = CreateCompatibleDC(screen_dc);
            if mem_dc.is_null() {
                let _ = ReleaseDC(ptr::null_mut(), screen_dc);
                return;
            }

            let bmi = BitmapInfo {
                bmi_header: BitmapInfoHeader {
                    bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                    bi_width: vw,
                    bi_height: -vh, // top-down
                    bi_planes: 1,
                    bi_bit_count: 32,
                    bi_compression: BI_RGB,
                    bi_size_image: 0,
                    bi_x_pels_per_meter: 0,
                    bi_y_pels_per_meter: 0,
                    bi_clr_used: 0,
                    bi_clr_important: 0,
                },
                bmi_colors: [0],
            };

            let mut bits: *mut c_void = ptr::null_mut();
            let dib = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, ptr::null_mut(), 0);
            if dib.is_null() || bits.is_null() {
                let _ = DeleteDC(mem_dc);
                let _ = ReleaseDC(ptr::null_mut(), screen_dc);
                return;
            }
            let old_bmp = SelectObject(mem_dc, dib);
            let stride = vw as usize;
            let height = vh as usize;
            let pixels = std::slice::from_raw_parts_mut(bits.cast::<u32>(), stride * height);
            pixels.fill(0);

            // Track text draws to restore alpha channel cleanly (GDI DrawTextW zeroes alpha).
            let mut text_jobs: Vec<(Rect, String, u32)> = Vec::new();

            if let Some(h) = &st.highlight {
                let lx = h.x - vx;
                let ly = h.y - vy;
                let ar = ((h.color_rgb >> 16) & 0xff) as u8;
                let ag = ((h.color_rgb >> 8) & 0xff) as u8;
                let ab = (h.color_rgb & 0xff) as u8;

                // Soft outer glow + translucent interior wash + razor-sharp 2px anti-aliased ring.
                draw_rounded_box(pixels, stride, height, lx, ly, h.w, h.h, 12.0, 14, |dst, d| {
                    if d < 0.0 {
                        blend_premul(dst, ar, ag, ab, 0.07);
                    }
                    if d > -1.0 && d < 12.0 {
                        let g = (1.0 - (d.max(0.0) / 12.0)).powi(2) * 0.34;
                        blend_premul(dst, ar, ag, ab, g);
                    }
                    let ring_alpha = (1.2 - (d).abs()).clamp(0.0, 1.0);
                    if ring_alpha > 0.0 {
                        blend_premul(dst, ar, ag, ab, ring_alpha * 0.95);
                    }
                });

                if !h.label.trim().is_empty() {
                    let pw = (h.label.len() as i32 * 8 + 32).clamp(84, 380);
                    let ph = 30;
                    let px0 = lx;
                    let py0 = (ly - ph - 10).max(12);

                    draw_rounded_box(pixels, stride, height, px0, py0, pw, ph, 15.0, 12, |dst, d| {
                        // Soft shadow
                        if d > -2.0 && d < 10.0 {
                            let sa = (1.0 - (d.max(0.0) / 10.0)).powi(2) * 0.38;
                            blend_premul(dst, 0, 0, 0, sa);
                        }
                        // Dark frosted glass fill
                        if d < 0.8 {
                            let fa = (0.6 - d).clamp(0.0, 1.0) * 0.90;
                            blend_premul(dst, 18, 20, 26, fa);
                        }
                        // Crisp thin rim
                        let rim = (0.85 - d.abs()).clamp(0.0, 1.0);
                        if rim > 0.0 {
                            blend_premul(dst, ar, ag, ab, rim * 0.75);
                        }
                    });
                    text_jobs.push((
                        Rect {
                            left: px0,
                            top: py0,
                            right: px0 + pw,
                            bottom: py0 + ph,
                        },
                        h.label.clone(),
                        DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                    ));
                }
            }

            if let Some((cap, _)) = &st.caption {
                if !cap.trim().is_empty() {
                    let pw = (cap.len() as i32 * 8 + 68).clamp(180, 620);
                    let ph = 42;
                    let px0 = (vw - pw) / 2;
                    let py0 = (vh - 96).max(32); // bottom-center, above taskbar

                    draw_rounded_box(pixels, stride, height, px0, py0, pw, ph, 21.0, 16, |dst, d| {
                        // Soft drop shadow
                        if d > -1.0 && d < 14.0 {
                            let sa = (1.0 - (d.max(0.0) / 14.0)).powi(2) * 0.45;
                            blend_premul(dst, 0, 0, 0, sa);
                        }
                        // Frosted dark glass body
                        if d < 0.8 {
                            let fa = (0.6 - d).clamp(0.0, 1.0) * 0.92;
                            blend_premul(dst, 16, 18, 22, fa);
                        }
                        // Subtle translucent glass rim
                        let rim = (0.75 - d.abs()).clamp(0.0, 1.0);
                        if rim > 0.0 {
                            blend_premul(dst, 255, 255, 255, rim * 0.22);
                        }
                    });

                    // Live emerald pulse dot
                    draw_circle(
                        pixels,
                        stride,
                        height,
                        px0 as f32 + 22.0,
                        py0 as f32 + ph as f32 * 0.5,
                        4.5,
                        52,
                        211,
                        153,
                        9.0,
                    );

                    text_jobs.push((
                        Rect {
                            left: px0 + 36,
                            top: py0,
                            right: px0 + pw - 18,
                            bottom: py0 + ph,
                        },
                        cap.clone(),
                        DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                    ));
                }
            }

            // Draw crisp white text onto a temp mask (so GDI text never zeroes pill alpha!)
            if !text_jobs.is_empty() {
                let text_dc = CreateCompatibleDC(screen_dc);
                let mut tbits: *mut c_void = ptr::null_mut();
                let tdib = CreateDIBSection(text_dc, &bmi, DIB_RGB_COLORS, &mut tbits, ptr::null_mut(), 0);
                if !text_dc.is_null() && !tdib.is_null() && !tbits.is_null() {
                    let old_tbmp = SelectObject(text_dc, tdib);
                    let tpx = std::slice::from_raw_parts_mut(tbits.cast::<u32>(), stride * height);
                    tpx.fill(0);

                    let face = utf16_z("Segoe UI");
                    let font = CreateFontW(
                        -16, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr(),
                    );
                    let old_font = SelectObject(text_dc, font);
                    let _ = SetBkMode(text_dc, TRANSPARENT_BK);
                    let _ = SetTextColor(text_dc, 0x00FF_FFFF);

                    for (mut rc, text, fmt) in text_jobs {
                        let wide = utf16_z(&text);
                        let _ = DrawTextW(
                            text_dc,
                            wide.as_ptr(),
                            (wide.len().saturating_sub(1)) as i32,
                            &mut rc,
                            fmt,
                        );
                        // Composite white anti-aliased luminance as true premultiplied alpha!
                        let y0 = rc.top.max(0) as usize;
                        let y1 = (rc.bottom.max(0) as usize).min(height);
                        let x0 = rc.left.max(0) as usize;
                        let x1 = (rc.right.max(0) as usize).min(stride);
                        for y in y0..y1 {
                            let row_off = y * stride;
                            for x in x0..x1 {
                                let tp = tpx[row_off + x];
                                let lum = ((tp >> 16) & 0xff)
                                    .max((tp >> 8) & 0xff)
                                    .max(tp & 0xff);
                                if lum > 0 {
                                    blend_premul(
                                        &mut pixels[row_off + x],
                                        245,
                                        247,
                                        250,
                                        lum as f32 / 255.0,
                                    );
                                }
                            }
                        }
                    }

                    let _ = SelectObject(text_dc, old_font);
                    let _ = DeleteObject(font);
                    let _ = SelectObject(text_dc, old_tbmp);
                    let _ = DeleteObject(tdib);
                    let _ = DeleteDC(text_dc);
                }
            }

            let dst_pt = Point { x: vx, y: vy };
            let src_pt = Point { x: 0, y: 0 };
            let size = Size { cx: vw, cy: vh };
            let blend = BlendFunction {
                blend_op: AC_SRC_OVER,
                blend_flags: 0,
                source_constant_alpha: 255,
                alpha_format: AC_SRC_ALPHA,
            };
            let _ = UpdateLayeredWindow(
                hwnd,
                screen_dc,
                &dst_pt,
                &size,
                mem_dc,
                &src_pt,
                0,
                &blend,
                ULW_ALPHA,
            );

            let _ = SelectObject(mem_dc, old_bmp);
            let _ = DeleteObject(dib);
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(ptr::null_mut(), screen_dc);
        }
    }

    extern "system" fn wnd_proc(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> isize {
        // SAFETY: default Win32 message handling; painting happens via `UpdateLayeredWindow`.
        unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
    }

    pub fn ensure_started() {
        START_ONCE.call_once(|| {
            std::thread::spawn(|| {
                let class_name = utf16_z("AxionSkydiveOverlayV2");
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
                    CreateWindowExW(
                        WS_EX_LAYERED
                            | WS_EX_TRANSPARENT
                            | WS_EX_TOPMOST
                            | WS_EX_TOOLWINDOW
                            | WS_EX_NOACTIVATE,
                        class_name.as_ptr(),
                        title.as_ptr(),
                        WS_POPUP,
                        vx,
                        vy,
                        vw,
                        vh,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                    )
                };
                if hwnd.is_null() {
                    return;
                }
                OVERLAY_HWND.store(hwnd as isize, Ordering::SeqCst);

                let mut msg: Msg = unsafe { std::mem::zeroed() };
                loop {
                    // SAFETY: non-blocking Win32 message pump.
                    unsafe {
                        while PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                            let _ = TranslateMessage(&msg);
                            let _ = DispatchMessageW(&msg);
                        }
                    }
                    let now = Instant::now();
                    let expired_to_clear = state_lock().lock().ok().and_then(|mut st| {
                        let before = st.has_active(now);
                        st.prune_expired(now);
                        let after = st.has_active(now);
                        if before && !after {
                            Some(())
                        } else {
                            None
                        }
                    });
                    if expired_to_clear.is_some() {
                        // SAFETY: hides expired overlay cleanly.
                        unsafe {
                            let _ = ShowWindow(hwnd, SW_HIDE);
                        }
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
            });
        });
    }

    fn flush_now() {
        let raw = OVERLAY_HWND.load(Ordering::SeqCst);
        if raw == 0 {
            return;
        }
        let hwnd = raw as *mut c_void;
        let snapshot = state_lock().lock().ok().map(|s| s.clone());
        let Some(st) = snapshot else {
            return;
        };
        if st.has_active(Instant::now()) {
            render_frame(hwnd, &st);
            // SAFETY: shows without stealing keyboard focus.
            unsafe {
                let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            }
        } else {
            // SAFETY: hides cleanly when empty.
            unsafe {
                let _ = ShowWindow(hwnd, SW_HIDE);
            }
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
                color_rgb: 0x34D399,
                expires_at: exp,
            });
        }
        flush_now();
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
        flush_now();
    }

    pub fn clear() {
        if let Ok(mut st) = state_lock().lock() {
            st.highlight = None;
            st.caption = None;
        }
        flush_now();
    }
}

#[cfg(windows)]
pub use native::{caption, clear, highlight};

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
    fn sdf_round_rect_inside_and_outside() {
        assert!(sd_round_rect(50.0, 50.0, 50.0, 50.0, 20.0, 10.0, 5.0) < 0.0);
        assert!(sd_round_rect(100.0, 50.0, 50.0, 50.0, 20.0, 10.0, 5.0) > 0.0);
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
                color_rgb: 0x34D399,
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
