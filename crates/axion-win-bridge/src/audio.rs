//! Native Windows 11 PCM audio probe & capture via `winmm.dll` FFI.
//! Zero external crates, zero subprocess wrappers, 16 kHz / 16-bit mono PCM.

#[derive(Clone, Debug)]
pub struct AudioDevices {
    pub input_devices: u32,
    pub output_devices: u32,
}

#[derive(Clone, Debug)]
pub struct CaptureStats {
    pub sample_rate: u32,
    pub samples: usize,
    pub rms_dbfs: f32,
    pub peak: f32,
    pub zcr: f32,
}

#[must_use]
pub fn analyze_pcm_i16(samples: &[i16], sample_rate: u32) -> CaptureStats {
    if samples.is_empty() {
        return CaptureStats {
            sample_rate,
            samples: 0,
            rms_dbfs: -96.0,
            peak: 0.0,
            zcr: 0.0,
        };
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    let mut crossings = 0usize;
    let mut prev_pos = samples[0] >= 0;

    for &s in samples {
        let f = f32::from(s) / 32_768.0;
        let abs_f = f.abs();
        if abs_f > peak {
            peak = abs_f;
        }
        sum_sq += f64::from(f) * f64::from(f);
        let pos = s >= 0;
        if pos != prev_pos {
            crossings += 1;
            prev_pos = pos;
        }
    }

    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    let rms_dbfs = if rms > 1e-6 {
        20.0 * rms.log10()
    } else {
        -96.0
    };
    let zcr = crossings as f32 / samples.len().max(1) as f32;

    CaptureStats {
        sample_rate,
        samples: samples.len(),
        rms_dbfs,
        peak,
        zcr,
    }
}

#[cfg(windows)]
mod native {
    use super::{analyze_pcm_i16, AudioDevices, CaptureStats};
    use std::ffi::c_void;
    use std::ptr;
    use std::time::{Duration, Instant};

    const WAVE_FORMAT_PCM: u16 = 1;
    const WAVE_MAPPER: u32 = u32::MAX;
    const WHDR_DONE: u32 = 0x0000_0001;

    #[repr(C)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C)]
    struct WaveHdr {
        lp_data: *mut i8,
        dw_buffer_length: u32,
        dw_bytes_recorded: u32,
        dw_user: usize,
        dw_flags: u32,
        dw_loops: u32,
        lp_next: *mut WaveHdr,
        reserved: usize,
    }

    #[link(name = "winmm")]
    extern "system" {
        fn waveInGetNumDevs() -> u32;
        fn waveOutGetNumDevs() -> u32;
        fn waveInOpen(
            phwi: *mut *mut c_void,
            u_device_id: u32,
            pwfx: *const WaveFormatEx,
            dw_callback: usize,
            dw_instance: usize,
            fdw_open: u32,
        ) -> u32;
        fn waveInPrepareHeader(hwi: *mut c_void, pwh: *mut WaveHdr, cbwh: u32) -> u32;
        fn waveInAddBuffer(hwi: *mut c_void, pwh: *mut WaveHdr, cbwh: u32) -> u32;
        fn waveInStart(hwi: *mut c_void) -> u32;
        fn waveInStop(hwi: *mut c_void) -> u32;
        fn waveInReset(hwi: *mut c_void) -> u32;
        fn waveInUnprepareHeader(hwi: *mut c_void, pwh: *mut WaveHdr, cbwh: u32) -> u32;
        fn waveInClose(hwi: *mut c_void) -> u32;
    }

    pub fn probe_devices() -> AudioDevices {
        // SAFETY: both `waveInGetNumDevs` and `waveOutGetNumDevs` take no pointers.
        unsafe {
            AudioDevices {
                input_devices: waveInGetNumDevs(),
                output_devices: waveOutGetNumDevs(),
            }
        }
    }

    pub fn capture_stats(duration_ms: u32) -> Result<CaptureStats, String> {
        let dur = duration_ms.clamp(50, 2000);
        let sample_rate: u32 = 16_000;
        let sample_count = (sample_rate as usize * dur as usize) / 1000;
        let byte_len = (sample_count * std::mem::size_of::<i16>()) as u32;

        let fmt = WaveFormatEx {
            w_format_tag: WAVE_FORMAT_PCM,
            n_channels: 1,
            n_samples_per_sec: sample_rate,
            n_avg_bytes_per_sec: sample_rate * 2,
            n_block_align: 2,
            w_bits_per_sample: 16,
            cb_size: 0,
        };

        let mut handle: *mut c_void = ptr::null_mut();
        // SAFETY: valid `WaveFormatEx` pointer and output handle pointer.
        let rc_open = unsafe { waveInOpen(&mut handle, WAVE_MAPPER, &fmt, 0, 0, 0) };
        if rc_open != 0 || handle.is_null() {
            return Err(format!("waveInOpen failed: {rc_open}"));
        }

        let mut buf: Vec<i16> = vec![0i16; sample_count];
        let mut hdr = WaveHdr {
            lp_data: buf.as_mut_ptr().cast::<i8>(),
            dw_buffer_length: byte_len,
            dw_bytes_recorded: 0,
            dw_user: 0,
            dw_flags: 0,
            dw_loops: 0,
            lp_next: ptr::null_mut(),
            reserved: 0,
        };
        let hdr_size = std::mem::size_of::<WaveHdr>() as u32;

        // SAFETY: `buf` outlives the entire prepare -> record -> unprepare sequence.
        let rc_prep = unsafe { waveInPrepareHeader(handle, &mut hdr, hdr_size) };
        if rc_prep != 0 {
            unsafe {
                let _ = waveInClose(handle);
            }
            return Err(format!("waveInPrepareHeader failed: {rc_prep}"));
        }
        // SAFETY: header is prepared and valid.
        let rc_add = unsafe { waveInAddBuffer(handle, &mut hdr, hdr_size) };
        if rc_add != 0 {
            unsafe {
                let _ = waveInUnprepareHeader(handle, &mut hdr, hdr_size);
                let _ = waveInClose(handle);
            }
            return Err(format!("waveInAddBuffer failed: {rc_add}"));
        }
        // SAFETY: handle has a queued buffer ready to fill.
        let rc_start = unsafe { waveInStart(handle) };
        if rc_start != 0 {
            unsafe {
                let _ = waveInReset(handle);
                let _ = waveInUnprepareHeader(handle, &mut hdr, hdr_size);
                let _ = waveInClose(handle);
            }
            return Err(format!("waveInStart failed: {rc_start}"));
        }

        let deadline = Instant::now() + Duration::from_millis(u64::from(dur) + 250);
        // SAFETY: polling `dw_flags` written by winmm driver until `WHDR_DONE`.
        while unsafe { ptr::read_volatile(&hdr.dw_flags) } & WHDR_DONE == 0
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(5));
        }

        // SAFETY: stop, reset, unprepare, and close before freeing `buf`.
        let recorded_bytes = unsafe {
            let _ = waveInStop(handle);
            let _ = waveInReset(handle);
            let rec = ptr::read_volatile(&hdr.dw_bytes_recorded) as usize;
            let _ = waveInUnprepareHeader(handle, &mut hdr, hdr_size);
            let _ = waveInClose(handle);
            rec
        };

        let recorded_samples = (recorded_bytes / 2).min(buf.len());
        Ok(analyze_pcm_i16(&buf[..recorded_samples], sample_rate))
    }
}

#[cfg(windows)]
pub use native::{capture_stats, probe_devices};

#[cfg(not(windows))]
pub fn probe_devices() -> AudioDevices {
    AudioDevices {
        input_devices: 0,
        output_devices: 0,
    }
}

#[cfg(not(windows))]
pub fn capture_stats(_duration_ms: u32) -> Result<CaptureStats, String> {
    Err("winmm audio capture requires Windows (x86_64-pc-windows-gnu/msvc)".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyzes_silence_and_tone() {
        let silence = vec![0i16; 1600];
        let s = analyze_pcm_i16(&silence, 16_000);
        assert_eq!(s.samples, 1600);
        assert!(s.rms_dbfs <= -95.0);
        assert_eq!(s.peak, 0.0);

        let mut wave = Vec::with_capacity(1600);
        for i in 0..1600 {
            wave.push(if (i / 16) % 2 == 0 { 16_384 } else { -16_384 });
        }
        let w = analyze_pcm_i16(&wave, 16_000);
        assert!(w.rms_dbfs > -10.0);
        assert!(w.peak > 0.45);
        assert!(w.zcr > 0.01);
    }
}
