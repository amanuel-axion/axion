//! Energy + Zero-Crossing Rate Voice Activity Detection (VAD) and barge-in controller.

/// Tunable thresholds for frame-level speech detection (`10 ms` frames recommended).
#[derive(Debug, Clone, Copy)]
pub struct VadConfig {
    /// Minimum RMS level in dBFS to count as speech (e.g. `-38.0`).
    pub threshold_db: f32,
    /// Minimum zero-crossing rate (0.0..=1.0) to reject pure DC hum.
    pub min_zcr: f32,
    /// Consecutive silent frames required before leaving speech state.
    pub hangover_frames: u32,
    /// Consecutive speech frames required to trigger instant barge-in.
    pub barge_in_frames: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold_db: -38.0,
            min_zcr: 0.01,
            hangover_frames: 8,
            barge_in_frames: 2,
        }
    }
}

/// Frame-level Voice Activity Detector.
#[derive(Debug, Clone)]
pub struct Vad {
    cfg: VadConfig,
    in_speech: bool,
    silent_run: u32,
    active_run: u32,
}

impl Vad {
    /// Creates a new `Vad` with `cfg`.
    pub const fn new(cfg: VadConfig) -> Self {
        Self {
            cfg,
            in_speech: false,
            silent_run: 0,
            active_run: 0,
        }
    }

    /// Evaluates one audio frame and returns `true` when speech is active.
    pub fn process_frame(&mut self, frame: &[f32]) -> bool {
        if frame.is_empty() {
            return false;
        }
        let mut energy = 0.0f64;
        let mut crossings = 0usize;
        let mut prev = frame[0];
        for &s in frame {
            let v = f64::from(s);
            energy = f64::mul_add(v, v, energy);
            if (prev >= 0.0 && s < 0.0) || (prev < 0.0 && s >= 0.0) {
                crossings += 1;
            }
            prev = s;
        }
        let rms = (energy / frame.len() as f64).sqrt();
        let dbfs = if rms <= 1e-9 {
            -120.0f32
        } else {
            (20.0 * rms.log10()) as f32
        };
        let zcr = crossings as f32 / frame.len() as f32;
        let voiced = dbfs >= self.cfg.threshold_db && zcr >= self.cfg.min_zcr;

        if voiced {
            self.active_run = self.active_run.saturating_add(1);
            self.silent_run = 0;
            self.in_speech = true;
        } else {
            self.active_run = 0;
            self.silent_run = self.silent_run.saturating_add(1);
            if self.silent_run > self.cfg.hangover_frames {
                self.in_speech = false;
            }
        }
        self.in_speech
    }

    /// Returns consecutive voiced frames observed so far.
    pub const fn active_run(&self) -> u32 {
        self.active_run
    }
}

/// High-level duplex state events emitted per post-AEC audio frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuplexEvent {
    Silence,
    UserSpeaking,
    /// Fired immediately when the user talks over the assistant for `barge_in_frames`.
    BargeIn,
}

/// Tracks full-duplex speech turns and triggers instant barge-in cancellation.
#[derive(Debug, Clone)]
pub struct FullDuplexController {
    vad: Vad,
    barge_in_frames: u32,
}

impl FullDuplexController {
    /// Creates a new controller with `cfg`.
    pub const fn new(cfg: VadConfig) -> Self {
        Self {
            vad: Vad::new(cfg),
            barge_in_frames: cfg.barge_in_frames,
        }
    }

    /// Processes a post-AEC microphone frame and returns the duplex event.
    pub fn on_frame(&mut self, post_aec_frame: &[f32], assistant_speaking: bool) -> DuplexEvent {
        let speaking = self.vad.process_frame(post_aec_frame);
        if !speaking {
            return DuplexEvent::Silence;
        }
        if assistant_speaking && self.vad.active_run() >= self.barge_in_frames {
            return DuplexEvent::BargeIn;
        }
        DuplexEvent::UserSpeaking
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barge_in_fires_after_two_voiced_frames_during_playback() {
        let mut ctrl = FullDuplexController::new(VadConfig::default());
        let silence = [0.0f32; 160];
        assert_eq!(ctrl.on_frame(&silence, true), DuplexEvent::Silence);

        // Synthetic 1 kHz tone at 16 kHz sample rate (0.25 amplitude)
        let mut tone = [0.0f32; 160];
        for (i, slot) in tone.iter_mut().enumerate() {
            let phase = (i as f32) * std::f32::consts::TAU * 1000.0 / 16_000.0;
            *slot = phase.sin() * 0.25;
        }

        assert_eq!(ctrl.on_frame(&tone, true), DuplexEvent::UserSpeaking);
        assert_eq!(ctrl.on_frame(&tone, true), DuplexEvent::BargeIn);
    }
}
