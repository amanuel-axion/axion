//! Normalized Least Mean Squares (NLMS) Acoustic Echo Canceller.

/// Adaptive FIR echo canceller driven by far-end speaker reference `x(n)`.
#[derive(Debug, Clone)]
pub struct NlmsAec {
    weights: Vec<f32>,
    delay_line: Vec<f32>,
    cursor: usize,
    step_size: f32,
    regularization: f32,
}

impl NlmsAec {
    /// Creates an NLMS filter with `taps` coefficients (e.g. `128` for `8 ms` @ `16 kHz`).
    pub fn new(taps: usize, step_size: f32, regularization: f32) -> Self {
        let n = taps.max(8);
        Self {
            weights: vec![0.0; n],
            delay_line: vec![0.0; n],
            cursor: 0,
            step_size: step_size.clamp(0.01, 1.5),
            regularization: regularization.max(1e-6),
        }
    }

    /// Processes one pair of `(far_end_ref, mic_in)` and returns the echo-cancelled error sample.
    #[allow(clippy::suboptimal_flops)]
    pub fn process_sample(&mut self, far_end: f32, mic_in: f32) -> f32 {
        let n = self.weights.len();
        self.delay_line[self.cursor] = far_end;

        let mut y = 0.0f32;
        let mut norm = self.regularization;
        for (k, &w) in self.weights.iter().enumerate() {
            let idx = (self.cursor + n - k) % n;
            let x = self.delay_line[idx];
            y += w * x;
            norm += x * x;
        }

        let err = mic_in - y;
        let gain = (self.step_size * err) / norm;
        for (k, w) in self.weights.iter_mut().enumerate() {
            let idx = (self.cursor + n - k) % n;
            *w += gain * self.delay_line[idx];
        }

        self.cursor = (self.cursor + 1) % n;
        err
    }

    /// Cancels echo across a matching pair of far-end and microphone frames in place into `out`.
    pub fn process_frame(&mut self, far_end: &[f32], mic_in: &[f32], out: &mut [f32]) -> usize {
        let n = far_end.len().min(mic_in.len()).min(out.len());
        for i in 0..n {
            out[i] = self.process_sample(far_end[i], mic_in[i]);
        }
        n
    }

    /// Resets learned room-impulse filter weights to zero.
    pub fn reset(&mut self) {
        self.weights.fill(0.0);
        self.delay_line.fill(0.0);
        self.cursor = 0;
    }
}

/// Computes Echo Return Loss Enhancement (ERLE) in dB between `mic_in` and `residual`.
pub fn erle_db(mic_in: &[f32], residual: &[f32]) -> f32 {
    let n = mic_in.len().min(residual.len());
    if n == 0 {
        return 0.0;
    }
    let mut p_in = 0.0f64;
    let mut p_res = 0.0f64;
    for i in 0..n {
        let a = f64::from(mic_in[i]);
        let b = f64::from(residual[i]);
        p_in = f64::mul_add(a, a, p_in);
        p_res = f64::mul_add(b, b, p_res);
    }
    if p_in <= 1e-12 || p_res <= 1e-12 {
        return 0.0;
    }
    (10.0 * (p_in / p_res).log10()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nlms_attenuates_simulated_room_echo_by_over_15db() {
        let mut aec = NlmsAec::new(32, 0.8, 1e-3);
        let mut state = 0x1234_5678u64;
        let mut next_sample = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((state >> 32) as i32) as f32) / (i32::MAX as f32)
        };

        let room = [0.0f32, 0.0, 0.65, -0.3, 0.15, 0.08];
        let total = 3_200usize;
        let mut far = vec![0.0f32; total];
        let mut mic = vec![0.0f32; total];
        let mut out = vec![0.0f32; total];

        for i in 0..total {
            far[i] = next_sample() * 0.5;
            let mut echo = 0.0f32;
            for (k, &h) in room.iter().enumerate() {
                if i >= k {
                    echo = f32::mul_add(h, far[i - k], echo);
                }
            }
            mic[i] = echo;
        }

        aec.process_frame(&far, &mic, &mut out);
        let erle = erle_db(&mic[1_600..], &out[1_600..]);
        assert!(erle > 15.0, "expected ERLE > 15 dB, got {erle:.2} dB");
    }
}
