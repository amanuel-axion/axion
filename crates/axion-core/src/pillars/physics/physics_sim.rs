//! Pillar 2B: Thermal, RC circuit, wave/quantum, and kinematics simulations.
//!
//! Composes Pillar 1E (`rk4_step`) with Pillar 2A (`Dim`/`Quantity`/constants).
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

use std::fmt;

use crate::calculus_prob::rk4_step;
use crate::units::{Dim, Quantity, BOLTZMANN_J_K, PLANCK_J_S};

/// Error returned for invalid physical simulation parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhysicsError {
    /// Non-positive, negative, or non-finite physical parameter.
    InvalidParam(String),
}

impl fmt::Display for PhysicsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(msg) => write!(f, "invalid physics parameter: {msg}"),
        }
    }
}

impl std::error::Error for PhysicsError {}

/// Parameters for a lumped-parameter CPU thermal simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalConfig {
    /// Sustained package power (`W`).
    pub power_w: f64,
    /// Ambient air temperature (`°C`).
    pub ambient_c: f64,
    /// Initial die temperature (`°C`).
    pub initial_c: f64,
    /// Junction-to-ambient thermal resistance (`K/W`).
    pub thermal_resistance_k_per_w: f64,
    /// Thermal capacitance of die + heatsink (`J/K`).
    pub thermal_capacitance_j_per_k: f64,
    /// Throttling threshold (`°C`).
    pub throttle_c: f64,
    /// Simulation duration (`s`).
    pub duration_s: f64,
    /// RK4 integration timestep (`s`).
    pub dt_s: f64,
}

/// Summary of a simulated CPU thermal curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalTrace {
    pub final_temp_c: f64,
    pub peak_temp_c: f64,
    pub steady_state_temp_c: f64,
    pub throttled: bool,
    pub time_to_throttle_s: Option<f64>,
}

/// Simulate CPU die temperature using RK4 on `dT/dt = (P - (T - T_amb) / R_th) / C_th`.
///
/// # Errors
/// Returns [`PhysicsError::InvalidParam`] if resistances, capacitance, duration, or `dt` are invalid.
pub fn simulate_cpu_thermal(cfg: ThermalConfig) -> Result<ThermalTrace, PhysicsError> {
    if cfg.thermal_resistance_k_per_w <= 0.0
        || cfg.thermal_capacitance_j_per_k <= 0.0
        || cfg.duration_s < 0.0
        || cfg.dt_s <= 0.0
        || !cfg.power_w.is_finite()
    {
        return Err(PhysicsError::InvalidParam(
            "R_th, C_th, dt_s must be > 0 and duration_s >= 0".to_string(),
        ));
    }

    let steady_state = cfg.power_w.mul_add(cfg.thermal_resistance_k_per_w, cfg.ambient_c);
    let mut temp = cfg.initial_c;
    let mut peak = temp;
    let mut time_to_throttle = if temp >= cfg.throttle_c {
        Some(0.0)
    } else {
        None
    };

    let mut elapsed = 0.0;
    loop {
        if elapsed + 1e-12 >= cfg.duration_s {
            break;
        }
        let step = (cfg.duration_s - elapsed).min(cfg.dt_s);
        let next = rk4_step(
            |_t, cur_t| {
                let dissipated = (cur_t - cfg.ambient_c) / cfg.thermal_resistance_k_per_w;
                (cfg.power_w - dissipated) / cfg.thermal_capacitance_j_per_k
            },
            elapsed,
            temp,
            step,
        )
        .map_err(|e| PhysicsError::InvalidParam(e.to_string()))?;
        elapsed += step;
        temp = next;
        if temp > peak {
            peak = temp;
        }
        if time_to_throttle.is_none() && temp >= cfg.throttle_c {
            time_to_throttle = Some(elapsed);
        }
    }

    Ok(ThermalTrace {
        final_temp_c: temp,
        peak_temp_c: peak,
        steady_state_temp_c: steady_state,
        throttled: time_to_throttle.is_some(),
        time_to_throttle_s: time_to_throttle,
    })
}

/// RC circuit time constant `τ = R · C` (`[s]`).
///
/// # Errors
/// Returns [`PhysicsError::InvalidParam`] if `r_ohm <= 0` or `c_farad <= 0`.
pub fn rc_time_constant_s(r_ohm: f64, c_farad: f64) -> Result<Quantity, PhysicsError> {
    if r_ohm <= 0.0 || c_farad <= 0.0 || !r_ohm.is_finite() || !c_farad.is_finite() {
        return Err(PhysicsError::InvalidParam(
            "R and C must be finite and > 0".to_string(),
        ));
    }
    Ok(Quantity::new(r_ohm, Dim::RESISTANCE).mul_qty(Quantity::new(c_farad, Dim::CAPACITANCE)))
}

/// Simulate RC capacitor charging voltage using RK4 on `dV/dt = (V_s - V) / (R · C)`.
///
/// # Errors
/// Returns [`PhysicsError::InvalidParam`] if `r_ohm`, `c_farad`, `dt_s <= 0`, or `duration_s < 0`.
pub fn simulate_rc_charging(
    v_source: f64,
    v_initial: f64,
    r_ohm: f64,
    c_farad: f64,
    duration_s: f64,
    dt_s: f64,
) -> Result<Quantity, PhysicsError> {
    let tau = rc_time_constant_s(r_ohm, c_farad)?.value;
    if duration_s < 0.0 || dt_s <= 0.0 {
        return Err(PhysicsError::InvalidParam(
            "duration_s must be >= 0 and dt_s > 0".to_string(),
        ));
    }
    let mut volt = v_initial;
    let mut elapsed = 0.0;
    loop {
        if elapsed + 1e-12 >= duration_s {
            break;
        }
        let step = (duration_s - elapsed).min(dt_s);
        volt = rk4_step(|_t, cur_v| (v_source - cur_v) / tau, elapsed, volt, step)
            .map_err(|e| PhysicsError::InvalidParam(e.to_string()))?;
        elapsed += step;
    }
    Ok(Quantity::new(volt, Dim::VOLTAGE))
}

/// Wave equation: `λ = v / f` (`[m]`).
///
/// # Errors
/// Returns [`PhysicsError::InvalidParam`] if `wave_speed_m_s < 0` or `freq_hz <= 0`.
pub fn wavelength_m(wave_speed_m_s: f64, freq_hz: f64) -> Result<Quantity, PhysicsError> {
    if wave_speed_m_s < 0.0 || freq_hz <= 0.0 {
        return Err(PhysicsError::InvalidParam(
            "wave_speed must be >= 0 and freq_hz > 0".to_string(),
        ));
    }
    Ok(Quantity::new(wave_speed_m_s / freq_hz, Dim::LENGTH))
}

/// Photon energy: `E = h · f` (`[J]`).
///
/// # Errors
/// Returns [`PhysicsError::InvalidParam`] if `freq_hz <= 0`.
pub fn photon_energy_j(freq_hz: f64) -> Result<Quantity, PhysicsError> {
    if freq_hz <= 0.0 || !freq_hz.is_finite() {
        return Err(PhysicsError::InvalidParam(
            "freq_hz must be finite and > 0".to_string(),
        ));
    }
    Ok(Quantity::new(PLANCK_J_S * freq_hz, Dim::ENERGY))
}

/// Landauer thermodynamic lower bound per erased bit: `E_min = k_B · T · ln(2)` (`[J]`).
///
/// # Errors
/// Returns [`PhysicsError::InvalidParam`] if `temp_k <= 0`.
pub fn landauer_limit_j(temp_k: f64) -> Result<Quantity, PhysicsError> {
    if temp_k <= 0.0 || !temp_k.is_finite() {
        return Err(PhysicsError::InvalidParam(
            "temperature must be finite and > 0 K".to_string(),
        ));
    }
    Ok(Quantity::new(
        BOLTZMANN_J_K * temp_k * std::f64::consts::LN_2,
        Dim::ENERGY,
    ))
}

/// Ideal projectile motion results on flat ground (ignoring air drag).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectileResult {
    pub flight_time: Quantity,
    pub max_height: Quantity,
    pub range: Quantity,
}

/// Compute flat-ground ideal projectile flight time, max height, and range.
///
/// # Errors
/// Returns [`PhysicsError::InvalidParam`] if `speed_m_s < 0`, `angle_rad` is outside `[0, π/2]`, or `g <= 0`.
pub fn projectile_motion(
    speed_m_s: f64,
    angle_rad: f64,
    gravity_m_s2: f64,
) -> Result<ProjectileResult, PhysicsError> {
    if speed_m_s < 0.0
        || !(0.0..=std::f64::consts::FRAC_PI_2).contains(&angle_rad)
        || gravity_m_s2 <= 0.0
    {
        return Err(PhysicsError::InvalidParam(
            "speed >= 0, angle in [0, pi/2], gravity > 0 required".to_string(),
        ));
    }
    let vy = speed_m_s * angle_rad.sin();
    let vx = speed_m_s * angle_rad.cos();
    let flight_t = (2.0 * vy) / gravity_m_s2;
    let max_h = (vy * vy) / (2.0 * gravity_m_s2);
    let dist = vx * flight_t;
    Ok(ProjectileResult {
        flight_time: Quantity::new(flight_t, Dim::TIME),
        max_height: Quantity::new(max_h, Dim::LENGTH),
        range: Quantity::new(dist, Dim::LENGTH),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::SPEED_OF_LIGHT_M_S;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (diff {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn rk4_cpu_thermal_matches_analytical_exponential() {
        let cfg = ThermalConfig {
            power_w: 25.0,
            ambient_c: 25.0,
            initial_c: 25.0,
            thermal_resistance_k_per_w: 3.0, // steady state = 25 + 75 = 100 C
            thermal_capacitance_j_per_k: 10.0, // tau = 30 s
            throttle_c: 90.0,
            duration_s: 60.0,
            dt_s: 0.25,
        };
        let trace = simulate_cpu_thermal(cfg);
        assert!(trace.is_ok());
        if let Ok(t) = trace {
            assert_close(t.steady_state_temp_c, 100.0, 1e-9);
            // Analytical T(60) = 25 + 75 * (1 - exp(-60/30))
            let expected = 75.0_f64.mul_add(1.0 - (-2.0_f64).exp(), 25.0);
            assert_close(t.final_temp_c, expected, 1e-6);
            // T(60) = 89.85 C < 90.0 C, so not throttled yet; at 70 s it crosses 90 C.
            assert!(!t.throttled);
            let longer = simulate_cpu_thermal(ThermalConfig { duration_s: 70.0, ..cfg });
            assert!(matches!(longer, Ok(lt) if lt.throttled && lt.time_to_throttle_s.is_some()));
        }
    }

    #[test]
    fn rk4_rc_charging_matches_analytical_curve() {
        let tau = rc_time_constant_s(1_000.0, 1e-3);
        assert!(matches!(tau, Ok(q) if q.dim == Dim::TIME && (q.value - 1.0).abs() < 1e-12));

        let v = simulate_rc_charging(5.0, 0.0, 1_000.0, 1e-3, 1.0, 0.01);
        assert!(v.is_ok());
        if let Ok(q) = v {
            assert_eq!(q.dim, Dim::VOLTAGE);
            let expected = 5.0 * (1.0 - (-1.0_f64).exp());
            assert_close(q.value, expected, 1e-7);
        }
    }

    #[test]
    fn waves_landauer_and_projectile_match_physics() {
        // 2.4 GHz Wi-Fi wavelength ~ 0.1249 m.
        let wl = wavelength_m(SPEED_OF_LIGHT_M_S, 2.4e9);
        assert!(matches!(wl, Ok(q) if q.dim == Dim::LENGTH && (q.value - 0.124_913_5).abs() < 1e-5));

        // 300 K Landauer limit ~ 2.87e-21 J/bit.
        let e_min = landauer_limit_j(300.0);
        assert!(matches!(e_min, Ok(q) if q.dim == Dim::ENERGY && (q.value - 2.870_9e-21).abs() < 1e-24));

        // Photon at 5e14 Hz (~600 nm orange light).
        let ph = photon_energy_j(5e14);
        assert!(matches!(ph, Ok(q) if q.dim == Dim::ENERGY && (q.value - 3.313_035e-19).abs() < 1e-24));

        // 45 deg projectile at v = 10 m/s, g = 10 m/s^2 -> range = 10 m.
        let proj = projectile_motion(10.0, std::f64::consts::FRAC_PI_4, 10.0);
        assert!(matches!(
            proj,
            Ok(p) if p.range.dim == Dim::LENGTH && (p.range.value - 10.0).abs() < 1e-9
        ));
    }
}
