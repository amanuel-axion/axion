//! Pillar 2A: SI Dimensional Analysis Guard & Hardware Physics Laws.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Every equation
//! checks SI base-unit exponents `(m, kg, s, A, K, mol, cd)` before accepting a result.

use std::fmt;

/// Speed of light in vacuum (`m/s`).
pub const SPEED_OF_LIGHT_M_S: f64 = 299_792_458.0;
/// Boltzmann constant (`J/K`).
pub const BOLTZMANN_J_K: f64 = 1.380_649e-23;
/// Planck constant (`J·s`).
pub const PLANCK_J_S: f64 = 6.626_070_15e-34;
/// Elementary charge (`C`).
pub const ELEMENTARY_CHARGE_C: f64 = 1.602_176_634e-19;

/// Error returned when a physical equation violates dimensional analysis or domain rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnitError {
    /// Attempted to add, subtract, or equate incompatible SI dimensions.
    Mismatch { lhs: Dim, rhs: Dim },
    /// Division by a zero scalar quantity.
    DivisionByZero,
    /// Attempted `sqrt` on a dimension with an odd exponent.
    OddRootExponent(Dim),
    /// Negative distance or non-finite physical value.
    InvalidValue(String),
}

impl fmt::Display for UnitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mismatch { lhs, rhs } => {
                write!(f, "unit mismatch: [{lhs}] vs [{rhs}]")
            }
            Self::DivisionByZero => write!(f, "division by zero quantity"),
            Self::OddRootExponent(d) => {
                write!(f, "cannot take square root of dimension [{d}]")
            }
            Self::InvalidValue(msg) => write!(f, "invalid physical value: {msg}"),
        }
    }
}

impl std::error::Error for UnitError {}

/// SI base dimension exponents: `(m, kg, s, A, K, mol, cd)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dim {
    pub m: i8,
    pub kg: i8,
    pub s: i8,
    pub a: i8,
    pub k: i8,
    pub mol: i8,
    pub cd: i8,
}

impl Dim {
    pub const DIMENSIONLESS: Self = Self::new(0, 0, 0, 0, 0, 0, 0);
    pub const LENGTH: Self = Self::new(1, 0, 0, 0, 0, 0, 0);
    pub const MASS: Self = Self::new(0, 1, 0, 0, 0, 0, 0);
    pub const TIME: Self = Self::new(0, 0, 1, 0, 0, 0, 0);
    pub const CURRENT: Self = Self::new(0, 0, 0, 1, 0, 0, 0);
    pub const TEMPERATURE: Self = Self::new(0, 0, 0, 0, 1, 0, 0);

    pub const VELOCITY: Self = Self::new(1, 0, -1, 0, 0, 0, 0);
    pub const ACCELERATION: Self = Self::new(1, 0, -2, 0, 0, 0, 0);
    pub const FORCE: Self = Self::new(1, 1, -2, 0, 0, 0, 0);
    pub const ENERGY: Self = Self::new(2, 1, -2, 0, 0, 0, 0);
    pub const POWER: Self = Self::new(2, 1, -3, 0, 0, 0, 0);
    pub const FREQUENCY: Self = Self::new(0, 0, -1, 0, 0, 0, 0);
    pub const CHARGE: Self = Self::new(0, 0, 1, 1, 0, 0, 0);
    pub const VOLTAGE: Self = Self::new(2, 1, -3, -1, 0, 0, 0);
    pub const RESISTANCE: Self = Self::new(2, 1, -3, -2, 0, 0, 0);
    pub const CAPACITANCE: Self = Self::new(-2, -1, 4, 2, 0, 0, 0);
    pub const THERMAL_RESISTANCE: Self = Self::new(-2, -1, 3, 0, 1, 0, 0);

    #[must_use]
    pub const fn new(m: i8, kg: i8, s: i8, a: i8, k: i8, mol: i8, cd: i8) -> Self {
        Self {
            m,
            kg,
            s,
            a,
            k,
            mol,
            cd,
        }
    }

    #[must_use]
    pub const fn mul(self, other: Self) -> Self {
        Self {
            m: self.m + other.m,
            kg: self.kg + other.kg,
            s: self.s + other.s,
            a: self.a + other.a,
            k: self.k + other.k,
            mol: self.mol + other.mol,
            cd: self.cd + other.cd,
        }
    }

    #[must_use]
    pub const fn div(self, other: Self) -> Self {
        Self {
            m: self.m - other.m,
            kg: self.kg - other.kg,
            s: self.s - other.s,
            a: self.a - other.a,
            k: self.k - other.k,
            mol: self.mol - other.mol,
            cd: self.cd - other.cd,
        }
    }

    #[must_use]
    pub const fn powi(self, exp: i8) -> Self {
        Self {
            m: self.m * exp,
            kg: self.kg * exp,
            s: self.s * exp,
            a: self.a * exp,
            k: self.k * exp,
            mol: self.mol * exp,
            cd: self.cd * exp,
        }
    }

    /// Take the dimensional square root, failing if any exponent is odd.
    ///
    /// # Errors
    /// Returns [`UnitError::OddRootExponent`] when any exponent is not divisible by `2`.
    pub const fn sqrt(self) -> Result<Self, UnitError> {
        if self.m % 2 != 0
            || self.kg % 2 != 0
            || self.s % 2 != 0
            || self.a % 2 != 0
            || self.k % 2 != 0
            || self.mol % 2 != 0
            || self.cd % 2 != 0
        {
            return Err(UnitError::OddRootExponent(self));
        }
        Ok(Self {
            m: self.m / 2,
            kg: self.kg / 2,
            s: self.s / 2,
            a: self.a / 2,
            k: self.k / 2,
            mol: self.mol / 2,
            cd: self.cd / 2,
        })
    }

    #[must_use]
    pub const fn is_compatible(self, other: Self) -> bool {
        self.m == other.m
            && self.kg == other.kg
            && self.s == other.s
            && self.a == other.a
            && self.k == other.k
            && self.mol == other.mol
            && self.cd == other.cd
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let parts = [
            ("m", self.m),
            ("kg", self.kg),
            ("s", self.s),
            ("A", self.a),
            ("K", self.k),
            ("mol", self.mol),
            ("cd", self.cd),
        ];
        let mut first = true;
        for (sym, exp) in parts {
            if exp == 0 {
                continue;
            }
            if !first {
                write!(f, "·")?;
            }
            first = false;
            if exp == 1 {
                write!(f, "{sym}")?;
            } else {
                write!(f, "{sym}^{exp}")?;
            }
        }
        if first {
            write!(f, "1")?;
        }
        Ok(())
    }
}

/// Physical value paired with its verified SI dimension.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quantity {
    pub value: f64,
    pub dim: Dim,
}

impl Quantity {
    #[must_use]
    pub const fn new(value: f64, dim: Dim) -> Self {
        Self { value, dim }
    }

    /// Add two quantities after enforcing identical SI dimensions.
    ///
    /// # Errors
    /// Returns [`UnitError::Mismatch`] if dimensions differ.
    pub fn try_add(self, other: Self) -> Result<Self, UnitError> {
        if !self.dim.is_compatible(other.dim) {
            return Err(UnitError::Mismatch {
                lhs: self.dim,
                rhs: other.dim,
            });
        }
        Ok(Self::new(self.value + other.value, self.dim))
    }

    /// Subtract two quantities after enforcing identical SI dimensions.
    ///
    /// # Errors
    /// Returns [`UnitError::Mismatch`] if dimensions differ.
    pub fn try_sub(self, other: Self) -> Result<Self, UnitError> {
        if !self.dim.is_compatible(other.dim) {
            return Err(UnitError::Mismatch {
                lhs: self.dim,
                rhs: other.dim,
            });
        }
        Ok(Self::new(self.value - other.value, self.dim))
    }

    #[must_use]
    pub fn mul_qty(self, other: Self) -> Self {
        Self::new(self.value * other.value, self.dim.mul(other.dim))
    }

    /// Divide two quantities, checking for zero denominator.
    ///
    /// # Errors
    /// Returns [`UnitError::DivisionByZero`] when `other.value == 0.0`.
    pub fn try_div(self, other: Self) -> Result<Self, UnitError> {
        if other.value == 0.0 {
            return Err(UnitError::DivisionByZero);
        }
        Ok(Self::new(self.value / other.value, self.dim.div(other.dim)))
    }

    #[must_use]
    pub fn powi(self, exp: i8) -> Self {
        Self::new(self.value.powi(i32::from(exp)), self.dim.powi(exp))
    }

    /// Square root of a quantity, checking non-negativity and even exponents.
    ///
    /// # Errors
    /// Returns [`UnitError::OddRootExponent`] or [`UnitError::InvalidValue`].
    pub fn sqrt(self) -> Result<Self, UnitError> {
        if self.value < 0.0 {
            return Err(UnitError::InvalidValue(format!(
                "sqrt of negative quantity {}",
                self.value
            )));
        }
        let dim = self.dim.sqrt()?;
        Ok(Self::new(self.value.sqrt(), dim))
    }
}

impl fmt::Display for Quantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} [{}]", self.value, self.dim)
    }
}

/// Newton's second law: `F = m · a` (`[N]`).
#[must_use]
pub fn newtons_second_law(mass_kg: f64, accel_m_s2: f64) -> Quantity {
    Quantity::new(mass_kg, Dim::MASS).mul_qty(Quantity::new(accel_m_s2, Dim::ACCELERATION))
}

/// Kinetic energy: `E = ½ m v²` (`[J]`).
#[must_use]
pub fn kinetic_energy(mass_kg: f64, velocity_m_s: f64) -> Quantity {
    let half_m = Quantity::new(0.5 * mass_kg, Dim::MASS);
    let v_sq = Quantity::new(velocity_m_s, Dim::VELOCITY).powi(2);
    half_m.mul_qty(v_sq)
}

/// Ohm's law: `V = I · R` (`[V]`).
#[must_use]
pub fn ohms_law_voltage(current_a: f64, resistance_ohm: f64) -> Quantity {
    Quantity::new(current_a, Dim::CURRENT).mul_qty(Quantity::new(resistance_ohm, Dim::RESISTANCE))
}

/// CMOS dynamic switching power: `P = C · V² · f` (`[W]`).
#[must_use]
pub fn cmos_dynamic_power(capacitance_f: f64, voltage_v: f64, freq_hz: f64) -> Quantity {
    let cap = Quantity::new(capacitance_f, Dim::CAPACITANCE);
    let v_sq = Quantity::new(voltage_v, Dim::VOLTAGE).powi(2);
    let freq = Quantity::new(freq_hz, Dim::FREQUENCY);
    cap.mul_qty(v_sq).mul_qty(freq)
}

/// Minimum speed-of-light propagation latency: `t = d / c` (`[s]`).
///
/// # Errors
/// Returns [`UnitError::InvalidValue`] if `distance_m < 0.0`.
pub fn speed_of_light_latency_s(distance_m: f64) -> Result<Quantity, UnitError> {
    if distance_m < 0.0 || !distance_m.is_finite() {
        return Err(UnitError::InvalidValue(
            "distance must be finite and >= 0".to_string(),
        ));
    }
    Quantity::new(distance_m, Dim::LENGTH).try_div(Quantity::new(SPEED_OF_LIGHT_M_S, Dim::VELOCITY))
}

/// Steady-state thermal rise: `ΔT = P · R_th` (`[K]`).
#[must_use]
pub fn thermal_rise_k(power_w: f64, thermal_resistance_k_per_w: f64) -> Quantity {
    Quantity::new(power_w, Dim::POWER).mul_qty(Quantity::new(
        thermal_resistance_k_per_w,
        Dim::THERMAL_RESISTANCE,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (diff {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn enforces_si_dimensional_algebra() {
        assert!(Dim::FORCE.is_compatible(Dim::MASS.mul(Dim::ACCELERATION)));
        assert!(Dim::ENERGY.is_compatible(Dim::FORCE.mul(Dim::LENGTH)));
        assert!(Dim::POWER.is_compatible(Dim::ENERGY.div(Dim::TIME)));
        assert!(Dim::VOLTAGE.is_compatible(Dim::POWER.div(Dim::CURRENT)));
        assert!(Dim::POWER.is_compatible(
            Dim::CAPACITANCE
                .mul(Dim::VOLTAGE.powi(2))
                .mul(Dim::FREQUENCY)
        ));

        let meters = Quantity::new(10.0, Dim::LENGTH);
        let seconds = Quantity::new(5.0, Dim::TIME);
        assert!(matches!(meters.try_add(seconds), Err(UnitError::Mismatch { .. })));
        assert!(matches!(meters.sqrt(), Err(UnitError::OddRootExponent(_))));
    }

    #[test]
    fn verifies_hardware_and_physics_laws() {
        let f = newtons_second_law(2.0, 9.81);
        assert_eq!(f.dim, Dim::FORCE);
        assert_close(f.value, 19.62, 1e-9);

        let ke = kinetic_energy(4.0, 3.0);
        assert_eq!(ke.dim, Dim::ENERGY);
        assert_close(ke.value, 18.0, 1e-9);

        let v = ohms_law_voltage(2.0, 5.0);
        assert_eq!(v.dim, Dim::VOLTAGE);
        assert_close(v.value, 10.0, 1e-9);

        // CMOS: 10 nF, 1.0 V, 1 GHz -> 10 W.
        let p = cmos_dynamic_power(10e-9, 1.0, 1e9);
        assert_eq!(p.dim, Dim::POWER);
        assert_close(p.value, 10.0, 1e-9);

        // 0.3 m trace / wire -> ~1 ns minimum light latency.
        let lat = speed_of_light_latency_s(0.299_792_458);
        assert!(matches!(lat, Ok(q) if q.dim == Dim::TIME && (q.value - 1e-9).abs() < 1e-18));

        // 15 W * 2.0 K/W = 30 K rise above ambient.
        let dt = thermal_rise_k(15.0, 2.0);
        assert_eq!(dt.dim, Dim::TEMPERATURE);
        assert_close(dt.value, 30.0, 1e-9);
    }
}
