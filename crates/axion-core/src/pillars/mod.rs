//! Domain pillars 1–4: Math, Physics, Architecture/Binary, and Systems.

pub mod math {
    pub mod calculus_prob;
    pub mod linalg;
    pub mod math_verify;
}

pub mod physics {
    pub mod physics_sim;
    pub mod units;
}

pub mod systems {
    pub mod arch;
    pub mod binary;
    #[allow(clippy::module_inception)]
    pub mod systems;
}

pub use math::{calculus_prob, linalg, math_verify};
pub use physics::{physics_sim, units};
pub use systems::{arch, binary, systems as sys_ops};
