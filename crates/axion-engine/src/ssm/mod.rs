//! State Space Model (SSM) runtimes for `O(1)` memory sequence inference.

pub mod mamba2;

pub use mamba2::{Mamba2Config, Mamba2State};
