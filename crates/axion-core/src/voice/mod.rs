//! Offline full-duplex voice DSP pipeline (NLMS AEC, VAD, barge-in, circular buffer).
//!
//! Pure Rust, zero external crates, zero `unsafe`, zero `unwrap`/`expect`.

pub mod aec;
pub mod ring;
pub mod vad;

pub use aec::{erle_db, NlmsAec};
pub use ring::AudioRing;
pub use vad::{DuplexEvent, FullDuplexController, Vad, VadConfig};
