use serde::Serialize;

use crate::hardware::HardwareProfile;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ModelTier {
    B3,
    B8,
    B14,
    B32,
    B70,
}

impl ModelTier {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::B3 => "3B",
            Self::B8 => "8B",
            Self::B14 => "14B",
            Self::B32 => "32B",
            Self::B70 => "70B",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ModelSupport {
    Supported,
    Planned,
}

impl ModelSupport {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Supported => "READY",
            Self::Planned => "PLANNED",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelSpec {
    pub id: &'static str,
    pub display_name: &'static str,
    pub tier: ModelTier,
    pub quant: &'static str,
    pub support: ModelSupport,
    pub min_ram_gb: f64,
    pub approx_disk_gb: f64,
    pub arch: &'static str,
    pub best_for: &'static str,
}

#[must_use]
pub fn default_catalog() -> Vec<ModelSpec> {
    vec![
        ModelSpec {
            id: "llama-3.2-1b-q8",
            display_name: "Llama 3.2 1B Instruct",
            tier: ModelTier::B3,
            quant: "Q8_0",
            support: ModelSupport::Supported,
            min_ram_gb: 2.5,
            approx_disk_gb: 1.3,
            arch: "llama",
            best_for: "Fast everyday chat on laptops",
        },
        ModelSpec {
            id: "llama-3.1-8b-q8",
            display_name: "Llama 3.1 8B Instruct",
            tier: ModelTier::B8,
            quant: "Q8_0",
            support: ModelSupport::Supported,
            min_ram_gb: 10.0,
            approx_disk_gb: 8.0,
            arch: "llama",
            best_for: "High-accuracy local chat & coding",
        },
        ModelSpec {
            id: "llama-3.2-3b-q4",
            display_name: "Llama 3.2 3B Instruct",
            tier: ModelTier::B3,
            quant: "Q4_K_M",
            support: ModelSupport::Supported,
            min_ram_gb: 4.0,
            approx_disk_gb: 2.0,
            arch: "llama",
            best_for: "Low-RAM laptops (Q4_K/Q6_K kernels)",
        },
        ModelSpec {
            id: "qwen2.5-7b-q4",
            display_name: "Qwen 2.5 7B Instruct",
            tier: ModelTier::B8,
            quant: "Q4_K_M",
            support: ModelSupport::Supported,
            min_ram_gb: 8.0,
            approx_disk_gb: 4.7,
            arch: "qwen2",
            best_for: "Strong coding & reasoning (Q4_K_M + bias)",
        },
        ModelSpec {
            id: "qwen2.5-14b-q4",
            display_name: "Qwen 2.5 14B Instruct",
            tier: ModelTier::B14,
            quant: "Q4_K_M",
            support: ModelSupport::Supported,
            min_ram_gb: 16.0,
            approx_disk_gb: 9.0,
            arch: "qwen2",
            best_for: "24-32 GB PCs (strong coding & math)",
        },
        ModelSpec {
            id: "qwen2.5-32b-q4",
            display_name: "Qwen 2.5 32B Instruct",
            tier: ModelTier::B32,
            quant: "Q4_K_M",
            support: ModelSupport::Supported,
            min_ram_gb: 26.0,
            approx_disk_gb: 19.8,
            arch: "qwen2",
            best_for: "32 GB+ PCs (high-accuracy local model)",
        },
        ModelSpec {
            id: "llama-3.3-70b-q4",
            display_name: "Llama 3.3 70B Instruct",
            tier: ModelTier::B70,
            quant: "Q4_K_M",
            support: ModelSupport::Supported,
            min_ram_gb: 52.0,
            approx_disk_gb: 42.5,
            arch: "llama",
            best_for: "64 GB+ PCs (Q4_K/Q6_K kernels)",
        },
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitStatus {
    BestFit,
    Fits,
    TightOrTooBig,
}

impl FitStatus {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::BestFit => "BEST FIT",
            Self::Fits => "FITS",
            Self::TightOrTooBig => "LOW RAM",
        }
    }
}

#[must_use]
pub fn evaluate_fit(hw: &HardwareProfile, spec: &ModelSpec) -> FitStatus {
    if hw.total_ram_gb < spec.min_ram_gb {
        FitStatus::TightOrTooBig
    } else if spec.tier == hw.recommended_tier() {
        FitStatus::BestFit
    } else {
        FitStatus::Fits
    }
}
