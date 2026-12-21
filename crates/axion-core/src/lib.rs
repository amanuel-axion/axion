use std::fs;

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct HardwareProfile {
    pub cpu_cores: usize,
    pub total_ram_gb: f64,
    pub available_ram_gb: f64,
}

impl HardwareProfile {
    pub fn detect() -> Self {
        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let (total_ram_gb, available_ram_gb) = read_meminfo_gb().unwrap_or((0.0, 0.0));
        Self {
            cpu_cores,
            total_ram_gb,
            available_ram_gb,
        }
    }

    /// Returns the highest tier that runs comfortably on this machine right now.
    pub fn recommended_tier(&self) -> ModelTier {
        if self.total_ram_gb >= 52.0 {
            ModelTier::B70
        } else if self.total_ram_gb >= 26.0 {
            ModelTier::B32
        } else if self.total_ram_gb >= 18.0 {
            ModelTier::B14
        } else if self.total_ram_gb >= 10.0 {
            ModelTier::B8
        } else {
            ModelTier::B3
        }
    }

    /// Suggests a safe default KV-cache context window for this machine's RAM.
    pub fn recommended_context(&self) -> usize {
        if self.total_ram_gb >= 48.0 {
            4096
        } else if self.total_ram_gb >= 24.0 {
            2048
        } else if self.total_ram_gb >= 12.0 {
            1024
        } else {
            512
        }
    }
}

fn read_meminfo_gb() -> Option<(f64, f64)> {
    let content = fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next()?.parse::<u64>().ok();
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    let total = total_kb? as f64 / (1024.0 * 1024.0);
    let avail = avail_kb.unwrap_or(total_kb?) as f64 / (1024.0 * 1024.0);
    Some((total, avail))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ModelTier {
    B3,
    B8,
    B14,
    B32,
    B70,
}

impl ModelTier {
    pub fn label(&self) -> &'static str {
        match self {
            ModelTier::B3 => "3B",
            ModelTier::B8 => "8B",
            ModelTier::B14 => "14B",
            ModelTier::B32 => "32B",
            ModelTier::B70 => "70B",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelSpec {
    pub id: &'static str,
    pub display_name: &'static str,
    pub tier: ModelTier,
    pub quant: &'static str,
    pub min_ram_gb: f64,
    pub approx_disk_gb: f64,
    pub arch: &'static str,
    pub best_for: &'static str,
}

/// Adaptive model catalog spanning 8 GB laptops up to 64 GB workstations.
pub fn default_catalog() -> Vec<ModelSpec> {
    vec![
        ModelSpec {
            id: "llama-3.2-3b-q4",
            display_name: "Llama 3.2 3B Instruct",
            tier: ModelTier::B3,
            quant: "Q4_K_M",
            min_ram_gb: 4.0,
            approx_disk_gb: 2.0,
            arch: "llama",
            best_for: "Fast everyday chat on laptops",
        },
        ModelSpec {
            id: "qwen2.5-3b-q4",
            display_name: "Qwen 2.5 3B Instruct",
            tier: ModelTier::B3,
            quant: "Q4_K_M",
            min_ram_gb: 4.0,
            approx_disk_gb: 2.0,
            arch: "qwen2",
            best_for: "Compact coding & multilingual",
        },
        ModelSpec {
            id: "llama-3.1-8b-q8",
            display_name: "Llama 3.1 8B Instruct",
            tier: ModelTier::B8,
            quant: "Q8_0",
            min_ram_gb: 10.0,
            approx_disk_gb: 8.0,
            arch: "llama",
            best_for: "Runs today in Axion v0.1 (Q8_0)",
        },
        ModelSpec {
            id: "qwen2.5-7b-q4",
            display_name: "Qwen 2.5 7B Instruct",
            tier: ModelTier::B8,
            quant: "Q4_K_M",
            min_ram_gb: 8.0,
            approx_disk_gb: 4.7,
            arch: "qwen2",
            best_for: "Strong coding & structured answers",
        },
        ModelSpec {
            id: "qwen2.5-14b-q4",
            display_name: "Qwen 2.5 14B Instruct",
            tier: ModelTier::B14,
            quant: "Q4_K_M",
            min_ram_gb: 16.0,
            approx_disk_gb: 9.0,
            arch: "qwen2",
            best_for: "Balanced reasoning for 24-32 GB PCs",
        },
        ModelSpec {
            id: "qwen2.5-32b-q4",
            display_name: "Qwen 2.5 32B Instruct",
            tier: ModelTier::B32,
            quant: "Q4_K_M",
            min_ram_gb: 26.0,
            approx_disk_gb: 19.8,
            arch: "qwen2",
            best_for: "High-accuracy local work on 32 GB+ PCs",
        },
        ModelSpec {
            id: "llama-3.3-70b-q4",
            display_name: "Llama 3.3 70B Instruct",
            tier: ModelTier::B70,
            quant: "Q4_K_M",
            min_ram_gb: 52.0,
            approx_disk_gb: 42.5,
            arch: "llama",
            best_for: "Flagship local quality on 64 GB+ PCs",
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
    pub fn label(&self) -> &'static str {
        match self {
            FitStatus::BestFit => "BEST FIT",
            FitStatus::Fits => "FITS",
            FitStatus::TightOrTooBig => "LOW RAM",
        }
    }
}

pub fn evaluate_fit(hw: &HardwareProfile, spec: &ModelSpec) -> FitStatus {
    if hw.total_ram_gb < spec.min_ram_gb {
        FitStatus::TightOrTooBig
    } else if spec.tier == hw.recommended_tier() {
        FitStatus::BestFit
    } else {
        FitStatus::Fits
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ChatTemplate {
    Llama3,
    ChatMl,
    Generic,
}

impl ChatTemplate {
    pub fn detect(arch: &str, name: Option<&str>, embedded_template: Option<&str>) -> Self {
        if let Some(tpl) = embedded_template {
            if tpl.contains("<|start_header_id|>") {
                return ChatTemplate::Llama3;
            }
            if tpl.contains("<|im_start|>") {
                return ChatTemplate::ChatMl;
            }
        }
        if let Some(n) = name {
            let nl = n.to_ascii_lowercase();
            if nl.contains("smollm") || nl.contains("qwen") {
                return ChatTemplate::ChatMl;
            }
        }
        Self::detect_from_arch(arch)
    }

    pub fn detect_from_arch(arch: &str) -> Self {
        let lower = arch.to_ascii_lowercase();
        if lower.contains("llama") {
            ChatTemplate::Llama3
        } else if lower.contains("qwen") {
            ChatTemplate::ChatMl
        } else {
            ChatTemplate::Generic
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            ChatTemplate::Llama3 => "llama3",
            ChatTemplate::ChatMl => "chatml",
            ChatTemplate::Generic => "generic",
        }
    }

    pub fn format_single_turn(&self, system: &str, user: &str) -> String {
        match self {
            ChatTemplate::Llama3 => format!(
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n\
                 {system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n\
                 {user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            ),
            ChatTemplate::ChatMl => format!(
                "<|im_start|>system\n{system}<|im_end|>\n\
                 <|im_start|>user\n{user}<|im_end|>\n\
                 <|im_start|>assistant\n"
            ),
            ChatTemplate::Generic => format!("System: {system}\n\nUser: {user}\n\nAssistant: "),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hw(ram: f64) -> HardwareProfile {
        HardwareProfile {
            cpu_cores: 12,
            total_ram_gb: ram,
            available_ram_gb: ram * 0.85,
        }
    }

    #[test]
    fn recommends_correct_tier_from_ram() {
        assert_eq!(hw(8.0).recommended_tier(), ModelTier::B3);
        assert_eq!(hw(12.7).recommended_tier(), ModelTier::B8);
        assert_eq!(hw(20.0).recommended_tier(), ModelTier::B14);
        assert_eq!(hw(32.0).recommended_tier(), ModelTier::B32);
        assert_eq!(hw(64.0).recommended_tier(), ModelTier::B70);
        assert_eq!(hw(64.0).recommended_context(), 4096);
    }

    #[test]
    fn formats_llama3_and_chatml_templates() {
        let l3 = ChatTemplate::detect_from_arch("llama").format_single_turn("Be concise.", "Hi");
        assert!(l3.contains("<|start_header_id|>user<|end_header_id|>"));
        assert!(l3.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

        let qwen = ChatTemplate::detect_from_arch("qwen2").format_single_turn("Be concise.", "Hi");
        assert!(qwen.contains("<|im_start|>user\nHi<|im_end|>"));
        assert!(qwen.ends_with("<|im_start|>assistant\n"));
    }
}
