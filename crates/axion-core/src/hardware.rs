use std::fs;

use serde::Serialize;

use crate::catalog::ModelTier;

#[derive(Debug, Clone, Serialize)]
pub struct HardwareProfile {
    pub cpu_cores: usize,
    pub total_ram_gb: f64,
    pub available_ram_gb: f64,
}

impl HardwareProfile {
    pub fn detect() -> Self {
        let cpu_cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let (total_ram_gb, available_ram_gb) = read_meminfo_gb().unwrap_or((0.0, 0.0));
        Self {
            cpu_cores,
            total_ram_gb,
            available_ram_gb,
        }
    }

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
    let total_val = total_kb?;
    let total = total_val as f64 / (1024.0 * 1024.0);
    let avail = avail_kb.unwrap_or(total_val) as f64 / (1024.0 * 1024.0);
    Some((total, avail))
}
