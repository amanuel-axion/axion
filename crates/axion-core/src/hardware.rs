use serde::Serialize;

use crate::catalog::ModelTier;

#[derive(Debug, Clone, Serialize)]
pub struct HardwareProfile {
    pub cpu_cores: usize,
    pub total_ram_gb: f64,
    pub available_ram_gb: f64,
}

impl HardwareProfile {
    #[must_use]
    pub fn detect() -> Self {
        let cpu_cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let (total_ram_gb, available_ram_gb) = read_system_ram_gb().unwrap_or((0.0, 0.0));
        Self {
            cpu_cores,
            total_ram_gb,
            available_ram_gb,
        }
    }

    #[must_use]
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

    #[must_use]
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

#[cfg(any(target_os = "windows", target_os = "linux"))]
#[allow(clippy::cast_precision_loss)]
fn kb_to_gb(kb: u64) -> f64 {
    kb as f64 / (1024.0 * 1024.0)
}

#[cfg(target_os = "windows")]
fn read_system_ram_gb() -> Option<(f64, f64)> {
    let out = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "$os = Get-CimInstance Win32_OperatingSystem; Write-Output \"$($os.TotalVisibleMemorySize) $($os.FreePhysicalMemory)\"",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let mut parts = text.split_whitespace();
    let total_kb = parts.next()?.parse::<u64>().ok()?;
    let avail_kb = parts.next()?.parse::<u64>().ok().unwrap_or(total_kb);
    Some((kb_to_gb(total_kb), kb_to_gb(avail_kb)))
}

#[cfg(target_os = "macos")]
#[allow(clippy::cast_precision_loss)]
fn read_system_ram_gb() -> Option<(f64, f64)> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let bytes = String::from_utf8(out.stdout)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()?;
    let total_gb = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    Some((total_gb, total_gb))
}

#[cfg(target_os = "linux")]
fn read_system_ram_gb() -> Option<(f64, f64)> {
    let content = std::fs::read_to_string("/proc/meminfo").ok()?;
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
    let avail_val = avail_kb.unwrap_or(total_val);
    Some((kb_to_gb(total_val), kb_to_gb(avail_val)))
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
fn read_system_ram_gb() -> Option<(f64, f64)> {
    None
}
