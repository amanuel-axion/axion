//! Verified Bash/Shell and PowerShell pattern library covering strict error modes,
//! trap cleanup, atomic file replacement, safe traversal, and OS inspection.

use crate::sh_verify::ShellKind;

/// Single verified Bash or PowerShell pattern card.
#[derive(Debug, Clone, Copy)]
pub struct ShPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub kind: ShellKind,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// 18 senior Bash & PowerShell patterns audited by `static_sh_audit` (Bash also verified by `bash -n`).
pub const SH_PATTERNS: &[ShPattern] = &[
    // --- Bash Safety, Traps & Atomic Ops (6) ---
    ShPattern {
        id: "trap_cleanup_tempdir",
        title: "Automatic temp directory cleanup using trap EXIT",
        kind: ShellKind::Bash,
        keywords: &["trap", "cleanup", "mktemp", "exit", "temp", "bash", "shell"],
        code: r#"#!/usr/bin/env bash
set -euo pipefail
tmpdir="$(mktemp -d)"
cleanup() {
    rm -rf "${tmpdir}"
}
trap cleanup EXIT
printf 'work\n' > "${tmpdir}/data.txt"
cat "${tmpdir}/data.txt""#,
    },
    ShPattern {
        id: "flock_singleton_lock",
        title: "Prevent overlapping script runs using flock lockfile guard",
        kind: ShellKind::Bash,
        keywords: &["flock", "lock", "lockfile", "singleton", "concurrent", "cron", "bash"],
        code: r#"#!/usr/bin/env bash
set -euo pipefail
lock_file="${TMPDIR:-/tmp}/axion_job.lock"
exec 9>"${lock_file}"
flock -n 9 || { printf 'Already running\n' >&2; exit 0; }
printf 'Lock acquired; running job\n'"#,
    },
    ShPattern {
        id: "atomic_file_replace",
        title: "Crash-safe atomic file replacement using mktemp and mv -f",
        kind: ShellKind::Bash,
        keywords: &["atomic", "mv", "mktemp", "replace", "write", "safe", "bash"],
        code: r#"#!/usr/bin/env bash
set -euo pipefail
target="${1:?usage: script.sh <target>}"
tmp="$(mktemp "${target}.XXXXXX")"
trap 'rm -f "${tmp}"' EXIT
printf 'atomic-content\n' > "${tmp}"
mv -f "${tmp}" "${target}""#,
    },
    ShPattern {
        id: "safe_find_print0_loop",
        title: "Space-safe recursive file traversal with find -print0 and read -d ''",
        kind: ShellKind::Bash,
        keywords: &["find", "print0", "space", "traversal", "while", "read", "bash"],
        code: r#"#!/usr/bin/env bash
set -euo pipefail
root="${1:-.}"
while IFS= read -r -d '' file; do
    printf '%s\n' "${file}"
done < <(find "${root}" -type f -print0)"#,
    },
    ShPattern {
        id: "safe_rm_guarded_var",
        title: "Guarded non-empty quoted rm -rf preventing accidental root deletion",
        kind: ShellKind::Bash,
        keywords: &["rm", "quote", "safe", "delete", "guard", "dir", "bash"],
        code: r#"#!/usr/bin/env bash
set -euo pipefail
target_dir="${1:?missing target dir}"
case "${target_dir}" in
    /|/*/*|*..*|"") printf 'Refusing unsafe path\n' >&2; exit 1 ;;
esac
rm -rf -- "${target_dir}""#,
    },
    ShPattern {
        id: "checksum_verify_download",
        title: "Safe artifact download with SHA-256 verification (never curl | sh)",
        kind: ShellKind::Bash,
        keywords: &["curl", "download", "sha256", "checksum", "verify", "security", "bash"],
        code: r#"#!/usr/bin/env bash
set -euo pipefail
url="${1:?missing url}"
expected_sha="${2:?missing sha256}"
out="$(mktemp)"
trap 'rm -f "${out}"' EXIT
curl -fsSL --proto '=https' --tlsv1.2 "${url}" -o "${out}"
printf '%s  %s\n' "${expected_sha}" "${out}" | sha256sum -c -"#,
    },
    // --- Bash OS Inspection & Automation (6) ---
    ShPattern {
        id: "inspect_top_processes",
        title: "Inspect top CPU/memory processes cleanly with ps",
        kind: ShellKind::Bash,
        keywords: &["ps", "process", "cpu", "memory", "inspect", "monitor", "bash"],
        code: r"#!/usr/bin/env bash
set -euo pipefail
ps -eo pid,comm,%cpu,%mem --sort=-%cpu | head -n 11",
    },
    ShPattern {
        id: "inspect_listening_ports",
        title: "List listening TCP/UDP sockets with ss",
        kind: ShellKind::Bash,
        keywords: &["ss", "port", "network", "listen", "socket", "lsof", "bash"],
        code: r"#!/usr/bin/env bash
set -euo pipefail
ss -tulnp",
    },
    ShPattern {
        id: "inspect_disk_usage",
        title: "Check mounted filesystem disk usage with df",
        kind: ShellKind::Bash,
        keywords: &["df", "disk", "storage", "space", "filesystem", "bash"],
        code: r"#!/usr/bin/env bash
set -euo pipefail
df -h --exclude-type=tmpfs --exclude-type=devtmpfs",
    },
    ShPattern {
        id: "safe_arg_parse_getopts",
        title: "Strict CLI flag parsing using Bash getopts",
        kind: ShellKind::Bash,
        keywords: &["getopts", "flags", "args", "cli", "parse", "bash"],
        code: r#"#!/usr/bin/env bash
set -euo pipefail
verbose=0
name="world"
while getopts ":vn:" opt; do
    case "${opt}" in
        v) verbose=1 ;;
        n) name="${OPTARG}" ;;
        *) printf 'Invalid option\n' >&2; exit 2 ;;
    esac
done
printf 'hello %s (verbose=%d)\n' "${name}" "${verbose}""#,
    },
    ShPattern {
        id: "readonly_constants_env",
        title: "Immutable script configuration with readonly and default env vars",
        kind: ShellKind::Bash,
        keywords: &["readonly", "env", "config", "default", "strict", "bash"],
        code: r#"#!/usr/bin/env bash
set -euo pipefail
readonly APP_NAME="${APP_NAME:-axion}"
readonly LOG_DIR="${LOG_DIR:-/tmp/axion-logs}"
mkdir -p -- "${LOG_DIR}"
printf '%s ready (%s)\n' "${APP_NAME}" "${LOG_DIR}""#,
    },
    ShPattern {
        id: "retry_with_backoff",
        title: "Bounded command retry loop with exponential sleep backoff",
        kind: ShellKind::Bash,
        keywords: &["retry", "backoff", "loop", "resilient", "bash"],
        code: r#"#!/usr/bin/env bash
set -euo pipefail
max_attempts=4
delay=1
for ((attempt = 1; attempt <= max_attempts; attempt++)); do
    if "$@"; then
        exit 0
    fi
    if ((attempt == max_attempts)); then
        exit 1
    fi
    sleep "${delay}"
    delay=$((delay * 2))
done"#,
    },
    // --- PowerShell Strict Automation & OS Control (6) ---
    ShPattern {
        id: "ps_strict_top_processes",
        title: "PowerShell strict mode listing top CPU processes",
        kind: ShellKind::PowerShell,
        keywords: &["powershell", "pwsh", "process", "get-process", "cpu", "windows"],
        code: r"$ErrorActionPreference = 'Stop'
Get-Process | Sort-Object -Property CPU -Descending | Select-Object -First 10 Name, Id, CPU, WorkingSet64",
    },
    ShPattern {
        id: "ps_disk_free_space",
        title: "PowerShell disk free-space inspection via Get-CimInstance",
        kind: ShellKind::PowerShell,
        keywords: &["powershell", "disk", "cim", "get-ciminstance", "space", "storage"],
        code: r"$ErrorActionPreference = 'Stop'
Get-CimInstance -ClassName Win32_LogicalDisk -Filter 'DriveType = 3' |
    Select-Object DeviceID, @{Name='FreeGB';Expression={[math]::Round($_.FreeSpace / 1GB, 2)}}, @{Name='SizeGB';Expression={[math]::Round($_.Size / 1GB, 2)}}",
    },
    ShPattern {
        id: "ps_network_listening",
        title: "PowerShell listening TCP port audit via Get-NetTCPConnection",
        kind: ShellKind::PowerShell,
        keywords: &["powershell", "network", "port", "tcp", "listen"],
        code: r"$ErrorActionPreference = 'Stop'
Get-NetTCPConnection -State Listen | Select-Object LocalAddress, LocalPort, OwningProcess | Sort-Object LocalPort",
    },
    ShPattern {
        id: "ps_atomic_file_write",
        title: "PowerShell atomic UTF-8 file write via temp file and Move-Item",
        kind: ShellKind::PowerShell,
        keywords: &["powershell", "atomic", "file", "write", "move-item", "safe"],
        code: r"$ErrorActionPreference = 'Stop'
param([Parameter(Mandatory)][string]$Path, [Parameter(Mandatory)][string]$Content)$tmp = [System.IO.Path]::GetTempFileName()
try {
    Set-Content -LiteralPath $tmp -Value$Content -Encoding utf8NoBOM
    Move-Item -LiteralPath $tmp -Destination$Path -Force
} finally {
    if (Test-Path -LiteralPath $tmp) {
        Remove-Item -LiteralPath $tmp -Force
    }
}",
    },
    ShPattern {
        id: "ps_cim_cpu_memory",
        title: "PowerShell CPU and RAM telemetry query via Get-CimInstance",
        kind: ShellKind::PowerShell,
        keywords: &["powershell", "cpu", "ram", "memory", "telemetry", "get-ciminstance"],
        code: r"$ErrorActionPreference = 'Stop'
$os = Get-CimInstance -ClassName Win32_OperatingSystem$cpu = Get-CimInstance -ClassName Win32_Processor | Select-Object -First 1 Name, NumberOfCores, LoadPercentage
[PSCustomObject]@{
    CpuName = $cpu.Name
    Cores = $cpu.NumberOfCores
    LoadPct = $cpu.LoadPercentage
    FreeMemMB = [math]::Round($os.FreePhysicalMemory / 1024, 0)
}",
    },
    ShPattern {
        id: "ps_safe_service_check",
        title: "PowerShell read-only service status inspection without Invoke-Expression",
        kind: ShellKind::PowerShell,
        keywords: &["powershell", "service", "status", "get-service", "windows"],
        code: r"$ErrorActionPreference = 'Stop'
param([Parameter(Mandatory)][string]$ServiceName)
Get-Service -Name $ServiceName | Select-Object Name, Status, StartType",
    },
];

/// Returns true when `prompt` asks for Bash, shell, or PowerShell scripts.
#[must_use]
pub fn is_sh_prompt(prompt: &str) -> bool {
    let lower = prompt.to_ascii_lowercase();
    lower.contains("bash")
        || lower.contains("powershell")
        || lower.contains("pwsh")
        || lower.contains("shell script")
        || lower.contains("shellcheck")
        || lower.contains("flock")
        || lower.contains("set -euo pipefail")
        || lower.contains("get-ciminstance")
        || lower.contains("get-process")
}

/// Retrieves up to `limit` most relevant Bash or PowerShell patterns for `prompt`.
#[must_use]
pub fn retrieve_sh_patterns(prompt: &str, limit: usize) -> Vec<&'static ShPattern> {
    if limit == 0 {
        return Vec::new();
    }
    let lower = prompt.to_ascii_lowercase();
    let wants_ps = lower.contains("powershell") || lower.contains("pwsh") || lower.contains("windows");
    let mut scored: Vec<(usize, &'static ShPattern)> = SH_PATTERNS
        .iter()
        .filter_map(|p| {
            let mut score = 0usize;
            for kw in p.keywords {
                if lower.contains(kw) {
                    score += if kw.len() >= 6 { 3 } else { 2 };
                }
            }
            if lower.contains(p.id) {
                score += 6;
            }
            if wants_ps && p.kind == ShellKind::PowerShell {
                score += 2;
            }
            (score > 0).then_some((score, p))
        })
        .collect();
    scored.sort_by_key(|a| std::cmp::Reverse(a.0));
    scored.into_iter().take(limit).map(|(_, p)| p).collect()
}

/// Formats retrieved Bash/PowerShell patterns as a compact prompt context block.
#[must_use]
pub fn format_sh_context(patterns: &[&ShPattern]) -> String {
    if patterns.is_empty() {
        return String::new();
    }
    let mut out = String::from("Reference Bash/PowerShell patterns (strict error mode, quoted vars, zero curl|sh):\n");
    for p in patterns {
        let fence = match p.kind {
            ShellKind::Bash => "bash",
            ShellKind::PowerShell => "powershell",
        };
        out.push_str("\n### ");
        out.push_str(p.title);
        out.push_str("\n```");
        out.push_str(fence);
        out.push('\n');
        out.push_str(p.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sh_verify::static_sh_audit;

    #[test]
    fn all_sh_library_patterns_pass_static_audit() {
        assert_eq!(SH_PATTERNS.len(), 18);
        for p in SH_PATTERNS {
            let issues = static_sh_audit(p.kind, p.code);
            assert!(
                issues.is_empty(),
                "Shell KB pattern `{}` failed static_sh_audit: {issues:?}",
                p.id
            );
        }
    }

    #[test]
    fn retrieves_bash_and_powershell_patterns() {
        let bash_hits = retrieve_sh_patterns("Write a bash script with flock lockfile", 2);
        assert!(bash_hits.iter().any(|p| p.id == "flock_singleton_lock"));

        let ps_hits = retrieve_sh_patterns("Write PowerShell Get-CimInstance disk free space", 2);
        assert!(ps_hits.iter().any(|p| p.id == "ps_disk_free_space"));
    }
}
