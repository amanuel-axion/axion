use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::asm_verify::{detect_asm_arch, static_asm_audit, AsmArch, AsmCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempAsmWorkspace {
    dir: PathBuf,
}

impl TempAsmWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_asm_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempAsmWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn run_with_timeout(cmd: &mut Command, timeout: Duration) -> Result<(bool, String), String> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return Err(format!("Failed to spawn assembler: {e}")),
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => match child.wait_with_output() {
                Ok(out) => {
                    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
                    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
                    let combined = if stderr.trim().is_empty() { stdout } else { stderr };
                    return Ok((out.status.success(), combined));
                }
                Err(e) => return Err(format!("Failed reading assembler output: {e}")),
            },
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("Timed out after {}s", timeout.as_secs()));
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("Process wait error: {e}"));
            }
        }
    }
}

/// Statically audits `code` and assembles it with `as --64` (`x86_64`) or `aarch64-linux-gnu-as` (ARM64).
pub fn verify_asm_snippet(code: &str, timeout_secs: u64) -> AsmCheckResult {
    let arch = detect_asm_arch(code);
    let static_issues = static_asm_audit(code, arch);
    let timeout = Duration::from_secs(timeout_secs.max(1));

    let ws = match TempAsmWorkspace::new() {
        Ok(w) => w,
        Err(e) => {
            return AsmCheckResult {
                arch,
                passed: false,
                static_issues,
                assembler_stderr: format!("Temp workspace error: {e}"),
            };
        }
    };

    let src_path = ws.dir.join("snippet.s");
    let obj_path = ws.dir.join("snippet.o");
    if let Err(e) = fs::write(&src_path, code) {
        return AsmCheckResult {
            arch,
            passed: false,
            static_issues,
            assembler_stderr: format!("Failed to write assembly: {e}"),
        };
    }

    let mut asm = match arch {
        AsmArch::X86_64 => {
            let mut c = Command::new("as");
            c.arg("--64");
            c
        }
        AsmArch::Arm64 => {
            let mut c = Command::new("aarch64-linux-gnu-as");
            if code.to_ascii_lowercase().contains("sdot")
                || code.to_ascii_lowercase().contains("udot")
            {
                c.arg("-march=armv8.2-a+dotprod");
            }
            c
        }
    };
    asm.arg("-o").arg(&obj_path).arg(&src_path);

    match run_with_timeout(&mut asm, timeout) {
        Ok((ok, stderr)) => AsmCheckResult {
            arch,
            passed: ok && static_issues.is_empty(),
            static_issues,
            assembler_stderr: stderr,
        },
        Err(err_msg) => AsmCheckResult {
            arch,
            passed: false,
            static_issues,
            assembler_stderr: err_msg,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_x86_64_avx2_assembles_cleanly() {
        let code = r"
.text
.globl axion_fma8
axion_fma8:
    vmovups (%rdi), %ymm0
    vmovups (%rsi), %ymm1
    vfmadd231ps %ymm1, %ymm0, %ymm2
    vmovaps %ymm2, %ymm0
    vzeroupper
    ret
";
        let res = verify_asm_snippet(code, 15);
        assert!(res.is_clean(), "expected clean x86_64 AVX2 result, got: {res:?}");
    }

    #[test]
    fn real_arm64_neon_sdot_assembles_cleanly() {
        let code = r"
.text
.globl axion_sdot
axion_sdot:
    sdot v0.4s, v1.16b, v2.16b
    ret
";
        let res = verify_asm_snippet(code, 15);
        assert!(res.is_clean(), "expected clean ARM64 sdot result, got: {res:?}");
    }

    #[test]
    fn all_16_asm_kb_patterns_assemble_with_gnu_as() {
        for pat in axion_core::asm_kb::ASM_PATTERNS {
            let res = verify_asm_snippet(pat.code, 15);
            assert!(
                res.is_clean(),
                "asm_kb pattern `{}` failed real assembler: {res:?}",
                pat.id
            );
        }
    }
}
