use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::cs_verify::{static_cs_audit, CsCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempCsWorkspace {
    dir: PathBuf,
}

impl TempCsWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_cs_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempCsWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn run_with_timeout(cmd: &mut Command, timeout: Duration) -> Result<(bool, String), String> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return Err(format!("Failed to spawn process: {e}")),
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => match child.wait_with_output() {
                Ok(out) => {
                    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
                    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
                    let combined = if stderr.trim().is_empty() {
                        stdout
                    } else {
                        stderr
                    };
                    return Ok((out.status.success(), combined));
                }
                Err(e) => return Err(format!("Failed reading process output: {e}")),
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

fn dotnet_available() -> bool {
    Command::new("dotnet")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Statically audits `code`, and if `dotnet` SDK is available on `PATH`, builds a minimal
/// `<Nullable>enable</Nullable>` + `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>` project.
pub fn verify_cs_snippet(code: &str, timeout_secs: u64) -> CsCheckResult {
    let static_issues = static_cs_audit(code);
    if !dotnet_available() {
        return CsCheckResult {
            passed: static_issues.is_empty(),
            used_dotnet: false,
            ran_tests: false,
            static_issues,
            diagnostics: String::new(),
        };
    }

    let timeout = Duration::from_secs(timeout_secs.max(1));
    let ws = match TempCsWorkspace::new() {
        Ok(w) => w,
        Err(e) => {
            return CsCheckResult {
                passed: false,
                used_dotnet: true,
                ran_tests: false,
                static_issues,
                diagnostics: format!("Temp workspace error: {e}"),
            };
        }
    };

    let has_main = code.contains("static void Main(") || code.contains("static async Task Main(");
    let output_type = if has_main { "Exe" } else { "Library" };
    let csproj = format!(
        r#"<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>{output_type}</OutputType>
    <TargetFramework>net8.0</TargetFramework>
    <Nullable>enable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
    <TreatWarningsAsErrors>true</TreatWarningsAsErrors>
    <AllowUnsafeBlocks>true</AllowUnsafeBlocks>
  </PropertyGroup>
</Project>
"#
    );

    if let Err(e) = fs::write(ws.dir.join("Verify.csproj"), csproj) {
        return CsCheckResult {
            passed: false,
            used_dotnet: true,
            ran_tests: false,
            static_issues,
            diagnostics: format!("Failed to write .csproj: {e}"),
        };
    }
    if let Err(e) = fs::write(ws.dir.join("Program.cs"), code) {
        return CsCheckResult {
            passed: false,
            used_dotnet: true,
            ran_tests: false,
            static_issues,
            diagnostics: format!("Failed to write Program.cs: {e}"),
        };
    }

    let mut build = Command::new("dotnet");
    build
        .current_dir(&ws.dir)
        .arg("build")
        .arg("-nologo")
        .arg("-v")
        .arg("q");
    match run_with_timeout(&mut build, timeout) {
        Ok((true, _)) => {}
        Ok((false, out)) => {
            return CsCheckResult {
                passed: false,
                used_dotnet: true,
                ran_tests: false,
                static_issues,
                diagnostics: out,
            };
        }
        Err(err_msg) => {
            return CsCheckResult {
                passed: false,
                used_dotnet: true,
                ran_tests: false,
                static_issues,
                diagnostics: err_msg,
            };
        }
    }

    let has_tests = has_main && (code.contains("Debug.Assert(") || code.contains("Trace.Assert("));
    if has_tests && static_issues.is_empty() {
        let mut run = Command::new("dotnet");
        run.current_dir(&ws.dir).arg("run").arg("--no-build");
        match run_with_timeout(&mut run, timeout) {
            Ok((true, _)) => {
                return CsCheckResult {
                    passed: true,
                    used_dotnet: true,
                    ran_tests: true,
                    static_issues,
                    diagnostics: String::new(),
                };
            }
            Ok((false, out)) => {
                return CsCheckResult {
                    passed: false,
                    used_dotnet: true,
                    ran_tests: true,
                    static_issues,
                    diagnostics: out,
                };
            }
            Err(err_msg) => {
                return CsCheckResult {
                    passed: false,
                    used_dotnet: true,
                    ran_tests: true,
                    static_issues,
                    diagnostics: err_msg,
                };
            }
        }
    }

    CsCheckResult {
        passed: static_issues.is_empty(),
        used_dotnet: true,
        ran_tests: false,
        static_issues,
        diagnostics: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_cs_snippet_passes_static_or_dotnet() {
        let code = "public readonly record struct Point(int X, int Y);\n";
        let res = verify_cs_snippet(code, 30);
        assert!(res.is_clean(), "expected clean C# result, got: {res:?}");
    }

    #[test]
    fn task_result_fails_verification() {
        let bad = "class T { int F(Task<int> t) => t.Result; }\n";
        assert!(!verify_cs_snippet(bad, 30).is_clean());
    }
}
