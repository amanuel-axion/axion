use axion_core::cs_verify::{static_cs_audit, CsCheckResult};
use std::fs;
use std::process::Command;
use std::time::Duration;

use super::common::{run_with_timeout, tool_available, TempWorkspace};

/// Statically audits `code`, and if `dotnet` SDK is available on `PATH`, builds a minimal
/// `<Nullable>enable</Nullable>` + `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>` project.
pub fn verify_cs_snippet(code: &str, timeout_secs: u64) -> CsCheckResult {
    let static_issues = static_cs_audit(code);
    if !tool_available("dotnet", "--version") {
        return CsCheckResult {
            passed: static_issues.is_empty(),
            used_dotnet: false,
            ran_tests: false,
            static_issues,
            diagnostics: String::new(),
        };
    }

    let timeout = Duration::from_secs(timeout_secs.max(1));
    let ws = match TempWorkspace::new("axion_cs_verify") {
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

    if let Err(e) = fs::write(ws.path().join("Verify.csproj"), csproj) {
        return CsCheckResult {
            passed: false,
            used_dotnet: true,
            ran_tests: false,
            static_issues,
            diagnostics: format!("Failed to write .csproj: {e}"),
        };
    }
    if let Err(e) = fs::write(ws.path().join("Program.cs"), code) {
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
        .current_dir(ws.path())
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
        run.current_dir(ws.path()).arg("run").arg("--no-build");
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
