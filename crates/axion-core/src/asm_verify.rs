//! Static Assembly ABI/safety auditor (`x86_64` System V + ARM64 AAPCS64).
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

/// Target CPU architecture detected for an assembly snippet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsmArch {
    X86_64,
    Arm64,
}

/// Result of statically auditing and assembling a snippet with GNU `as`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsmCheckResult {
    pub arch: AsmArch,
    pub passed: bool,
    pub static_issues: Vec<String>,
    pub assembler_stderr: String,
}

impl AsmCheckResult {
    /// Returns `true` only if both static ABI audit and real assembler passed.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extract the first fenced assembly code block.
#[must_use]
pub fn extract_asm_block(text: &str) -> Option<String> {
    let mut rest = text;
    while let Some(pos) = rest.find("```") {
        let after = rest.get(pos + 3..)?;
        let nl = after.find('\n')?;
        let tag = after.get(..nl)?.trim().to_ascii_lowercase();
        let lang_end = nl + 1;
        let is_asm = matches!(
            tag.as_str(),
            "asm" | "s" | "gas" | "x86asm" | "x86_64" | "nasm" | "arm64" | "aarch64"
        );
        if is_asm {
            let body = after.get(lang_end..)?;
            if let Some(end) = body.find("```") {
                let code = body.get(..end)?.trim();
                if !code.is_empty() {
                    return Some(code.to_string());
                }
            }
            return None;
        }
        rest = after.get(lang_end..)?;
    }
    None
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = haystack.get(start..).and_then(|s| s.find(needle)) {
        let idx = start + rel;
        let end = idx + needle.len();
        let before_ok = idx == 0
            || haystack
                .get(..idx)
                .and_then(|s| s.chars().next_back())
                .is_some_and(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        let after_ok = end == haystack.len()
            || haystack
                .get(end..)
                .and_then(|s| s.chars().next())
                .is_some_and(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        if before_ok && after_ok {
            return true;
        }
        start = end;
    }
    false
}

fn strip_asm_comments(code: &str) -> String {
    let mut out = String::with_capacity(code.len());
    for line in code.lines() {
        let mut kept = line.split("//").next().unwrap_or(line);
        kept = kept.split(';').next().unwrap_or(kept);
        // Strip '#' comments only when not an ARM64 immediate like '#1' or '#0x10'.
        if let Some(hash_pos) = kept.find('#') {
            let after_hash = kept.get(hash_pos + 1..).and_then(|s| s.chars().next());
            let is_imm = matches!(after_hash, Some('0'..='9' | '-' | '+'));
            if !is_imm {
                kept = kept.get(..hash_pos).unwrap_or(kept);
            }
        }
        out.push_str(kept);
        out.push('\n');
    }
    out
}

/// Detect whether `code` targets `x86_64` or ARM64 (`AArch64`).
#[must_use]
pub fn detect_asm_arch(code: &str) -> AsmArch {
    const ARM_TOKENS: &[&str] = &[
        "fmla", "sdot", "udot", "csel", "ldxr", "stxr", "cntvct_el0", "ldp", "stp", "armv8",
        "aarch64", "arm64", "cbz", "cbnz",
    ];
    let lower = strip_asm_comments(code).to_ascii_lowercase();
    if ARM_TOKENS.iter().any(|t| contains_word(&lower, t)) {
        return AsmArch::Arm64;
    }
    AsmArch::X86_64
}

fn audit_x86_64(lower: &str, issues: &mut Vec<String>) {
    const CALLEE_SAVED: &[&str] = &["rbx", "rbp", "r12", "r13", "r14", "r15"];
    for reg in CALLEE_SAVED {
        if contains_word(lower, reg) {
            let has_push = lower
                .lines()
                .any(|l| l.contains("push") && contains_word(l, reg));
            let has_pop = lower
                .lines()
                .any(|l| l.contains("pop") && contains_word(l, reg));
            if !has_push || !has_pop {
                issues.push(format!(
                    "x86_64 callee-saved register `{reg}` used without matching `push`/`pop` preservation."
                ));
            }
        }
    }
    let last_ymm_line = lower
        .lines()
        .enumerate()
        .filter(|(_, l)| (0..16).any(|i| contains_word(l, &format!("ymm{i}"))))
        .map(|(idx, _)| idx)
        .max();
    if let Some(ymm_idx) = last_ymm_line {
        let has_vzero_after = lower
            .lines()
            .enumerate()
            .any(|(idx, l)| idx > ymm_idx && contains_word(l, "vzeroupper"));
        if !has_vzero_after {
            issues.push(
                "AVX2 `ymm` registers used without `vzeroupper` AFTER the last `ymm` instruction (causes AVX-to-SSE transition penalty).".to_string(),
            );
        }
    }
    if contains_word(lower, "globl") && !contains_word(lower, "ret") && !contains_word(lower, "jmp") {
        issues.push(
            "Global `x86_64` function has no `ret` or tail-`jmp` terminator.".to_string(),
        );
    }
    if contains_word(lower, "call") {
        let pushes = lower
            .lines()
            .filter(|l| l.trim_start().starts_with("push"))
            .count();
        let has_rsp_align = lower.contains("and") && lower.contains("rsp")
            || lower.contains("sub") && lower.contains("rsp");
        if pushes % 2 == 1 && !has_rsp_align {
            issues.push(
                "Possible 16-byte stack misalignment before `call`: odd number of `push` instructions without `sub`/`and` adjustment on `%rsp`.".to_string(),
            );
        }
    }
}

fn audit_arm64(lower: &str, issues: &mut Vec<String>) {
    let uses_callee_saved = (19..=29).any(|i| contains_word(lower, &format!("x{i}")));
    if uses_callee_saved {
        let has_save = contains_word(lower, "stp") || contains_word(lower, "str");
        let has_restore = contains_word(lower, "ldp") || contains_word(lower, "ldr");
        if !has_save || !has_restore {
            issues.push(
                "ARM64 callee-saved register (`x19`–`x29`) used without `stp`/`ldp` save and restore.".to_string(),
            );
        }
    }
    if contains_word(lower, "globl") && !contains_word(lower, "ret") && !contains_word(lower, "b") {
        issues.push(
            "Global ARM64 function has no `ret` terminator.".to_string(),
        );
    }
}

/// Statically audit assembly code for ABI callee-saved registers, stack alignment,
/// AVX2 `vzeroupper`, and hardcoded secrets.
#[must_use]
pub fn static_asm_audit(code: &str, arch: AsmArch) -> Vec<String> {
    let mut issues = Vec::new();
    let lower = strip_asm_comments(code).to_ascii_lowercase();
    match arch {
        AsmArch::X86_64 => audit_x86_64(&lower, &mut issues),
        AsmArch::Arm64 => audit_arm64(&lower, &mut issues),
    }
    if crate::systems::contains_secret_pattern(code) {
        issues.push("Possible hardcoded secret/token detected in assembly snippet.".to_string());
    }
    issues
}

/// Format static audit and GNU assembler diagnostics for repair prompts.
#[must_use]
pub fn format_asm_feedback(result: &AsmCheckResult) -> String {
    let arch_name = match result.arch {
        AsmArch::X86_64 => "x86_64",
        AsmArch::Arm64 => "arm64",
    };
    if result.is_clean() {
        return format!("[asm-verify: PASS ({arch_name})]");
    }
    let mut out = format!("[asm-verify: FAIL ({arch_name})]");
    if !result.static_issues.is_empty() {
        out.push_str("\nStatic ABI/safety violations:");
        for issue in &result.static_issues {
            out.push_str("\n- ");
            out.push_str(issue);
        }
    }
    let stderr = result.assembler_stderr.trim();
    if !stderr.is_empty() {
        out.push_str("\nAssembler diagnostics:\n");
        let clipped: String = stderr.chars().take(1800).collect();
        out.push_str(&clipped);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_x86_and_arm64_and_extracts_fence() {
        let x86 = "```asm\n.globl f\nf:\n    ret\n```";
        assert!(extract_asm_block(x86).is_some());
        assert_eq!(detect_asm_arch("vfmadd231ps %ymm0, %ymm1, %ymm2\nvzeroupper\nret"), AsmArch::X86_64);
        assert_eq!(detect_asm_arch("fmla v0.4s, v1.4s, v2.4s\nret"), AsmArch::Arm64);
    }

    #[test]
    fn catches_missing_push_pop_and_vzeroupper() {
        let bad = "f:\n    mov %rdi, %rbx\n    vaddps %ymm0, %ymm1, %ymm0\n    ret\n";
        let issues = static_asm_audit(bad, AsmArch::X86_64);
        assert!(issues.iter().any(|i| i.contains("`rbx`")));
        assert!(issues.iter().any(|i| i.contains("vzeroupper")));
    }

    #[test]
    fn clean_avx2_passes_static_audit() {
        let good = "f:\n    vfmadd231ps %ymm1, %ymm2, %ymm0\n    vzeroupper\n    ret\n";
        assert_eq!(static_asm_audit(good, AsmArch::X86_64), Vec::<String>::new());
    }
}
