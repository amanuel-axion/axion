//! Static Modern C++20 safety auditor and compiler/sanitizer feedback formatter.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

/// Result of statically auditing, compiling, and optionally ASan+UBSan-running a C++20 snippet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CppCheckResult {
    pub passed: bool,
    pub ran_binary: bool,
    pub static_issues: Vec<String>,
    pub compiler_stderr: String,
}

impl CppCheckResult {
    /// Returns `true` only if both static audit and compiler/sanitizer checks passed.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extract the first fenced C++ block (```` ```cpp ````, ```` ```c++ ````, ```` ```cc ````, ```` ```cxx ````).
#[must_use]
pub fn extract_cpp_block(text: &str) -> Option<String> {
    let mut rest = text;
    while let Some(pos) = rest.find("```") {
        let after = rest.get(pos + 3..)?;
        let nl = after.find('\n')?;
        let tag = after.get(..nl)?.trim().to_ascii_lowercase();
        let lang_end = nl + 1;
        let is_cpp = matches!(tag.as_str(), "cpp" | "c++" | "cc" | "cxx" | "cpp20" | "cpp23");
        if is_cpp {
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

fn contains_call(code: &str, name: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = code.get(start..).and_then(|s| s.find(name)) {
        let idx = start + rel;
        let prev_ok = idx == 0
            || code
                .get(..idx)
                .and_then(|s| s.chars().next_back())
                .is_some_and(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        if prev_ok {
            return true;
        }
        start = idx + name.len();
    }
    false
}

fn contains_raw_keyword_usage(code: &str, kw: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = code.get(start..).and_then(|s| s.find(kw)) {
        let idx = start + rel;
        let end = idx + kw.len();
        let prev_ok = idx == 0
            || code
                .get(..idx)
                .and_then(|s| s.chars().next_back())
                .is_some_and(|c| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'));
        let next_char = code.get(end..).and_then(|s| s.chars().next());
        let next_ok = matches!(next_char, Some(' ' | '\t' | '[' | '('));
        if prev_ok && next_ok {
            return true;
        }
        start = end;
    }
    false
}

/// Statically audit C++20 code for banned legacy C APIs, raw `new`/`delete`,
/// `using namespace std;`, and hardcoded secrets.
///
/// Old-style casts (`-Wold-style-cast`) and non-virtual base destructors
/// (`-Wnon-virtual-dtor`) are enforced directly by `g++` in the compiler loop.
#[must_use]
pub fn static_cpp_audit(code: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let banned_c = [
        ("gets(", "Banned legacy C `gets(`; use `std::getline`."),
        ("strcpy(", "Banned legacy C `strcpy(`; use `std::string` or `std::string_view`."),
        ("strcat(", "Banned legacy C `strcat(`; use `std::string::append`."),
        ("sprintf(", "Banned legacy C `sprintf(`; use `std::snprintf` or `std::string`."),
        ("vsprintf(", "Banned legacy C `vsprintf(`; use `std::vsnprintf`."),
        ("malloc(", "Banned legacy C `malloc(` in C++20; use `std::vector` or `std::make_unique`."),
        ("calloc(", "Banned legacy C `calloc(` in C++20; use `std::vector` or `std::make_unique`."),
        ("realloc(", "Banned legacy C `realloc(` in C++20; use `std::vector`."),
        ("free(", "Banned legacy C `free(` in C++20; use RAII (`std::unique_ptr` / `std::vector`)."),
    ];
    for (pat, msg) in banned_c {
        if contains_call(code, pat) {
            issues.push(msg.to_string());
        }
    }
    if contains_raw_keyword_usage(code, "new") {
        issues.push(
            "Banned raw `new` in Modern C++20; use `std::make_unique<T>(...)` or `std::make_shared<T>(...)`.".to_string(),
        );
    }
    if contains_raw_keyword_usage(code, "delete") {
        issues.push(
            "Banned raw `delete` / `delete[]` in Modern C++20; use RAII smart pointers or containers.".to_string(),
        );
    }
    if code.contains("using namespace std;") {
        issues.push(
            "Banned `using namespace std;`; qualify standard symbols with `std::`.".to_string(),
        );
    }
    if crate::systems::contains_secret_pattern(code) {
        issues.push("Possible hardcoded secret/token detected in C++ snippet.".to_string());
    }
    issues
}

/// Format static audit and `g++`/sanitizer diagnostics for repair prompts.
#[must_use]
pub fn format_cpp_feedback(result: &CppCheckResult) -> String {
    if result.is_clean() {
        return if result.ran_binary {
            "[cpp-verify: PASS (ASan+UBSan)]".to_string()
        } else {
            "[cpp-verify: PASS]".to_string()
        };
    }
    let mut out = String::from("[cpp-verify: FAIL]");
    if !result.static_issues.is_empty() {
        out.push_str("\nStatic safety violations:");
        for issue in &result.static_issues {
            out.push_str("\n- ");
            out.push_str(issue);
        }
    }
    let stderr = result.compiler_stderr.trim();
    if !stderr.is_empty() {
        out.push_str("\nCompiler/Sanitizer diagnostics:\n");
        let clipped: String = stderr.chars().take(1800).collect();
        out.push_str(&clipped);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_cpp_block() {
        let txt = "Here:\n```cpp\nint add(int a, int b) { return a + b; }\n```\nDone.";
        assert_eq!(
            extract_cpp_block(txt).as_deref(),
            Some("int add(int a, int b) { return a + b; }")
        );
    }

    #[test]
    fn catches_legacy_c_raw_new_delete_and_using_namespace() {
        let bad = r"
using namespace std;
void f() {
    int* p = new int[4];
    char* q = static_cast<char*>(malloc(8));
    delete[] p;
    free(q);
}
";
        let issues = static_cpp_audit(bad);
        assert!(issues.iter().any(|i| i.contains("using namespace std")));
        assert!(issues.iter().any(|i| i.contains("raw `new`")));
        assert!(issues.iter().any(|i| i.contains("raw `delete`")));
        assert!(issues.iter().any(|i| i.contains("malloc(")));
        assert!(issues.iter().any(|i| i.contains("free(")));
    }

    #[test]
    fn clean_modern_cpp_passes_static_audit() {
        let good = r"
#include <memory>
#include <span>
#include <vector>

int sum_span(std::span<const int> xs) {
    int acc = 0;
    for (int x : xs) {
        acc += x;
    }
    return acc;
}
";
        assert_eq!(static_cpp_audit(good), Vec::<String>::new());
    }
}
