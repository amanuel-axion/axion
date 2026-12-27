//! Sub-millisecond semantic meta-router choosing model family and reasoning mode.

use crate::reasoning::ReasoningMode;

/// High-level prompt intent detected by the heuristic meta-router.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intent {
    /// Long pasted text, logs, or documents best served by `O(1)` memory SSM.
    LongContext,
    /// Programming, debugging, SQL, or code-review prompts.
    Code,
    /// Math, probability, logic puzzles, or formal proofs.
    MathLogic,
    /// Multi-step analysis, architecture, or trade-off comparisons.
    ComplexReasoning,
    /// Short, everyday conversational or factual questions.
    QuickChat,
}

/// Target model family preference for routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    /// Recurrent state-space model (`O(1)` memory, high throughput on long inputs).
    Mamba2,
    /// Sparse Mixture-of-Experts model (e.g. OLMoE-1B-7B).
    MoE,
    /// Medium dense model (e.g. Qwen 2.5 3B).
    DenseMedium,
    /// Fast small dense or ternary model (e.g. Llama 3.2 1B / `BitNet` 2B4T).
    DenseSmall,
}

/// Routing result emitted in microseconds with zero model calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteDecision {
    pub intent: Intent,
    pub target_family: ModelFamily,
    pub reasoning: ReasoningMode,
    pub est_tokens: usize,
    pub reason: &'static str,
}

const CODE_MARKERS: &[&str] = &[
    "fn ",
    "def ",
    "class ",
    "struct ",
    "impl ",
    "async ",
    "import ",
    "SELECT ",
    "compile",
    "debug",
    "refactor",
    "traceback",
    "segfault",
    "borrow checker",
    "typescript",
    "javascript",
    "python",
    "rust ",
    "sql ",
    "regex",
    "api ",
];

const MATH_MARKERS: &[&str] = &[
    "solve",
    "prove",
    "theorem",
    "equation",
    "calculate",
    "probability",
    "integral",
    "derivative",
    "matrix",
    "modulus",
    "prime",
    "fibonacci",
    "polynomial",
    "factorial",
    "percentage",
    "how many",
    "logic puzzle",
];

const COMPLEX_MARKERS: &[&str] = &[
    "step by step",
    "step-by-step",
    "trade-off",
    "tradeoff",
    "compare ",
    "architecture",
    "design a ",
    "analyze",
    "critique",
    "verify",
    "why does ",
    "explain in detail",
];

/// Classify a prompt and return the preferred model family and reasoning mode.
#[must_use]
pub fn route_prompt(prompt: &str) -> RouteDecision {
    let est_tokens = prompt.len().div_ceil(4);
    if est_tokens >= 1024 {
        return RouteDecision {
            intent: Intent::LongContext,
            target_family: ModelFamily::Mamba2,
            reasoning: ReasoningMode::Direct,
            est_tokens,
            reason: "long_context",
        };
    }

    let lower = prompt.to_ascii_lowercase();
    let has_fence = prompt.contains("```");
    let has_code = has_fence || CODE_MARKERS.iter().any(|m| contains_word(&lower, m.trim()));
    let has_math = MATH_MARKERS.iter().any(|m| contains_word(&lower, m)) || has_equation_hint(prompt);
    let has_complex = COMPLEX_MARKERS.iter().any(|m| lower.contains(m));

    if has_code {
        return RouteDecision {
            intent: Intent::Code,
            target_family: ModelFamily::MoE,
            reasoning: ReasoningMode::Think,
            est_tokens,
            reason: "code",
        };
    }
    if has_math {
        return RouteDecision {
            intent: Intent::MathLogic,
            target_family: ModelFamily::MoE,
            reasoning: ReasoningMode::Verify,
            est_tokens,
            reason: "math_logic",
        };
    }
    if has_complex || est_tokens >= 160 {
        return RouteDecision {
            intent: Intent::ComplexReasoning,
            target_family: ModelFamily::MoE,
            reasoning: ReasoningMode::Think,
            est_tokens,
            reason: "complex_reasoning",
        };
    }

    RouteDecision {
        intent: Intent::QuickChat,
        target_family: ModelFamily::DenseSmall,
        reasoning: ReasoningMode::Direct,
        est_tokens,
        reason: "quick_chat",
    }
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let n = needle.to_ascii_lowercase();
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(&n) {
        let idx = start + rel;
        let end = idx + n.len();
        let left_ok = idx == 0 || !haystack.as_bytes()[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == haystack.len() || !haystack.as_bytes()[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn has_equation_hint(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut digits = 0usize;
    let mut ops = 0usize;
    for &b in bytes {
        if b.is_ascii_digit() {
            digits += 1;
        } else if matches!(b, b'+' | b'=' | b'^' | b'*') {
            ops += 1;
        }
    }
    digits >= 2 && ops >= 1
}

/// Select the best matching registered local alias for a [`RouteDecision`].
#[must_use]
pub fn select_alias<'a>(decision: &RouteDecision, aliases: &'a [String]) -> Option<&'a str> {
    if aliases.is_empty() {
        return None;
    }
    let priority: &[&str] = match decision.target_family {
        ModelFamily::Mamba2 => &["mamba", "ssm", "1b", "llama", "bitnet", "qwen", "olmoe"],
        ModelFamily::MoE => &["olmoe", "moe", "qwen", "3b", "8b", "llama", "1b", "bitnet"],
        ModelFamily::DenseMedium => &["qwen", "3b", "olmoe", "8b", "llama", "1b", "bitnet"],
        ModelFamily::DenseSmall => &["llama", "1b", "bitnet", "fast", "qwen", "3b", "olmoe"],
    };
    for needle in priority {
        if let Some(found) = aliases
            .iter()
            .find(|a| a.to_ascii_lowercase().contains(needle))
        {
            return Some(found.as_str());
        }
    }
    aliases.first().map(String::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_long_context_to_mamba2() {
        let long = "a".repeat(4200);
        let d = route_prompt(&long);
        assert_eq!(d.intent, Intent::LongContext);
        assert_eq!(d.target_family, ModelFamily::Mamba2);
        assert_eq!(d.reasoning, ReasoningMode::Direct);
    }

    #[test]
    fn routes_math_code_complex_and_quick_chat() {
        let m = route_prompt("Solve 3x + 7 = 22 for x");
        assert_eq!(m.intent, Intent::MathLogic);
        assert_eq!(m.reasoning, ReasoningMode::Verify);

        let c = route_prompt("Debug this Rust fn foo() { let x = 1; }");
        assert_eq!(c.intent, Intent::Code);
        assert_eq!(c.reasoning, ReasoningMode::Think);

        let cp = route_prompt("Write a Rust function to check if a number is prime");
        assert_eq!(cp.intent, Intent::Code);
        assert_eq!(cp.reasoning, ReasoningMode::Think);

        let r = route_prompt("Compare PostgreSQL and SQLite trade-offs for an edge app");
        assert_eq!(r.intent, Intent::ComplexReasoning);
        assert_eq!(r.reasoning, ReasoningMode::Think);

        let q = route_prompt("What is the capital of France?");
        assert_eq!(q.intent, Intent::QuickChat);
        assert_eq!(q.target_family, ModelFamily::DenseSmall);
        assert_eq!(q.reasoning, ReasoningMode::Direct);
    }

    #[test]
    fn selects_best_local_alias_with_fallback() {
        let aliases = vec![
            "1b".to_string(),
            "olmoe".to_string(),
            "mamba2".to_string(),
        ];
        let d_code = route_prompt("Refactor this Python class Foo:");
        assert_eq!(select_alias(&d_code, &aliases), Some("olmoe"));

        let d_long = route_prompt(&"x".repeat(5000));
        assert_eq!(select_alias(&d_long, &aliases), Some("mamba2"));

        let d_quick = route_prompt("Hello!");
        assert_eq!(select_alias(&d_quick, &aliases), Some("1b"));

        let only_qwen = vec!["qwen3b".to_string()];
        assert_eq!(select_alias(&d_code, &only_qwen), Some("qwen3b"));
    }
}
