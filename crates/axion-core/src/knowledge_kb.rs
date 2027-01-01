//! Pillar 1–4 first-principles knowledge cards and sub-millisecond retriever.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Pairs each verified
//! law/formula with the exact deterministic `axion tool` command.

/// A verified Pillar 1–4 engineering reference card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KnowledgeCard {
    pub id: &'static str,
    pub pillar: u8,
    pub title: &'static str,
    pub keywords: &'static [&'static str],
    pub formula: &'static str,
    pub tool_hint: &'static str,
}

/// Curated reference cards bridging Pillars 1–4 into live prompts.
pub const KNOWLEDGE_CARDS: &[KnowledgeCard] = &[
    // Pillar 1: Mathematics
    KnowledgeCard {
        id: "bayes_theorem",
        pillar: 1,
        title: "Bayes' Theorem",
        keywords: &["bayes", "posterior", "prior", "likelihood", "false positive"],
        formula: "P(H|E) = P(H)*P(E|H) / [P(H)*P(E|H) + (1-P(H))*P(E|!H)]",
        tool_hint: "bayes <prior> <sens> <fpr>",
    },
    KnowledgeCard {
        id: "cosine_similarity",
        pillar: 1,
        title: "Cosine Similarity",
        keywords: &["cosine", "embedding", "vector search", "similarity"],
        formula: "cos(a, b) = (a . b) / (||a||_2 * ||b||_2)",
        tool_hint: "cosine <a,b,c> <d,e,f>",
    },
    KnowledgeCard {
        id: "linear_solve",
        pillar: 1,
        title: "Linear Equation Verification & Solve",
        keywords: &["solve", "equation", "linear", "root"],
        formula: "Check d(x)=lhs(x)-rhs(x) at x=0,1,2,-1; root x = -d(0)/(d(1)-d(0))",
        tool_hint: "solve <lhs = rhs>",
    },
    // Pillar 2: Physics & Hardware Laws
    KnowledgeCard {
        id: "cmos_power",
        pillar: 2,
        title: "CMOS Dynamic Switching Power",
        keywords: &["cmos", "dynamic power", "transistor", "voltage", "frequency", "watt"],
        formula: "P = C * V^2 * f  [W]  (halving voltage cuts dynamic power 4x)",
        tool_hint: "cmos <C_farads> <voltage_v> <freq_hz>",
    },
    KnowledgeCard {
        id: "light_latency",
        pillar: 2,
        title: "Speed-of-Light Latency Floor",
        keywords: &["speed of light", "latency limit", "propagation", "fiber", "nanosecond"],
        formula: "t_min = d / c,  c = 299,792,458 m/s  (~3.34 ns/m vacuum, ~5 ns/m fiber)",
        tool_hint: "latency <distance_m>",
    },
    KnowledgeCard {
        id: "cpu_thermal",
        pillar: 2,
        title: "CPU Thermal Throttling & RC Cooling",
        keywords: &["thermal", "throttling", "heatsink", "cooling", "temperature", "tdp"],
        formula: "T_steady = T_amb + P * R_th;  dT/dt = (P - (T - T_amb)/R_th) / C_th (RK4)",
        tool_hint: "thermal <power_w> <r_th> <c_th> <ambient_c> <throttle_c> <duration_s>",
    },
    KnowledgeCard {
        id: "landauer",
        pillar: 2,
        title: "Landauer Thermodynamic Bit-Erasure Limit",
        keywords: &["landauer", "entropy", "erasure", "joule per bit", "thermodynamic limit"],
        formula: "E_min = k_B * T * ln(2)  (~2.87e-21 J/bit at 300 K)",
        tool_hint: "landauer <temp_k>",
    },
    // Pillar 3: Computer Architecture & Bare Metal
    KnowledgeCard {
        id: "roofline",
        pillar: 3,
        title: "Roofline Performance Model",
        keywords: &["roofline", "memory bound", "compute bound", "bandwidth", "arithmetic intensity", "flops"],
        formula: "AI = FLOPs / Bytes; ridge = Peak_GFLOP/s / BW_GB/s; LLM decode is usually MemoryBound",
        tool_hint: "roofline <flops> <bytes> <peak_gflops> <bw_gb_s>",
    },
    KnowledgeCard {
        id: "struct_padding",
        pillar: 3,
        title: "C-ABI Struct Alignment & Padding",
        keywords: &["padding", "alignment", "struct layout", "cache line", "false sharing"],
        formula: "Align each field offset to field align; round total size to max align; 64B cache lines",
        tool_hint: "padding <name:size:align,...>",
    },
    KnowledgeCard {
        id: "ieee754",
        pillar: 3,
        title: "IEEE 754 f32 & BF16 Layout",
        keywords: &["ieee", "fp32", "bf16", "fp16", "mantissa", "exponent", "subnormal"],
        formula: "f32: 1 sign | 8 exp (bias 127) | 23 mant; BF16 truncates low 16 bits with RNE rounding",
        tool_hint: "ieee <f32>",
    },
    KnowledgeCard {
        id: "amdahl",
        pillar: 3,
        title: "Amdahl's Law Parallel Speedup Ceiling",
        keywords: &["amdahl", "speedup", "parallel", "cores", "threads", "scaling"],
        formula: "S(N) = 1 / ((1 - p) + p / N)",
        tool_hint: "amdahl <parallel_frac> <cores>",
    },
    KnowledgeCard {
        id: "crc32",
        pillar: 3,
        title: "IEEE 802.3 CRC-32 Checksum",
        keywords: &["crc", "crc32", "checksum", "integrity", "corrupt"],
        formula: "Polynomial 0xEDB8_8320 (reflected); canonical '123456789' -> 0xCBF43926",
        tool_hint: "crc32 <text>",
    },
    // Pillar 4: Real-World Systems & Security
    KnowledgeCard {
        id: "sla_budget",
        pillar: 4,
        title: "SLA Availability & Error Budget",
        keywords: &["sla", "uptime", "availability", "downtime", "error budget", "nines"],
        formula: "downtime = (1 - A) * window; series = prod(R_i); parallel = 1 - prod(1 - R_i)",
        tool_hint: "sla <availability> <window_s>",
    },
    KnowledgeCard {
        id: "joules_per_token",
        pillar: 4,
        title: "Energy per Token Efficiency",
        keywords: &["joules", "energy per token", "watt", "efficiency", "tok/s"],
        formula: "J/token = Power_W / tokens_per_s",
        tool_hint: "jpt <power_w> <tokens_per_s>",
    },
    KnowledgeCard {
        id: "roi",
        pillar: 4,
        title: "Engineering ROI Ratio",
        keywords: &["roi", "return on investment", "cost benefit", "break even"],
        formula: "ROI = (gain - cost) / cost; break_even = fixed_cost / (price - var_cost)",
        tool_hint: "roi <gain> <cost>",
    },
];

fn kb_contains_word(haystack: &str, needle: &str) -> bool {
    let n = needle.to_ascii_lowercase();
    let mut start = 0usize;
    let bytes = haystack.as_bytes();
    while let Some(rel) = haystack.get(start..).and_then(|s| s.find(&n)) {
        let idx = start + rel;
        let end = idx + n.len();
        let left_ok = idx == 0 || !bytes.get(idx - 1).is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
        let right_ok = !bytes.get(end).is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Retrieve the top `top_k` relevant Pillar 1–4 knowledge cards for `query`.
#[must_use]
pub fn retrieve_knowledge_cards(query: &str, top_k: usize) -> Vec<&'static KnowledgeCard> {
    if top_k == 0 {
        return Vec::new();
    }
    let lower = query.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static KnowledgeCard)> = KNOWLEDGE_CARDS
        .iter()
        .filter_map(|card| {
            let mut score = 0usize;
            if kb_contains_word(&lower, card.id) {
                score += 6;
            }
            for &kw in card.keywords {
                if kb_contains_word(&lower, kw) {
                    score += 2;
                }
            }
            if score > 0 {
                Some((score, card))
            } else {
                None
            }
        })
        .collect();
    scored.sort_by_key(|a| std::cmp::Reverse(a.0));
    let top_score = scored.first().map_or(0, |(s, _)| *s);
    let min_score = if top_score >= 6 { 4 } else { 1 };
    scored
        .into_iter()
        .filter(|(s, _)| *s >= min_score)
        .take(top_k)
        .map(|(_, c)| c)
        .collect()
}

/// Format retrieved knowledge cards as a concise prompt reference block.
#[must_use]
pub fn format_knowledge_context(cards: &[&KnowledgeCard]) -> String {
    if cards.is_empty() {
        return String::new();
    }
    let mut out = String::from("AXION FIRST-PRINCIPLES REFERENCE:\n");
    for card in cards {
        out.push_str("- [Pillar ");
        out.push_str(&card.pillar.to_string());
        out.push_str("] ");
        out.push_str(card.title);
        out.push_str(": ");
        out.push_str(card.formula);
        out.push_str(" (tool: <tool>");
        out.push_str(card.tool_hint);
        out.push_str("</tool>)\n");
    }
    out
}


/// Build an augmented message list with relevant `rust_kb` or `knowledge_kb` context
/// injected into the system message based on the latest user turn.
#[must_use]
pub fn augment_messages_with_kb(messages: &[crate::template::ChatMessage]) -> Vec<crate::template::ChatMessage> {
    use crate::router::{route_prompt, Intent};
    use crate::rust_kb::{format_rust_context, retrieve_rust_patterns};
    use crate::template::{ChatMessage, ChatRole};

    let last_user = messages
        .iter()
        .rev()
        .find(|m| m.role == ChatRole::User)
        .map_or("", |m| m.content.as_str());
    // Skip injecting static KB cards when the user already attached a document/file excerpt.
    if last_user.is_empty() || last_user.contains("[Attached file:") {
        return messages.to_vec();
    }

    let extra = if crate::sh_kb::is_sh_prompt(last_user) {
        let pats = crate::sh_kb::retrieve_sh_patterns(last_user, 1);
        crate::sh_kb::format_sh_context(&pats)
    } else if crate::cs_kb::is_cs_prompt(last_user) {
        let pats = crate::cs_kb::retrieve_cs_patterns(last_user, 1);
        crate::cs_kb::format_cs_context(&pats)
    } else if crate::java_kb::is_java_prompt(last_user) {
        let pats = crate::java_kb::retrieve_java_patterns(last_user, 1);
        crate::java_kb::format_java_context(&pats)
    } else if crate::kt_kb::is_kt_prompt(last_user) {
        let pats = crate::kt_kb::retrieve_kt_patterns(last_user, 1);
        crate::kt_kb::format_kt_context(&pats)
    } else if crate::swift_kb::is_swift_prompt(last_user) {
        let pats = crate::swift_kb::retrieve_swift_patterns(last_user, 1);
        crate::swift_kb::format_swift_context(&pats)
    } else if crate::js_kb::is_js_prompt(last_user) {
        let pats = crate::js_kb::retrieve_js_patterns(last_user, 1);
        crate::js_kb::format_js_context(&pats)
    } else if crate::ts_kb::is_ts_prompt(last_user) {
        let pats = crate::ts_kb::retrieve_ts_patterns(last_user, 1);
        crate::ts_kb::format_ts_context(&pats)
    } else if crate::go_kb::is_go_prompt(last_user) {
        let pats = crate::go_kb::retrieve_go_patterns(last_user, 1);
        crate::go_kb::format_go_context(&pats)
    } else if crate::py_kb::is_py_prompt(last_user) {
        let pats = crate::py_kb::retrieve_py_patterns(last_user, 1);
        crate::py_kb::format_py_context(&pats)
    } else if crate::sql_kb::is_sql_prompt(last_user) {
        let pats = crate::sql_kb::retrieve_sql_patterns(last_user, 1);
        crate::sql_kb::format_sql_context(&pats)
    } else if crate::asm_kb::is_asm_prompt(last_user) {
        let pats = crate::asm_kb::retrieve_asm_patterns(last_user, 1);
        crate::asm_kb::format_asm_context(&pats)
    } else if crate::zig_kb::is_zig_prompt(last_user) {
        let pats = crate::zig_kb::retrieve_zig_patterns(last_user, 1);
        crate::zig_kb::format_zig_context(&pats)
    } else if crate::cpp_kb::is_cpp_prompt(last_user) {
        let pats = crate::cpp_kb::retrieve_cpp_patterns(last_user, 1);
        crate::cpp_kb::format_cpp_context(&pats)
    } else if crate::c_kb::is_c_prompt(last_user) {
        let pats = crate::c_kb::retrieve_c_patterns(last_user, 1);
        crate::c_kb::format_c_context(&pats)
    } else if route_prompt(last_user).intent == Intent::Code {
        let pats = retrieve_rust_patterns(last_user, 2);
        format_rust_context(&pats)
    } else {
        let cards = retrieve_knowledge_cards(last_user, 2);
        format_knowledge_context(&cards)
    };
    if extra.is_empty() {
        return messages.to_vec();
    }

    let mut out = messages.to_vec();
    if let Some(sys) = out.iter_mut().find(|m| m.role == ChatRole::System) {
        sys.content = format!("{}\n\n{extra}", sys.content);
    } else {
        out.insert(
            0,
            ChatMessage {
                role: ChatRole::System,
                content: extra,
            },
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retrieves_pillar_cards_for_engineering_prompts() {
        let rf = retrieve_knowledge_cards("Is LLM decode memory bound on roofline?", 2);
        assert!(rf.first().is_some_and(|c| c.id == "roofline"));

        let cmos = retrieve_knowledge_cards("How does CMOS dynamic power scale with voltage?", 1);
        assert!(cmos.first().is_some_and(|c| c.id == "cmos_power"));

        let sla = retrieve_knowledge_cards("What is my SLA error budget for 99.9% uptime?", 1);
        assert!(sla.first().is_some_and(|c| c.id == "sla_budget"));

        let ctx = format_knowledge_context(&cmos);
        assert!(ctx.contains("P = C * V^2 * f"));
        assert!(ctx.contains("<tool>cmos"));
    }

    #[test]
    fn augments_messages_without_duplicating_history() {
        use crate::template::{ChatMessage, ChatRole};
        let msgs = vec![
            ChatMessage { role: ChatRole::System, content: "Be concise.".into() },
            ChatMessage { role: ChatRole::User, content: "Explain CMOS dynamic power".into() },
        ];
        let aug = augment_messages_with_kb(&msgs);
        assert_eq!(aug.len(), 2);
        assert!(aug.first().is_some_and(|m| m.content.contains("P = C * V^2 * f")));
        assert!(!msgs[0].content.contains("P = C * V^2 * f"));
    }
}
