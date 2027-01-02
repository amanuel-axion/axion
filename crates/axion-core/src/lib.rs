pub mod catalog;
pub mod hardware;
pub mod knowledge_kb;
pub mod languages;
pub mod pillars;
pub mod rag;
pub mod reasoning;
pub mod router;
pub mod template;
pub mod tools;
pub mod trace;

// Backward-compatible crate-root module re-exports for Pillars 1-4
pub use pillars::sys_ops as systems;
pub use pillars::{arch, binary, calculus_prob, linalg, math_verify, physics_sim, units};

// Backward-compatible crate-root module re-exports for Pillar 5 (15 languages)
pub use languages::kb::{
    asm_kb, c_kb, cpp_kb, cs_kb, go_kb, java_kb, js_kb, kt_kb, py_kb, rust_kb, sh_kb, sql_kb,
    swift_kb, ts_kb, zig_kb,
};
pub use languages::verify::{
    asm_verify, c_verify, cpp_verify, cs_verify, go_verify, java_verify, js_verify, kt_verify,
    py_verify, rust_verify, sh_verify, sql_verify, swift_verify, ts_verify, zig_verify,
};

// Flat symbol re-exports
pub use arch::{
    align_up, amdahl_speedup, bf16_bits_to_f32, cache_lines_spanned, compute_struct_layout,
    f32_to_bf16_bits, inspect_f32, littles_law_concurrency, roofline_analyze, shares_cache_line,
    Bottleneck, FieldLayout, FloatClass, FloatParts, MemoryTier, RooflineReport, StructLayout,
    CACHE_LINE_BYTES,
};
pub use asm_kb::{format_asm_context, is_asm_prompt, retrieve_asm_patterns, AsmPattern, ASM_PATTERNS};
pub use asm_verify::{
    detect_asm_arch, extract_asm_block, format_asm_feedback, static_asm_audit, AsmArch,
    AsmCheckResult,
};
pub use binary::{
    constant_time_eq, crc32_ieee, fnv1a_64, shannon_entropy_bytes, verify_magic, BinaryError,
    ByteReader,
};
pub use c_kb::{format_c_context, retrieve_c_patterns, CLayer, CPattern, C_PATTERNS};
pub use c_verify::{extract_c_block, format_c_feedback, static_c_audit, CCheckResult};
pub use calculus_prob::{
    bayes_update, cross_entropy_bits, entropy_bits, kl_divergence_bits, mean,
    numerical_derivative, numerical_integral_simpson, rk4_step, rms_norm, softmax, std_dev,
    variance, CalcProbError,
};
pub use catalog::{default_catalog, evaluate_fit, FitStatus, ModelSpec, ModelSupport, ModelTier};
pub use cpp_kb::{
    format_cpp_context, is_cpp_prompt, retrieve_cpp_patterns, CppLayer, CppPattern, CPP_PATTERNS,
};
pub use cpp_verify::{extract_cpp_block, format_cpp_feedback, static_cpp_audit, CppCheckResult};
pub use hardware::HardwareProfile;
pub use knowledge_kb::{
    augment_messages_with_kb, format_knowledge_context, retrieve_knowledge_cards, KnowledgeCard,
    KNOWLEDGE_CARDS,
};
pub use linalg::{
    cosine_similarity, dot, l2_distance, l2_norm, manhattan_distance, LinalgError, Matrix,
};
pub use math_verify::{
    eval_expr, eval_expr_with_vars, extract_final_number, extract_simple_equation, factorial_u128,
    gcd, is_prime, lcm, mod_pow, solve_linear_equation, solve_prompt_linear, verify_equality,
    verify_equation, verify_prompt_draft, EquationCheck, MathError,
};
pub use physics_sim::{
    landauer_limit_j, photon_energy_j, projectile_motion, rc_time_constant_s,
    simulate_cpu_thermal, simulate_rc_charging, wavelength_m, PhysicsError, ProjectileResult,
    ThermalConfig, ThermalTrace,
};
pub use py_kb::{
    format_py_context, is_py_prompt, retrieve_py_patterns, PyLayer, PyPattern, PY_PATTERNS,
};
pub use py_verify::{extract_py_block, format_py_feedback, static_py_audit, PyCheckResult};
pub use reasoning::{
    build_verify_prompt, split_think_response, system_prompt_for, ReasoningMode, ThinkChunk,
    ThinkStreamParser,
};
pub use router::{route_prompt, select_alias, Intent, ModelFamily, RouteDecision};
pub use rust_kb::{
    format_rust_context, retrieve_rust_patterns, RustLayer, RustPattern, RUST_PATTERNS,
};
pub use rust_verify::{
    extract_rust_block, format_compiler_feedback, static_rust_audit, RustCheckResult,
};
pub use systems::{
    backoff_delay_ms, break_even_units, contains_secret_pattern, cost_per_million_tokens,
    joules_per_token, parallel_availability, percentile_ms, roi_ratio, series_availability,
    sla_error_budget_s,
};
pub use template::{ChatMessage, ChatRole, ChatTemplate};
pub use tools::{dispatch_tool, extract_tool_call};
pub use trace::{append_trace, default_trace_path, format_trace_jsonl, json_escape, VerifiedTrace};
pub use units::{
    cmos_dynamic_power, kinetic_energy, newtons_second_law, ohms_law_voltage,
    speed_of_light_latency_s, thermal_rise_k, Dim, Quantity, UnitError, BOLTZMANN_J_K,
    ELEMENTARY_CHARGE_C, PLANCK_J_S, SPEED_OF_LIGHT_M_S,
};
pub use zig_kb::{
    format_zig_context, is_zig_prompt, retrieve_zig_patterns, ZigLayer, ZigPattern, ZIG_PATTERNS,
};
pub use zig_verify::{extract_zig_block, format_zig_feedback, static_zig_audit, ZigCheckResult};

#[cfg(test)]
mod tests {
    use super::*;

    fn hw(ram: f64) -> HardwareProfile {
        HardwareProfile {
            cpu_cores: 12,
            total_ram_gb: ram,
            available_ram_gb: ram * 0.85,
        }
    }

    #[test]
    fn recommends_correct_tier_from_ram() {
        assert_eq!(hw(8.0).recommended_tier(), ModelTier::B3);
        assert_eq!(hw(12.7).recommended_tier(), ModelTier::B8);
        assert_eq!(hw(20.0).recommended_tier(), ModelTier::B14);
        assert_eq!(hw(32.0).recommended_tier(), ModelTier::B32);
        assert_eq!(hw(64.0).recommended_tier(), ModelTier::B70);
        assert_eq!(hw(64.0).recommended_context(), 4096);
    }

    #[test]
    fn formats_multi_turn_templates() {
        let msgs = vec![
            ChatMessage {
                role: ChatRole::System,
                content: "Be concise.".into(),
            },
            ChatMessage {
                role: ChatRole::User,
                content: "Hi".into(),
            },
            ChatMessage {
                role: ChatRole::Assistant,
                content: "Hello!".into(),
            },
            ChatMessage {
                role: ChatRole::User,
                content: "2+2?".into(),
            },
        ];
        let l3 = ChatTemplate::Llama3.format_multi_turn(&msgs);
        assert!(l3.contains("<|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|>"));
        assert!(l3.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

        let qwen = ChatTemplate::ChatMl.format_multi_turn(&msgs);
        assert!(qwen.contains("<|im_start|>user\n2+2?<|im_end|>\n"));
        assert!(qwen.ends_with("<|im_start|>assistant\n"));
    }
}

pub mod voice;
