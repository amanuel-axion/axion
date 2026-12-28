//! Axion's curated Senior Assembly (`x86_64` AVX2 + ARM64 NEON) pattern library
//! and `<0.1 ms` retriever.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Every entry is auto-audited
//! against [`crate::asm_verify::static_asm_audit`].

use crate::asm_verify::AsmArch;

/// A single verified assembly building block in Axion's local library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsmPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub arch: AsmArch,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// Curated library of 16 verified `x86_64` and ARM64 assembly patterns.
pub const ASM_PATTERNS: &[AsmPattern] = &[
    // --- x86_64 ---
    AsmPattern {
        id: "x86_sysv_abi_add6",
        title: "x86_64 System V ABI summing 6 integer arguments",
        arch: AsmArch::X86_64,
        keywords: &["sysv", "abi", "calling", "rdi", "rsi", "x86_64", "arguments"],
        code: r".text
.globl sum6_sysv
sum6_sysv:
    mov %rdi, %rax
    add %rsi, %rax
    add %rdx, %rax
    add %rcx, %rax
    add %r8, %rax
    add %r9, %rax
    ret",
    },
    AsmPattern {
        id: "x86_win64_abi_add4",
        title: "Windows x64 ABI summing 4 integer arguments (rcx, rdx, r8, r9)",
        arch: AsmArch::X86_64,
        keywords: &["win64", "windows", "abi", "calling", "rcx", "shadow"],
        code: r".text
.globl sum4_win64
sum4_win64:
    mov %rcx, %rax
    add %rdx, %rax
    add %r8, %rax
    add %r9, %rax
    ret",
    },
    AsmPattern {
        id: "x86_callee_saved_frame",
        title: "x86_64 callee-saved push/pop frame preserving rbx and r12",
        arch: AsmArch::X86_64,
        keywords: &["callee", "push", "pop", "rbx", "r12", "prologue", "epilogue", "stack"],
        code: r".text
.globl save_pair_example
save_pair_example:
    push %rbx
    push %r12
    mov %rdi, %rbx
    mov %rsi, %r12
    lea (%rbx, %r12), %rax
    pop %r12
    pop %rbx
    ret",
    },
    AsmPattern {
        id: "x86_branchless_cmov_max",
        title: "x86_64 branchless max(a, b) using cmovg",
        arch: AsmArch::X86_64,
        keywords: &["cmov", "cmovg", "branchless", "max", "select", "x86_64"],
        code: r".text
.globl max_i64_branchless
max_i64_branchless:
    mov %rdi, %rax
    cmp %rsi, %rdi
    cmovl %rsi, %rax
    ret",
    },
    AsmPattern {
        id: "x86_branchless_cmove_clamp",
        title: "x86_64 branchless zero-clamp (ReLU) using cmovs",
        arch: AsmArch::X86_64,
        keywords: &["relu", "clamp", "cmov", "cmovs", "branchless", "zero"],
        code: r".text
.globl relu_i64
relu_i64:
    xor %eax, %eax
    test %rdi, %rdi
    cmovns %rdi, %rax
    ret",
    },
    AsmPattern {
        id: "x86_avx2_fma_dot8",
        title: "x86_64 AVX2 8-lane fp32 FMA dot step with vzeroupper",
        arch: AsmArch::X86_64,
        keywords: &["avx2", "fma", "vfmadd231ps", "ymm", "dot", "simd", "vzeroupper"],
        code: r".text
.globl avx2_fma8_step
avx2_fma8_step:
    vmovups (%rdi), %ymm0
    vmovups (%rsi), %ymm1
    vmovups (%rdx), %ymm2
    vfmadd231ps %ymm1, %ymm0, %ymm2
    vmovups %ymm2, (%rdx)
    vzeroupper
    ret",
    },
    AsmPattern {
        id: "x86_avx2_vpmaddubsw_i8",
        title: "x86_64 AVX2 int8/uint8 quantized dot kernel via vpmaddubsw",
        arch: AsmArch::X86_64,
        keywords: &["vpmaddubsw", "avx2", "int8", "quant", "q8", "dot", "simd"],
        code: r".text
.globl avx2_i8_pair_mul
avx2_i8_pair_mul:
    vmovdqu (%rdi), %ymm0
    vmovdqu (%rsi), %ymm1
    vpmaddubsw %ymm1, %ymm0, %ymm2
    vmovdqu %ymm2, (%rdx)
    vzeroupper
    ret",
    },
    AsmPattern {
        id: "x86_atomic_lock_cmpxchg",
        title: "x86_64 atomic compare-and-swap (CAS) using lock cmpxchg",
        arch: AsmArch::X86_64,
        keywords: &["cas", "cmpxchg", "lock", "atomic", "compare_and_swap", "x86_64"],
        code: r".text
.globl atomic_cas_u64
atomic_cas_u64:
    mov %rsi, %rax
    lock cmpxchg %rdx, (%rdi)
    ret",
    },
    AsmPattern {
        id: "x86_rdtsc_cycles",
        title: "x86_64 64-bit CPU timestamp counter via rdtsc",
        arch: AsmArch::X86_64,
        keywords: &["rdtsc", "cycle", "counter", "timer", "tsc", "benchmark"],
        code: r".text
.globl read_rdtsc
read_rdtsc:
    rdtsc
    shl $32, %rdx
    or %rdx, %rax
    ret",
    },
    AsmPattern {
        id: "x86_popcnt_u64",
        title: "x86_64 hardware bit population count via popcnt",
        arch: AsmArch::X86_64,
        keywords: &["popcnt", "bit", "count", "hamming", "ones"],
        code: r".text
.globl count_bits_u64
count_bits_u64:
    popcnt %rdi, %rax
    ret",
    },
    // --- ARM64 (AArch64) ---
    AsmPattern {
        id: "arm64_callee_saved_frame",
        title: "ARM64 AAPCS64 frame saving and restoring x19/x20 via stp/ldp",
        arch: AsmArch::Arm64,
        keywords: &["arm64", "aarch64", "stp", "ldp", "x19", "frame", "abi"],
        code: r".text
.globl arm64_save_pair
arm64_save_pair:
    stp x19, x20, [sp, #-16]!
    mov x19, x0
    mov x20, x1
    add x0, x19, x20
    ldp x19, x20, [sp], #16
    ret",
    },
    AsmPattern {
        id: "arm64_branchless_csel_max",
        title: "ARM64 branchless max(a, b) using csel",
        arch: AsmArch::Arm64,
        keywords: &["arm64", "aarch64", "csel", "branchless", "max", "select"],
        code: r".text
.globl arm64_max_i64
arm64_max_i64:
    cmp x0, x1
    csel x0, x0, x1, gt
    ret",
    },
    AsmPattern {
        id: "arm64_neon_fmla_f32",
        title: "ARM64 NEON 4-lane fp32 fused multiply-add (fmla)",
        arch: AsmArch::Arm64,
        keywords: &["arm64", "neon", "fmla", "fma", "simd", "f32", "vector"],
        code: r".text
.globl neon_fmla4_step
neon_fmla4_step:
    ld1 {v0.4s}, [x0]
    ld1 {v1.4s}, [x1]
    ld1 {v2.4s}, [x2]
    fmla v2.4s, v0.4s, v1.4s
    st1 {v2.4s}, [x2]
    ret",
    },
    AsmPattern {
        id: "arm64_neon_sdot_i8",
        title: "ARM64 NEON int8 dot product using sdot",
        arch: AsmArch::Arm64,
        keywords: &["arm64", "neon", "sdot", "int8", "dot", "quant", "simd"],
        code: r".text
.globl neon_sdot_step
neon_sdot_step:
    ld1 {v1.16b}, [x0]
    ld1 {v2.16b}, [x1]
    sdot v0.4s, v1.16b, v2.16b
    ret",
    },
    AsmPattern {
        id: "arm64_atomic_ldxr_stxr",
        title: "ARM64 load-exclusive/store-exclusive atomic CAS loop",
        arch: AsmArch::Arm64,
        keywords: &["arm64", "ldxr", "stxr", "cas", "atomic", "lockfree"],
        code: r".text
.globl arm64_cas_u64
arm64_cas_u64:
1:
    ldxr x3, [x0]
    cmp x3, x1
    b.ne 2f
    stxr w4, x2, [x0]
    cbnz w4, 1b
2:
    mov x0, x3
    ret",
    },
    AsmPattern {
        id: "arm64_cntvct_cycles",
        title: "ARM64 virtual timer cycle counter via cntvct_el0",
        arch: AsmArch::Arm64,
        keywords: &["arm64", "cntvct_el0", "cycle", "counter", "timer", "benchmark"],
        code: r".text
.globl arm64_read_cntvct
arm64_read_cntvct:
    mrs x0, cntvct_el0
    ret",
    },
];

fn contains_word(haystack: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = haystack.get(start..).and_then(|s| s.find(needle)) {
        let idx = start + rel;
        let end = idx + needle.len();
        let before_ok = idx == 0
            || haystack
                .get(..idx)
                .and_then(|s| s.chars().next_back())
                .is_some_and(|c| !c.is_ascii_alphanumeric());
        let after_ok = end == haystack.len()
            || haystack
                .get(end..)
                .and_then(|s| s.chars().next())
                .is_some_and(|c| !c.is_ascii_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        start = end;
    }
    false
}

/// Heuristic check whether a coding prompt is specifically asking for assembly.
#[must_use]
pub fn is_asm_prompt(prompt: &str) -> bool {
    const ASM_HINTS: &[&str] = &[
        "assembly", "asm", "x86_64", "nasm", "gas", "vfmadd231ps", "vpmaddubsw",
        "vzeroupper", "cmpxchg", "rdtsc", "popcnt", "cmov", "csel", "fmla", "sdot",
        "ldxr", "stxr", "cntvct_el0", "arm64", "aarch64",
    ];
    let q = prompt.to_ascii_lowercase();
    if contains_word(&q, "rust") || contains_word(&q, "cargo") || contains_word(&q, "zig") {
        return false;
    }
    ASM_HINTS.iter().any(|kw| contains_word(&q, kw))
}

/// Retrieve the top `top_k` most relevant verified assembly patterns for `query` in `<0.1 ms`.
#[must_use]
pub fn retrieve_asm_patterns(query: &str, top_k: usize) -> Vec<&'static AsmPattern> {
    if top_k == 0 {
        return Vec::new();
    }
    let q = query.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static AsmPattern)> = Vec::new();
    for pat in ASM_PATTERNS {
        let mut score = 0usize;
        for kw in pat.keywords {
            if contains_word(&q, kw) {
                score += 2;
            }
        }
        if q.contains(&pat.id.to_ascii_lowercase()) {
            score += 4;
        }
        if score > 0 {
            scored.push((score, pat));
        }
    }
    scored.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    let min_score = scored
        .first()
        .map_or(0, |(top, _)| if *top >= 6 { 4 } else { 1 });
    scored
        .into_iter()
        .filter(|(s, _)| *s >= min_score)
        .take(top_k)
        .map(|(_, pat)| pat)
        .collect()
}

/// Format retrieved assembly patterns as a compact prompt block.
#[must_use]
pub fn format_asm_context(patterns: &[&AsmPattern]) -> String {
    if patterns.is_empty() {
        return String::new();
    }
    let mut out = String::from("Reference verified GNU assembly pattern (AT&T syntax for `x86_64`, AAPCS64 for ARM64):\n");
    for pat in patterns {
        out.push_str("\n// ");
        out.push_str(pat.title);
        out.push_str("\n```asm\n");
        out.push_str(pat.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_asm_library_patterns_pass_static_audit() {
        assert_eq!(ASM_PATTERNS.len(), 16);
        for pat in ASM_PATTERNS {
            let issues = crate::asm_verify::static_asm_audit(pat.code, pat.arch);
            assert_eq!(
                issues,
                Vec::<String>::new(),
                "Asm pattern `{}` failed static audit: {issues:?}",
                pat.id
            );
        }
    }

    #[test]
    fn retrieves_and_detects_asm_prompts() {
        assert!(is_asm_prompt("Write x86_64 assembly for branchless max using cmov"));
        assert!(!is_asm_prompt("Write a Rust SIMD function"));

        let s = retrieve_asm_patterns("ARM64 NEON sdot dot product assembly", 1);
        assert_ne!(s, [] as [&AsmPattern; 0]);
        assert_eq!(s[0].id, "arm64_neon_sdot_i8");

        let r = retrieve_asm_patterns("x86_64 rdtsc cycle counter assembly", 1);
        assert_ne!(r, [] as [&AsmPattern; 0]);
        assert_eq!(r[0].id, "x86_rdtsc_cycles");
    }
}
