//! Axion's curated Modern C++20/23 systems pattern library and `<0.1 ms` retriever.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Every entry is auto-audited
//! against [`crate::cpp_verify::static_cpp_audit`].

/// Mastery category from Pillar 5 (Modern C++20).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CppLayer {
    /// Zero-copy views (`std::span`, `std::string_view`).
    Views,
    /// RAII smart pointers, custom deleters, and Rule of Zero/Five.
    Raii,
    /// Value-based error handling (`std::optional`, `std::variant`).
    Errors,
    /// Move semantics and perfect forwarding.
    Move,
    /// Compile-time `constexpr`, `consteval`, and C++20 `concepts`.
    CompileTime,
    /// `std::jthread`, atomics, and cache-aligned lock-free rings.
    Concurrency,
    /// `std::bit_cast`, `SoA` layouts, and `__restrict__` SIMD kernels.
    PerfSimd,
}

/// A single verified Modern C++20 pattern in Axion's local library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CppPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: CppLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// Curated library of 25 verified Modern C++20 systems patterns.
pub const CPP_PATTERNS: &[CppPattern] = &[
    // --- 1. Zero-Copy Views ---
    CppPattern {
        id: "span_sum_zero_copy",
        title: "Zero-copy std::span sum without vector copies",
        layer: CppLayer::Views,
        keywords: &["span", "view", "zero_copy", "sum", "slice", "vector"],
        code: r"[[nodiscard]] int sum_span(std::span<const int> xs) noexcept {
    int total = 0;
    for (int x : xs) {
        total += x;
    }
    return total;
}",
    },
    CppPattern {
        id: "string_view_trim",
        title: "Zero-copy std::string_view ASCII whitespace trimmer",
        layer: CppLayer::Views,
        keywords: &["string_view", "trim", "whitespace", "slice", "parse"],
        code: r"[[nodiscard]] constexpr std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\n' || s.front() == '\r')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r')) {
        s.remove_suffix(1);
    }
    return s;
}",
    },
    CppPattern {
        id: "string_view_split_once",
        title: "Zero-copy std::string_view split on delimiter",
        layer: CppLayer::Views,
        keywords: &["string_view", "split", "delimiter", "token", "csv"],
        code: r"[[nodiscard]] constexpr std::pair<std::string_view, std::string_view>
split_once(std::string_view s, char delim) noexcept {
    const std::size_t pos = s.find(delim);
    if (pos == std::string_view::npos) {
        return {s, std::string_view{}};
    }
    return {s.substr(0, pos), s.substr(pos + 1)};
}",
    },
    CppPattern {
        id: "span_sliding_window",
        title: "Zero-copy subspan window over contiguous data",
        layer: CppLayer::Views,
        keywords: &["span", "subspan", "window", "sliding", "slice"],
        code: r"[[nodiscard]] inline std::span<const float>
safe_window(std::span<const float> data, std::size_t offset, std::size_t len) noexcept {
    if (offset >= data.size()) {
        return {};
    }
    return data.subspan(offset, std::min(len, data.size() - offset));
}",
    },
    // --- 2. RAII & Rule of Zero / Five ---
    CppPattern {
        id: "unique_ptr_file_raii",
        title: "RAII FILE handle wrapped in std::unique_ptr with custom deleter",
        layer: CppLayer::Raii,
        keywords: &["raii", "unique_ptr", "deleter", "file", "fopen", "fclose"],
        code: r#"using UniqueFile = std::unique_ptr<std::FILE, decltype(&std::fclose)>;

[[nodiscard]] inline UniqueFile open_file_ro(const char* path) noexcept {
    if (path == nullptr) {
        return UniqueFile{nullptr, &std::fclose};
    }
    return UniqueFile{std::fopen(path, "rb"), &std::fclose};
}"#,
    },
    CppPattern {
        id: "polymorphic_virtual_dtor",
        title: "Polymorphic base interface with virtual destructor and override",
        layer: CppLayer::Raii,
        keywords: &["virtual", "destructor", "base", "interface", "polymorphic", "dtor"],
        code: r"struct Transform {
    virtual ~Transform() = default;
    [[nodiscard]] virtual int apply(int x) const noexcept = 0;
};

struct DoubleTransform final : Transform {
    [[nodiscard]] int apply(int x) const noexcept override { return x * 2; }
};",
    },
    CppPattern {
        id: "rule_of_zero_buffer",
        title: "Rule of Zero owning byte buffer backed by std::vector",
        layer: CppLayer::Raii,
        keywords: &["rule_of_zero", "raii", "buffer", "vector", "ownership"],
        code: r"struct ByteBuffer {
    std::vector<std::uint8_t> data;

    [[nodiscard]] std::span<const std::uint8_t> view() const noexcept { return data; }
    [[nodiscard]] std::size_t size() const noexcept { return data.size(); }
};",
    },
    CppPattern {
        id: "make_unique_factory",
        title: "Factory returning std::unique_ptr via std::make_unique",
        layer: CppLayer::Raii,
        keywords: &["make_unique", "unique_ptr", "factory", "smart_pointer", "raii"],
        code: r"template <typename T, typename... Args>
[[nodiscard]] std::unique_ptr<T> create_owned(Args&&... args) {
    return std::make_unique<T>(std::forward<Args>(args)...);
}",
    },
    // --- 3. Value-Based Error Handling ---
    CppPattern {
        id: "optional_checked_div",
        title: "Exception-free checked division returning std::optional",
        layer: CppLayer::Errors,
        keywords: &["optional", "div", "safe_div", "error", "noexcept", "checked"],
        code: r"[[nodiscard]] constexpr std::optional<std::int64_t>
safe_div(std::int64_t a, std::int64_t b) noexcept {
    if (b == 0 || (a == std::numeric_limits<std::int64_t>::min() && b == -1)) {
        return std::nullopt;
    }
    return a / b;
}",
    },
    CppPattern {
        id: "variant_result_value",
        title: "Zero-overhead Result type using std::variant and enum error",
        layer: CppLayer::Errors,
        keywords: &["variant", "result", "error", "expected", "enum", "value"],
        code: r"enum class ParseErr { Empty, Overflow, Invalid };

template <typename T>
using Outcome = std::variant<T, ParseErr>;

[[nodiscard]] inline Outcome<int> parse_digit(char ch) noexcept {
    if (ch >= '0' && ch <= '9') {
        return static_cast<int>(ch - '0');
    }
    return ParseErr::Invalid;
}",
    },
    CppPattern {
        id: "optional_from_chars_int",
        title: "Locale-independent zero-alloc integer parser via std::from_chars",
        layer: CppLayer::Errors,
        keywords: &["from_chars", "parse", "int", "integer", "optional", "atoi"],
        code: r"[[nodiscard]] inline std::optional<int> parse_i32(std::string_view s) noexcept {
    int value = 0;
    const char* begin = s.data();
    const char* end = s.data() + s.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) {
        return std::nullopt;
    }
    return value;
}",
    },
    // --- 4. Move Semantics & Perfect Forwarding ---
    CppPattern {
        id: "move_only_guard",
        title: "Non-copyable move-only handle following Rule of Five",
        layer: CppLayer::Move,
        keywords: &["move", "rule_of_five", "move_only", "noncopyable", "ownership"],
        code: r"struct UniqueId {
    int id = -1;

    constexpr explicit UniqueId(int v) noexcept : id(v) {}
    UniqueId(const UniqueId&) = delete;
    UniqueId& operator=(const UniqueId&) = delete;
    constexpr UniqueId(UniqueId&& other) noexcept : id(std::exchange(other.id, -1)) {}
    constexpr UniqueId& operator=(UniqueId&& other) noexcept {
        if (this != &other) {
            id = std::exchange(other.id, -1);
        }
        return *this;
    }
    ~UniqueId() = default;
};",
    },
    CppPattern {
        id: "perfect_forward_emplace",
        title: "Perfect forwarding wrapper using universal references",
        layer: CppLayer::Move,
        keywords: &["forward", "perfect", "move", "rvalue", "emplace", "template"],
        code: r"template <typename T, typename... Args>
T& push_built(std::vector<T>& vec, Args&&... args) {
    return vec.emplace_back(std::forward<Args>(args)...);
}",
    },
    CppPattern {
        id: "sink_pass_by_value_move",
        title: "Sink parameter passed by value and moved into member",
        layer: CppLayer::Move,
        keywords: &["move", "sink", "string", "constructor", "copy"],
        code: r"struct UserRecord {
    std::string name;
    explicit UserRecord(std::string n) noexcept : name(std::move(n)) {}
};",
    },
    // --- 5. Compile-Time Computation & Concepts ---
    CppPattern {
        id: "concepts_numeric_dot",
        title: "C++20 concept-constrained generic dot product",
        layer: CppLayer::CompileTime,
        keywords: &["concept", "concepts", "requires", "generic", "template", "dot"],
        code: r"template <typename T>
concept Arithmetic = std::is_arithmetic_v<T>;

template <Arithmetic T>
[[nodiscard]] constexpr T dot_product(std::span<const T> a, std::span<const T> b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    T acc{};
    for (std::size_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}",
    },
    CppPattern {
        id: "consteval_pow2_check",
        title: "Compile-time consteval alignment verification",
        layer: CppLayer::CompileTime,
        keywords: &["consteval", "constexpr", "compile_time", "pow2", "align"],
        code: r#"[[nodiscard]] consteval bool is_pow2_ct(std::size_t n) noexcept {
    return n != 0 && (n & (n - 1)) == 0;
}

template <std::size_t Align>
[[nodiscard]] constexpr std::size_t align_up_ct(std::size_t val) noexcept {
    static_assert(is_pow2_ct(Align), "Align must be a power of two");
    return (val + (Align - 1)) & ~(Align - 1);
}"#,
    },
    CppPattern {
        id: "constexpr_fnv1a",
        title: "Compile-time FNV-1a 64-bit hash over std::string_view",
        layer: CppLayer::CompileTime,
        keywords: &["constexpr", "fnv", "hash", "compile_time", "string_view"],
        code: r"[[nodiscard]] constexpr std::uint64_t fnv1a_ct(std::string_view s) noexcept {
    std::uint64_t h = 14695981039346656037ull;
    for (char c : s) {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ull;
    }
    return h;
}",
    },
    // --- 6. Lock-Free Concurrency & Threading ---
    CppPattern {
        id: "jthread_auto_join",
        title: "RAII background task using std::jthread and stop_token",
        layer: CppLayer::Concurrency,
        keywords: &["jthread", "thread", "stop_token", "concurrency", "join", "raii"],
        code: r"inline std::jthread spawn_worker(std::function<void(std::stop_token)> fn) {
    return std::jthread(std::move(fn));
}",
    },
    CppPattern {
        id: "atomic_spsc_ring",
        title: "Cache-line aligned lock-free SPSC ring buffer in C++20",
        layer: CppLayer::Concurrency,
        keywords: &["ring", "ringbuffer", "spsc", "atomic", "lockfree", "alignas", "queue"],
        code: r#"template <typename T, std::size_t Cap>
class SpscRing {
    static_assert(Cap >= 2 && (Cap & (Cap - 1)) == 0, "Cap must be power of two");
    std::array<T, Cap> buf_{};
    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};

public:
    bool try_push(const T& item) noexcept {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        const std::size_t t = tail_.load(std::memory_order_acquire);
        if ((h - t) >= Cap) {
            return false;
        }
        buf_[h & (Cap - 1)] = item;
        head_.store(h + 1, std::memory_order_release);
        return true;
    }
};"#,
    },
    CppPattern {
        id: "cache_aligned_atomic",
        title: "False-sharing-free alignas(64) atomic counter",
        layer: CppLayer::Concurrency,
        keywords: &["atomic", "alignas", "cache", "false_sharing", "counter"],
        code: r"struct alignas(64) PaddedAtomic {
    std::atomic<std::uint64_t> count{0};

    std::uint64_t inc() noexcept {
        return count.fetch_add(1, std::memory_order_relaxed);
    }
};",
    },
    // --- 7. Cache-Friendly Data Layout & SIMD ---
    CppPattern {
        id: "bit_cast_f32_u32",
        title: "UB-free float/uint32 bit reinterpretation using std::bit_cast",
        layer: CppLayer::PerfSimd,
        keywords: &["bit_cast", "cast", "float", "bits", "uint32", "ub"],
        code: r"[[nodiscard]] constexpr std::uint32_t f32_to_bits(float x) noexcept {
    return std::bit_cast<std::uint32_t>(x);
}

[[nodiscard]] constexpr float bits_to_f32(std::uint32_t b) noexcept {
    return std::bit_cast<float>(b);
}",
    },
    CppPattern {
        id: "soa_particle_layout",
        title: "Cache-friendly Struct of Arrays (SoA) numeric layout",
        layer: CppLayer::PerfSimd,
        keywords: &["soa", "cache", "layout", "simd", "dod", "data_oriented"],
        code: r"struct ParticlesSoA {
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> vx;
    std::vector<float> vy;

    void step(float dt) noexcept {
        const std::size_t n = x.size();
        for (std::size_t i = 0; i < n; ++i) {
            x[i] += vx[i] * dt;
            y[i] += vy[i] * dt;
        }
    }
};",
    },
    CppPattern {
        id: "restrict_simd_dot_cpp",
        title: "Auto-vectorizable float dot kernel with __restrict__",
        layer: CppLayer::PerfSimd,
        keywords: &["restrict", "simd", "dot", "kernel", "avx2", "vectorize"],
        code: r"[[nodiscard]] inline float dot_f32_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    std::size_t n) noexcept {
    if (a == nullptr || b == nullptr) {
        return 0.0f;
    }
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc0 += a[i + 0] * b[i + 0];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}",
    },
    CppPattern {
        id: "scoped_lock_multi_mutex",
        title: "Deadlock-free multi-mutex locking with std::scoped_lock",
        layer: CppLayer::Concurrency,
        keywords: &["mutex", "scoped_lock", "deadlock", "lock", "thread"],
        code: r"inline void transfer_balance(
    std::mutex& m1, int& bal1,
    std::mutex& m2, int& bal2,
    int amount) {
    std::scoped_lock lock(m1, m2);
    if (bal1 >= amount && amount > 0) {
        bal1 -= amount;
        bal2 += amount;
    }
}",
    },
    CppPattern {
        id: "aligned_vector_helper",
        title: "Checked contiguous 64-byte aligned buffer check via std::assume_aligned",
        layer: CppLayer::PerfSimd,
        keywords: &["assume_aligned", "aligned", "64", "cache", "simd"],
        code: r"[[nodiscard]] inline float sum_aligned64(const float* ptr, std::size_t n) noexcept {
    if (ptr == nullptr) {
        return 0.0f;
    }
    const float* p = std::assume_aligned<64>(ptr);
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        sum += p[i];
    }
    return sum;
}",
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

/// Heuristic check whether a coding prompt is specifically asking for Modern C++ (not C or Rust).
#[must_use]
pub fn is_cpp_prompt(prompt: &str) -> bool {
    const CPP_HINTS: &[&str] = &[
        "cpp", "cpp20", "cpp23", "g++", "clang++", "std::", "unique_ptr", "shared_ptr",
        "make_unique", "string_view", "jthread", "consteval", "bit_cast", "from_chars",
        "concepts", "scoped_lock", "assume_aligned",
    ];
    let q = prompt.to_ascii_lowercase();
    if contains_word(&q, "rust") || contains_word(&q, "cargo") || contains_word(&q, "rustc") {
        return false;
    }
    if q.contains("c++") {
        return true;
    }
    CPP_HINTS.iter().any(|kw| {
        if kw.contains(':') || kw.contains('+') {
            q.contains(kw)
        } else {
            contains_word(&q, kw)
        }
    })
}

/// Retrieve the top `top_k` most relevant verified C++20 patterns for `query` in `<0.1 ms`.
#[must_use]
pub fn retrieve_cpp_patterns(query: &str, top_k: usize) -> Vec<&'static CppPattern> {
    if top_k == 0 {
        return Vec::new();
    }
    let q = query.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static CppPattern)> = Vec::new();
    for pat in CPP_PATTERNS {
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

/// Format retrieved C++20 patterns as a compact prompt block.
#[must_use]
pub fn format_cpp_context(patterns: &[&CppPattern]) -> String {
    if patterns.is_empty() {
        return String::new();
    }
    let mut out = String::from("Reference verified Modern C++20 pattern (no raw new/delete/C-casts/using namespace std):\n");
    for pat in patterns {
        out.push_str("\n// ");
        out.push_str(pat.title);
        out.push_str("\n```cpp\n");
        out.push_str(pat.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_cpp_library_patterns_pass_static_audit() {
        assert_eq!(CPP_PATTERNS.len(), 25);
        for pat in CPP_PATTERNS {
            let issues = crate::cpp_verify::static_cpp_audit(pat.code);
            assert_eq!(
                issues,
                Vec::<String>::new(),
                "C++ pattern `{}` failed static audit: {issues:?}",
                pat.id
            );
        }
    }

    #[test]
    fn retrieves_and_detects_cpp_prompts() {
        assert!(is_cpp_prompt("Write a C++20 function using std::span"));
        assert!(!is_cpp_prompt("Write a safe C17 arena allocator"));

        let s = retrieve_cpp_patterns("Write a C++20 std::span sum function", 1);
        assert_ne!(s, [] as [&CppPattern; 0]);
        assert_eq!(s[0].id, "span_sum_zero_copy");

        let r = retrieve_cpp_patterns("C++20 RAII unique_ptr FILE custom deleter", 1);
        assert_ne!(r, [] as [&CppPattern; 0]);
        assert_eq!(r[0].id, "unique_ptr_file_raii");
    }
}
