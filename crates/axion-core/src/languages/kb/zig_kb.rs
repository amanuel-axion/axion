//! Axion's curated Senior Zig 0.17.1 systems pattern library and `<0.1 ms` retriever.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Every entry is auto-audited
//! against [`crate::zig_verify::static_zig_audit`].

/// Mastery category from Pillar 5 (Zig).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZigLayer {
    /// Explicit `std.mem.Allocator`, `defer`, and `errdefer` cleanup.
    Memory,
    /// Zero-copy slices (`[]const u8`) and sentinel-terminated slices (`[:0]const u8`).
    Slices,
    /// Error unions (`!T`), custom error sets, `try`, and `catch |err|`.
    Errors,
    /// `comptime` generics, ring buffers, and compile-time lookup tables.
    Comptime,
    /// Native `@Vector` SIMD kernels and `@reduce`.
    Simd,
    /// `std.MultiArrayList` (`SoA`) cache-friendly layouts.
    DataLayout,
    /// Built-in unit tests using `std.testing.allocator` leak detection.
    Testing,
}

/// A single verified Zig pattern in Axion's local library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZigPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: ZigLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// Curated library of 20 verified Zig 0.17.1 systems patterns.
pub const ZIG_PATTERNS: &[ZigPattern] = &[
    // --- 1. Explicit Allocator & Cleanup ---
    ZigPattern {
        id: "errdefer_two_allocs",
        title: "Sequential allocations cleaned safely with errdefer",
        layer: ZigLayer::Memory,
        keywords: &["errdefer", "allocator", "alloc", "leak", "cleanup", "memory"],
        code: r#"const std = @import("std");

pub const Pair = struct {
    a: []u8,
    b: []u8,

    pub fn init(allocator: std.mem.Allocator, n: usize) !Pair {
        const a = try allocator.alloc(u8, n);
        errdefer allocator.free(a);
        const b = try allocator.alloc(u8, n);
        errdefer allocator.free(b);
        return .{ .a = a, .b = b };
    }

    pub fn deinit(self: Pair, allocator: std.mem.Allocator) void {
        allocator.free(self.b);
        allocator.free(self.a);
    }
};"#,
    },
    ZigPattern {
        id: "arena_request_alloc",
        title: "ArenaAllocator scoped per request with defer deinit",
        layer: ZigLayer::Memory,
        keywords: &["arena", "arenaallocator", "allocator", "request", "defer", "memory"],
        code: r#"const std = @import("std");

pub fn formatTwice(backing: std.mem.Allocator, msg: []const u8) !usize {
    var arena = std.heap.ArenaAllocator.init(backing);
    defer arena.deinit();
    const alloc = arena.allocator();
    const a = try alloc.dupe(u8, msg);
    const b = try alloc.dupe(u8, msg);
    return a.len + b.len;
}"#,
    },
    ZigPattern {
        id: "fixed_buffer_allocator",
        title: "Stack-backed FixedBufferAllocator with zero heap allocation",
        layer: ZigLayer::Memory,
        keywords: &["fixedbufferallocator", "stack", "no_heap", "embedded", "allocator"],
        code: r#"const std = @import("std");

pub fn copyOnStack(src: []const u8) !usize {
    var scratch: [256]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&scratch);
    const alloc = fba.allocator();
    const dst = try alloc.dupe(u8, src);
    defer alloc.free(dst);
    return dst.len;
}"#,
    },
    // --- 2. Zero-Copy Slices & Sentinels ---
    ZigPattern {
        id: "slice_trim_ascii",
        title: "Zero-copy ASCII whitespace trim over byte slice",
        layer: ZigLayer::Slices,
        keywords: &["slice", "trim", "whitespace", "zero_copy", "string"],
        code: r#"const std = @import("std");

pub fn trimAscii(input: []const u8) []const u8 {
    return std.mem.trim(u8, input, " \t\r\n");
}"#,
    },
    ZigPattern {
        id: "sentinel_dupe_z",
        title: "Sentinel-terminated [:0]u8 slice for C interop",
        layer: ZigLayer::Slices,
        keywords: &["sentinel", "dupez", "cstring", "interop", "slice", "null_terminated"],
        code: r#"const std = @import("std");

pub fn toCString(allocator: std.mem.Allocator, s: []const u8) ![:0]u8 {
    const z = try allocator.dupeZ(u8, s);
    errdefer allocator.free(z);
    return z;
}"#,
    },
    ZigPattern {
        id: "slice_split_scalar",
        title: "Zero-copy delimiter iterator over []const u8",
        layer: ZigLayer::Slices,
        keywords: &["split", "delimiter", "iterator", "slice", "csv", "parse"],
        code: r#"const std = @import("std");

pub fn countFields(line: []const u8, delim: u8) usize {
    var it = std.mem.splitScalar(u8, line, delim);
    var count: usize = 0;
    while (it.next()) |_| {
        count += 1;
    }
    return count;
}"#,
    },
    // --- 3. Error Unions & Explicit Error Sets ---
    ZigPattern {
        id: "error_union_safe_div",
        title: "Checked division returning an explicit error union",
        layer: ZigLayer::Errors,
        keywords: &["error", "union", "div", "safe_div", "try", "catch", "overflow"],
        code: r"pub const MathError = error{
    DivisionByZero,
    Overflow,
};

pub fn safeDiv(a: i64, b: i64) MathError!i64 {
    if (b == 0) return error.DivisionByZero;
    if (a == -9223372036854775808 and b == -1) return error.Overflow;
    return @divTrunc(a, b);
}",
    },
    ZigPattern {
        id: "parse_hex_byte_err",
        title: "Strict single-byte hex parser with explicit error set",
        layer: ZigLayer::Errors,
        keywords: &["hex", "parse", "byte", "error", "invalid"],
        code: r"pub const ParseError = error{InvalidLength, InvalidHex};

fn hexNibble(ch: u8) ParseError!u8 {
    return switch (ch) {
        '0'...'9' => ch - '0',
        'a'...'f' => ch - 'a' + 10,
        'A'...'F' => ch - 'A' + 10,
        else => error.InvalidHex,
    };
}

pub fn parseHexByte(s: []const u8) ParseError!u8 {
    if (s.len != 2) return error.InvalidLength;
    const hi = try hexNibble(s[0]);
    const lo = try hexNibble(s[1]);
    return (hi << 4) | lo;
}",
    },
    ZigPattern {
        id: "checked_add_overflow",
        title: "Overflow-safe addition via @addWithOverflow builtin",
        layer: ZigLayer::Errors,
        keywords: &["overflow", "checked", "add", "builtin", "arithmetic"],
        code: r"pub const ArithError = error{Overflow};

pub fn checkedAdd(a: u64, b: u64) ArithError!u64 {
    const res = @addWithOverflow(a, b);
    if (res[1] != 0) return error.Overflow;
    return res[0];
}",
    },
    // --- 4. Comptime Generics & LUTs ---
    ZigPattern {
        id: "comptime_ring_buffer",
        title: "Generic fixed-capacity comptime RingBuffer(T, N)",
        layer: ZigLayer::Comptime,
        keywords: &["comptime", "ring", "ringbuffer", "generic", "queue", "fifo"],
        code: r"pub fn RingBuffer(comptime T: type, comptime cap: usize) type {
    return struct {
        const Self = @This();
        buf: [cap]T = undefined,
        head: usize = 0,
        tail: usize = 0,
        len: usize = 0,

        pub fn push(self: *Self, item: T) error{Full}!void {
            if (self.len == cap) return error.Full;
            self.buf[self.head] = item;
            self.head = (self.head + 1) % cap;
            self.len += 1;
        }

        pub fn pop(self: *Self) ?T {
            if (self.len == 0) return null;
            const item = self.buf[self.tail];
            self.tail = (self.tail + 1) % cap;
            self.len -= 1;
            return item;
        }
    };
}",
    },
    ZigPattern {
        id: "comptime_lookup_table",
        title: "Zero-runtime-cost comptime squares lookup table",
        layer: ZigLayer::Comptime,
        keywords: &["comptime", "table", "lut", "lookup", "const", "array"],
        code: r"pub const SQUARES_16: [16]u32 = blk: {
    var table: [16]u32 = undefined;
    for (&table, 0..) |*slot, i| {
        const v: u32 = @intCast(i);
        slot.* = v * v;
    }
    break :blk table;
};",
    },
    ZigPattern {
        id: "comptime_align_up",
        title: "Generic power-of-two alignment helper",
        layer: ZigLayer::Comptime,
        keywords: &["align", "pow2", "comptime", "round", "cache"],
        code: r#"pub fn alignUp(val: usize, comptime align_val: usize) usize {
    comptime {
        if (align_val == 0 or (align_val & (align_val - 1)) != 0) {
            @compileError("align_val must be a power of two");
        }
    }
    return (val + (align_val - 1)) & ~(align_val - 1);
}"#,
    },
    // --- 5. Native SIMD @Vector ---
    ZigPattern {
        id: "simd_vector_dot_f32",
        title: "Native @Vector(8, f32) dot product with scalar tail",
        layer: ZigLayer::Simd,
        keywords: &["simd", "vector", "dot", "reduce", "avx", "neon", "f32"],
        code: r"pub fn dotF32(a: []const f32, b: []const f32) f32 {
    const n = @min(a.len, b.len);
    const lanes = 8;
    var acc: @Vector(lanes, f32) = @splat(0.0);
    var i: usize = 0;
    while (i + lanes <= n) : (i += lanes) {
        const va: @Vector(lanes, f32) = a[i..][0..lanes].*;
        const vb: @Vector(lanes, f32) = b[i..][0..lanes].*;
        acc += va * vb;
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}",
    },
    ZigPattern {
        id: "simd_vector_scale",
        title: "Vectorized @splat slice scaling kernel",
        layer: ZigLayer::Simd,
        keywords: &["simd", "vector", "splat", "scale", "kernel"],
        code: r"pub fn scaleInPlace(dst: []f32, factor: f32) void {
    const lanes = 8;
    const vf: @Vector(lanes, f32) = @splat(factor);
    var i: usize = 0;
    while (i + lanes <= dst.len) : (i += lanes) {
        const v: @Vector(lanes, f32) = dst[i..][0..lanes].*;
        dst[i..][0..lanes].* = v * vf;
    }
    while (i < dst.len) : (i += 1) {
        dst[i] *= factor;
    }
}",
    },
    // --- 6. MultiArrayList (SoA) & Algorithms ---
    ZigPattern {
        id: "multi_array_list_soa",
        title: "Cache-friendly MultiArrayList Struct-of-Arrays container",
        layer: ZigLayer::DataLayout,
        keywords: &["multiarraylist", "soa", "cache", "layout", "dod", "struct"],
        code: r#"const std = @import("std");

pub const Particle = struct {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
};

pub fn stepParticles(list: *std.MultiArrayList(Particle), dt: f32) void {
    const slice = list.slice();
    const xs = slice.items(.x);
    const ys = slice.items(.y);
    const vxs = slice.items(.vx);
    const vys = slice.items(.vy);
    for (xs, ys, vxs, vys) |*x, *y, vx, vy| {
        x.* += vx * dt;
        y.* += vy * dt;
    }
}"#,
    },
    ZigPattern {
        id: "fnv1a_64_zig",
        title: "Zero-dependency FNV-1a 64-bit byte hash in Zig",
        layer: ZigLayer::DataLayout,
        keywords: &["fnv", "hash", "checksum", "bytes", "digest"],
        code: r"pub fn fnv1a64(data: []const u8) u64 {
    var h: u64 = 14695981039346656037;
    for (data) |byte| {
        h ^= byte;
        h *%= 1099511628211;
    }
    return h;
}",
    },
    ZigPattern {
        id: "binary_search_zig",
        title: "Overflow-free binary search returning optional index",
        layer: ZigLayer::DataLayout,
        keywords: &["binary_search", "search", "sorted", "algorithm", "optional"],
        code: r"pub fn binarySearchI32(sorted: []const i32, target: i32) ?usize {
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (sorted[mid] == target) return mid;
        if (sorted[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return null;
}",
    },
    ZigPattern {
        id: "constant_time_eq_zig",
        title: "Constant-time byte slice equality check",
        layer: ZigLayer::Slices,
        keywords: &["constant_time", "timing", "crypto", "compare", "security"],
        code: r"pub fn constantTimeEq(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    var diff: u8 = 0;
    for (a, b) |x, y| {
        diff |= x ^ y;
    }
    return diff == 0;
}",
    },
    ZigPattern {
        id: "read_u32_le_zig",
        title: "Unaligned-safe little-endian u32 reader using std.mem",
        layer: ZigLayer::Slices,
        keywords: &["endian", "little_endian", "u32", "binary", "decode"],
        code: r#"const std = @import("std");

pub fn readU32Le(bytes: []const u8) ?u32 {
    if (bytes.len < 4) return null;
    return std.mem.readInt(u32, bytes[0..4], .little);
}"#,
    },
    // --- 7. Built-in Leak-Checked Testing ---
    ZigPattern {
        id: "testing_allocator_leak_check",
        title: "Built-in Zig unit test with std.testing.allocator leak check",
        layer: ZigLayer::Testing,
        keywords: &["test", "testing", "leak", "expect", "unit"],
        code: r#"const std = @import("std");

pub fn doubleSlice(allocator: std.mem.Allocator, src: []const i32) ![]i32 {
    const out = try allocator.alloc(i32, src.len);
    errdefer allocator.free(out);
    for (src, out) |s, *d| {
        d.* = s *% 2;
    }
    return out;
}

test "doubleSlice has zero leaks" {
    const alloc = std.testing.allocator;
    const res = try doubleSlice(alloc, &[_]i32{ 1, 2, 3 });
    defer alloc.free(res);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 2, 4, 6 }, res);
}"#,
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

/// Heuristic check whether a coding prompt is specifically asking for Zig.
#[must_use]
pub fn is_zig_prompt(prompt: &str) -> bool {
    const ZIG_HINTS: &[&str] = &[
        "zig", "comptime", "errdefer", "arenaallocator", "multiarraylist",
        "fixedbufferallocator", "std.testing.allocator", "@vector", "@reduce", "@splat",
    ];
    let q = prompt.to_ascii_lowercase();
    if contains_word(&q, "rust") || contains_word(&q, "cargo") || contains_word(&q, "rustc") {
        return false;
    }
    ZIG_HINTS.iter().any(|kw| {
        if kw.contains('@') || kw.contains('.') {
            q.contains(kw)
        } else {
            contains_word(&q, kw)
        }
    })
}

/// Retrieve the top `top_k` most relevant verified Zig patterns for `query` in `<0.1 ms`.
#[must_use]
pub fn retrieve_zig_patterns(query: &str, top_k: usize) -> Vec<&'static ZigPattern> {
    if top_k == 0 {
        return Vec::new();
    }
    let q = query.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static ZigPattern)> = Vec::new();
    for pat in ZIG_PATTERNS {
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

/// Format retrieved Zig patterns as a compact prompt block.
#[must_use]
pub fn format_zig_context(patterns: &[&ZigPattern]) -> String {
    if patterns.is_empty() {
        return String::new();
    }
    let mut out = String::from("Reference verified Zig 0.17.1 pattern (no @panic, no catch unreachable, explicit allocator + defer/errdefer):\n");
    for pat in patterns {
        out.push_str("\n// ");
        out.push_str(pat.title);
        out.push_str("\n```zig\n");
        out.push_str(pat.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_zig_library_patterns_pass_static_audit() {
        assert_eq!(ZIG_PATTERNS.len(), 20);
        for pat in ZIG_PATTERNS {
            let issues = crate::zig_verify::static_zig_audit(pat.code);
            assert_eq!(
                issues,
                Vec::<String>::new(),
                "Zig pattern `{}` failed static audit: {issues:?}",
                pat.id
            );
        }
    }

    #[test]
    fn retrieves_and_detects_zig_prompts() {
        assert!(is_zig_prompt("Write a Zig comptime RingBuffer"));
        assert!(!is_zig_prompt("Write a C++20 std::span function"));

        let s = retrieve_zig_patterns("Write a Zig @Vector SIMD dot product", 1);
        assert_ne!(s, [] as [&ZigPattern; 0]);
        assert_eq!(s[0].id, "simd_vector_dot_f32");

        let e = retrieve_zig_patterns("Zig errdefer allocator cleanup", 1);
        assert_ne!(e, [] as [&ZigPattern; 0]);
        assert_eq!(e[0].id, "errdefer_two_allocs");
    }
}
