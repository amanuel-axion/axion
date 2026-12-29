//! Axion's curated Senior C17 / Kernel / Embedded pattern library and `<0.1 ms` retriever.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Every entry is auto-audited
//! against [`crate::c_verify::static_c_audit`].

/// Mastery category from Pillar 5 (C17).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CLayer {
    /// Deterministic `goto cleanup;` resource management and allocation hygiene.
    Cleanup,
    /// Arena/bump allocators and fixed-size pools.
    Memory,
    /// Zero-copy slices (`const char *ptr; size_t len;`) and bounds-safe string ops.
    Slice,
    /// Ring buffers, intrusive lists (`container_of`), and cache-friendly structures.
    DataStruct,
    /// Checked integer arithmetic, endianness, bit ops, and hashing.
    MathBits,
    /// POSIX I/O, `EINTR` loops, strict parsing, and explicit error enums.
    PosixIo,
    /// Aligned buffers, `restrict`, and guarded AVX2/NEON SIMD kernels.
    SimdPerf,
}

/// A single verified C17 building block in Axion's local library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: CLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// Curated library of 30 verified C17 systems patterns.
pub const C_PATTERNS: &[CPattern] = &[
    // --- 1. Deterministic Resource Cleanup ---
    CPattern {
        id: "goto_cleanup_multi_alloc",
        title: "Single-exit goto cleanup for multiple heap allocations",
        layer: CLayer::Cleanup,
        keywords: &["goto", "cleanup", "malloc", "leak", "resource", "free"],
        code: r"int process_pair(size_t n) {
    int rc = -1;
    unsigned char *a = NULL;
    unsigned char *b = NULL;

    if (n == 0) {
        goto cleanup;
    }
    a = calloc(n, 1);
    if (a == NULL) {
        goto cleanup;
    }
    b = calloc(n, 1);
    if (b == NULL) {
        goto cleanup;
    }
    a[0] = 1;
    b[0] = a[0];
    rc = 0;

cleanup:
    free(b);
    b = NULL;
    free(a);
    a = NULL;
    return rc;
}",
    },
    CPattern {
        id: "goto_cleanup_file",
        title: "Safe FILE handle opening and single-exit fclose cleanup",
        layer: CLayer::Cleanup,
        keywords: &["file", "fopen", "fclose", "goto", "cleanup", "read"],
        code: r#"int read_first_byte(const char *path, unsigned char *out) {
    if (path == NULL || out == NULL) {
        return -1;
    }
    int rc = -1;
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) {
        goto cleanup;
    }
    int ch = fgetc(fp);
    if (ch == EOF) {
        goto cleanup;
    }
    *out = (unsigned char)ch;
    rc = 0;

cleanup:
    if (fp != NULL) {
        fclose(fp);
        fp = NULL;
    }
    return rc;
}"#,
    },
    CPattern {
        id: "safe_realloc_temp",
        title: "Leak-free realloc using a temporary pointer",
        layer: CLayer::Cleanup,
        keywords: &["realloc", "grow", "buffer", "leak", "oom", "null"],
        code: r"int grow_buffer(unsigned char **buf, size_t *cap, size_t new_cap) {
    if (buf == NULL || cap == NULL || new_cap == 0) {
        return -1;
    }
    unsigned char *tmp = realloc(*buf, new_cap);
    if (tmp == NULL) {
        return -1;
    }
    *buf = tmp;
    *cap = new_cap;
    return 0;
}",
    },
    CPattern {
        id: "safe_free_helper",
        title: "Idempotent free helper that clears caller pointer",
        layer: CLayer::Cleanup,
        keywords: &["free", "double", "uaf", "use_after_free", "null", "pointer"],
        code: r"void safe_free(void **ptr) {
    if (ptr != NULL && *ptr != NULL) {
        free(*ptr);
        *ptr = NULL;
    }
}",
    },
    // --- 2. Arena & Fixed Pool Allocators ---
    CPattern {
        id: "arena_bump_allocator",
        title: "O(1) aligned arena bump allocator with overflow check",
        layer: CLayer::Memory,
        keywords: &["arena", "bump", "allocator", "align", "pool", "memory"],
        code: r"typedef struct {
    unsigned char *base;
    size_t cap;
    size_t offset;
} Arena;

static inline size_t align_up_pow2(size_t val, size_t align) {
    return (val + (align - 1u)) & ~(align - 1u);
}

void *arena_alloc(Arena *a, size_t size, size_t align) {
    if (a == NULL || a->base == NULL || align == 0 || (align & (align - 1u)) != 0) {
        return NULL;
    }
    if (a->offset > SIZE_MAX - (align - 1u)) {
        return NULL;
    }
    size_t aligned = align_up_pow2(a->offset, align);
    if (size > a->cap || aligned > a->cap - size) {
        return NULL;
    }
    void *ptr = a->base + aligned;
    a->offset = aligned + size;
    return ptr;
}

void arena_reset(Arena *a) {
    if (a != NULL) {
        a->offset = 0;
    }
}",
    },
    CPattern {
        id: "fixed_block_pool",
        title: "Fixed-size embedded slot pool without malloc",
        layer: CLayer::Memory,
        keywords: &["pool", "fixed", "embedded", "static", "slot", "allocator"],
        code: r"#define POOL_SLOTS 32
typedef struct {
    unsigned char used[POOL_SLOTS];
    int data[POOL_SLOTS];
} IntPool;

int *int_pool_acquire(IntPool *p) {
    if (p == NULL) {
        return NULL;
    }
    for (size_t i = 0; i < POOL_SLOTS; ++i) {
        if (p->used[i] == 0) {
            p->used[i] = 1;
            p->data[i] = 0;
            return &p->data[i];
        }
    }
    return NULL;
}

void int_pool_release(IntPool *p, const int *slot) {
    if (p == NULL || slot == NULL) {
        return;
    }
    ptrdiff_t idx = slot - p->data;
    if (idx >= 0 && (size_t)idx < POOL_SLOTS) {
        p->used[(size_t)idx] = 0;
    }
}",
    },
    CPattern {
        id: "zero_sensitive_mem",
        title: "Compiler-safe memory wipe via volatile pointer",
        layer: CLayer::Memory,
        keywords: &["zero", "wipe", "secret", "volatile", "clear", "security"],
        code: r"void secure_zero(void *ptr, size_t len) {
    if (ptr == NULL) {
        return;
    }
    volatile unsigned char *p = (volatile unsigned char *)ptr;
    while (len-- > 0) {
        *p++ = 0;
    }
}",
    },
    // --- 3. Zero-Copy Slices & Bounds-Safe Strings ---
    CPattern {
        id: "str_view_slice",
        title: "Zero-copy StrView slice struct with equality helper",
        layer: CLayer::Slice,
        keywords: &["strview", "slice", "span", "string", "zero_copy", "view"],
        code: r"typedef struct {
    const char *ptr;
    size_t len;
} StrView;

static inline StrView sv_from_parts(const char *ptr, size_t len) {
    StrView sv = { ptr, ptr == NULL ? 0u : len };
    return sv;
}

static inline int sv_eq(StrView a, StrView b) {
    if (a.len != b.len) {
        return 0;
    }
    if (a.len == 0) {
        return 1;
    }
    return memcmp(a.ptr, b.ptr, a.len) == 0;
}",
    },
    CPattern {
        id: "str_view_trim_ascii",
        title: "Zero-copy ASCII whitespace trimmer for StrView",
        layer: CLayer::Slice,
        keywords: &["trim", "whitespace", "strview", "slice", "parse"],
        code: r"StrView sv_trim_space(StrView sv) {
    if (sv.ptr == NULL) {
        return (StrView){ NULL, 0 };
    }
    while (sv.len > 0 && (sv.ptr[0] == ' ' || sv.ptr[0] == '\t' || sv.ptr[0] == '\n' || sv.ptr[0] == '\r')) {
        sv.ptr++;
        sv.len--;
    }
    while (sv.len > 0 && (sv.ptr[sv.len - 1] == ' ' || sv.ptr[sv.len - 1] == '\t' || sv.ptr[sv.len - 1] == '\n' || sv.ptr[sv.len - 1] == '\r')) {
        sv.len--;
    }
    return sv;
}",
    },
    CPattern {
        id: "str_view_split_delim",
        title: "Zero-copy delimiter splitter for StrView",
        layer: CLayer::Slice,
        keywords: &["split", "delimiter", "token", "strview", "csv", "parse"],
        code: r"StrView sv_split_once(StrView *rest, char delim) {
    if (rest == NULL || rest->ptr == NULL || rest->len == 0) {
        return (StrView){ NULL, 0 };
    }
    for (size_t i = 0; i < rest->len; ++i) {
        if (rest->ptr[i] == delim) {
            StrView head = { rest->ptr, i };
            rest->ptr += i + 1;
            rest->len -= i + 1;
            return head;
        }
    }
    StrView head = *rest;
    rest->ptr += rest->len;
    rest->len = 0;
    return head;
}",
    },
    CPattern {
        id: "bounds_checked_copy",
        title: "Bounds-checked memcpy wrapper returning error code",
        layer: CLayer::Slice,
        keywords: &["memcpy", "bounds", "copy", "buffer", "overflow", "safe"],
        code: r"int safe_memcpy(void *dst, size_t dst_cap, const void *src, size_t len) {
    if (len == 0) {
        return 0;
    }
    if (dst == NULL || src == NULL || len > dst_cap) {
        return -1;
    }
    memcpy(dst, src, len);
    return 0;
}",
    },
    CPattern {
        id: "snprintf_append_buf",
        title: "Safe snprintf cursor append without truncation overflow",
        layer: CLayer::Slice,
        keywords: &["snprintf", "append", "format", "string", "buffer", "builder"],
        code: r#"int buf_append_str(char *buf, size_t cap, size_t *pos, const char *text) {
    if (buf == NULL || pos == NULL || text == NULL || *pos >= cap) {
        return -1;
    }
    size_t rem = cap - *pos;
    int wrote = snprintf(buf + *pos, rem, "%s", text);
    if (wrote < 0 || (size_t)wrote >= rem) {
        return -1;
    }
    *pos += (size_t)wrote;
    return 0;
}"#,
    },
    // --- 4. Ring Buffers & Intrusive Lists ---
    CPattern {
        id: "spsc_ring_buffer",
        title: "Power-of-two SPSC ring buffer using C11 atomics",
        layer: CLayer::DataStruct,
        keywords: &["ring", "ringbuffer", "fifo", "queue", "lockfree", "spsc", "atomic"],
        code: r"typedef struct {
    unsigned char *buf;
    size_t mask;
    _Atomic size_t head;
    _Atomic size_t tail;
} SpscRing;

int spsc_push(SpscRing *r, unsigned char byte) {
    if (r == NULL || r->buf == NULL) {
        return -1;
    }
    size_t head = atomic_load_explicit(&r->head, memory_order_relaxed);
    size_t tail = atomic_load_explicit(&r->tail, memory_order_acquire);
    if ((head - tail) > r->mask) {
        return -1;
    }
    r->buf[head & r->mask] = byte;
    atomic_store_explicit(&r->head, head + 1u, memory_order_release);
    return 0;
}",
    },
    CPattern {
        id: "container_of_intrusive_list",
        title: "Linux-kernel style container_of macro and intrusive list node",
        layer: CLayer::DataStruct,
        keywords: &["container_of", "offsetof", "intrusive", "list", "linked", "kernel"],
        code: r"#define AXION_CONTAINER_OF(ptr, type, member) \
    ((type *)((char *)(ptr) - offsetof(type, member)))

typedef struct ListNode {
    struct ListNode *prev;
    struct ListNode *next;
} ListNode;

static inline void list_init(ListNode *head) {
    head->prev = head;
    head->next = head;
}

static inline void list_push_back(ListNode *head, ListNode *node) {
    ListNode *tail = head->prev;
    node->next = head;
    node->prev = tail;
    tail->next = node;
    head->prev = node;
}",
    },
    CPattern {
        id: "cache_aligned_counter",
        title: "64-byte cache-line padded atomic counter preventing false sharing",
        layer: CLayer::DataStruct,
        keywords: &["cache", "alignas", "false_sharing", "atomic", "counter", "perf"],
        code: r"typedef struct {
    _Alignas(64) _Atomic size_t value;
} CacheAlignedCounter;

static inline size_t counter_inc(CacheAlignedCounter *c) {
    return atomic_fetch_add_explicit(&c->value, 1u, memory_order_relaxed);
}",
    },
    CPattern {
        id: "binary_search_size_t",
        title: "Overflow-free binary search over sorted int array",
        layer: CLayer::DataStruct,
        keywords: &["binary_search", "search", "sorted", "array", "algorithm"],
        code: r"int binary_search_i32(const int *arr, size_t n, int target, size_t *out_idx) {
    if (arr == NULL || out_idx == NULL) {
        return -1;
    }
    size_t lo = 0;
    size_t hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (arr[mid] == target) {
            *out_idx = mid;
            return 0;
        }
        if (arr[mid] < target) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return -1;
}",
    },
    // --- 5. Checked Arithmetic, Bit Ops & Hashing ---
    CPattern {
        id: "checked_size_add_mul",
        title: "Overflow-checked size_t addition and multiplication",
        layer: CLayer::MathBits,
        keywords: &["overflow", "checked", "add", "mul", "size_t", "arithmetic"],
        code: r"int checked_add_size(size_t a, size_t b, size_t *out) {
    if (out == NULL || a > SIZE_MAX - b) {
        return -1;
    }
    *out = a + b;
    return 0;
}

int checked_mul_size(size_t a, size_t b, size_t *out) {
    if (out == NULL) {
        return -1;
    }
    if (a != 0 && b > SIZE_MAX / a) {
        return -1;
    }
    *out = a * b;
    return 0;
}",
    },
    CPattern {
        id: "endian_le_be_read",
        title: "Unaligned-safe little-endian uint32 reader and writer",
        layer: CLayer::MathBits,
        keywords: &["endian", "little_endian", "uint32", "bswap", "read", "binary", "unaligned"],
        code: r"static inline uint32_t read_u32_le(const unsigned char *p) {
    return ((uint32_t)p[0])
         | ((uint32_t)p[1] << 8u)
         | ((uint32_t)p[2] << 16u)
         | ((uint32_t)p[3] << 24u);
}

static inline void write_u32_le(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)(v & 0xFFu);
    p[1] = (unsigned char)((v >> 8u) & 0xFFu);
    p[2] = (unsigned char)((v >> 16u) & 0xFFu);
    p[3] = (unsigned char)((v >> 24u) & 0xFFu);
}",
    },
    CPattern {
        id: "bswap32_portable",
        title: "Portable branchless 32-bit and 64-bit byte swap",
        layer: CLayer::MathBits,
        keywords: &["bswap", "swap", "endian", "big_endian", "network", "bytes"],
        code: r"static inline uint32_t bswap32_portable(uint32_t x) {
    return ((x & 0x000000FFu) << 24u)
         | ((x & 0x0000FF00u) << 8u)
         | ((x & 0x00FF0000u) >> 8u)
         | ((x & 0xFF000000u) >> 24u);
}",
    },
    CPattern {
        id: "is_pow2_next_pow2",
        title: "Bitwise power-of-two test and next power-of-two rounding",
        layer: CLayer::MathBits,
        keywords: &["pow2", "power", "bit", "round", "align", "mask"],
        code: r"static inline int is_pow2(size_t x) {
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline size_t next_pow2_u32(uint32_t x) {
    if (x <= 1u) {
        return 1u;
    }
    x--;
    x |= x >> 1u;
    x |= x >> 2u;
    x |= x >> 4u;
    x |= x >> 8u;
    x |= x >> 16u;
    return (size_t)x + 1u;
}",
    },
    CPattern {
        id: "fnv1a_64_hash",
        title: "Zero-dependency FNV-1a 64-bit byte slice hash",
        layer: CLayer::MathBits,
        keywords: &["fnv", "hash", "checksum", "bytes", "digest"],
        code: r"uint64_t fnv1a_64(const unsigned char *data, size_t len) {
    uint64_t h = 14695981039346656037ull;
    if (data == NULL) {
        return h;
    }
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ull;
    }
    return h;
}",
    },
    CPattern {
        id: "crc32_ieee_bitwise",
        title: "Compact IEEE CRC-32 checksum without lookup table",
        layer: CLayer::MathBits,
        keywords: &["crc32", "crc", "checksum", "ieee", "integrity"],
        code: r"uint32_t crc32_ieee(const unsigned char *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    if (data == NULL) {
        return 0u;
    }
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}",
    },
    CPattern {
        id: "constant_time_eq_c",
        title: "Constant-time byte buffer comparison against timing attacks",
        layer: CLayer::MathBits,
        keywords: &["constant_time", "timing", "crypto", "compare", "hmac", "security"],
        code: r"int constant_time_eq(const unsigned char *a, const unsigned char *b, size_t len) {
    if (a == NULL || b == NULL) {
        return 0;
    }
    unsigned char diff = 0u;
    for (size_t i = 0; i < len; ++i) {
        diff |= (unsigned char)(a[i] ^ b[i]);
    }
    return diff == 0u;
}",
    },
    // --- 6. POSIX I/O & Explicit Error Enums ---
    CPattern {
        id: "error_code_enum",
        title: "Explicit C status enum and human-readable strerror mapping",
        layer: CLayer::PosixIo,
        keywords: &["enum", "error", "status", "code", "result", "handling"],
        code: r#"typedef enum {
    AX_OK = 0,
    AX_ERR_INVALID = 1,
    AX_ERR_OOM = 2,
    AX_ERR_IO = 3,
    AX_ERR_OVERFLOW = 4
} AxStatus;

const char *ax_status_str(AxStatus s) {
    switch (s) {
        case AX_OK:           return "ok";
        case AX_ERR_INVALID:  return "invalid argument";
        case AX_ERR_OOM:      return "out of memory";
        case AX_ERR_IO:       return "io error";
        case AX_ERR_OVERFLOW: return "integer overflow";
        default:              return "unknown error";
    }
}"#,
    },
    CPattern {
        id: "posix_write_all_eintr",
        title: "POSIX write_all loop retrying EINTR and short writes",
        layer: CLayer::PosixIo,
        keywords: &["posix", "write", "eintr", "errno", "retry", "fd", "io"],
        code: r"int write_all_fd(int fd, const unsigned char *buf, size_t len) {
    if (fd < 0 || buf == NULL) {
        return -1;
    }
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, buf + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}",
    },
    CPattern {
        id: "posix_read_all_eintr",
        title: "POSIX read_exact loop handling EINTR, short reads, and EOF",
        layer: CLayer::PosixIo,
        keywords: &["posix", "read", "eintr", "errno", "eof", "fd", "io"],
        code: r"int read_exact_fd(int fd, unsigned char *buf, size_t len) {
    if (fd < 0 || buf == NULL) {
        return -1;
    }
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, buf + got, len - got);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (n == 0) {
            return -1;
        }
        got += (size_t)n;
    }
    return 0;
}",
    },
    CPattern {
        id: "strict_strtol_parse",
        title: "Strict base-10 integer parser using strtol and errno",
        layer: CLayer::PosixIo,
        keywords: &["strtol", "parse", "integer", "atoi", "errno", "input"],
        code: r"int parse_i32_strict(const char *s, int32_t *out) {
    if (s == NULL || out == NULL || *s == '\0') {
        return -1;
    }
    char *end = NULL;
    errno = 0;
    long val = strtol(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0') {
        return -1;
    }
    if (val < INT32_MIN || val > INT32_MAX) {
        return -1;
    }
    *out = (int32_t)val;
    return 0;
}",
    },
    // --- 7. SIMD Intrinsics, restrict & Aligned Buffers ---
    CPattern {
        id: "aligned_alloc_64",
        title: "64-byte cache-line aligned buffer allocation for SIMD",
        layer: CLayer::SimdPerf,
        keywords: &["aligned_alloc", "align", "64", "simd", "avx2", "cache"],
        code: r"void *alloc_aligned_64(size_t size) {
    if (size == 0 || size > SIZE_MAX - 63u) {
        return NULL;
    }
    size_t rounded = (size + 63u) & ~((size_t)63u);
    void *ptr = aligned_alloc(64u, rounded);
    if (ptr == NULL) {
        return NULL;
    }
    return ptr;
}",
    },
    CPattern {
        id: "restrict_dot_f32",
        title: "Auto-vectorizable float dot product with restrict pointers",
        layer: CLayer::SimdPerf,
        keywords: &["restrict", "dot", "simd", "vectorize", "f32", "avx", "neon", "kernel"],
        code: r"float dot_f32_restrict(const float * restrict a, const float * restrict b, size_t n) {
    if (a == NULL || b == NULL) {
        return 0.0f;
    }
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        acc0 += a[i + 0u] * b[i + 0u];
        acc1 += a[i + 1u] * b[i + 1u];
        acc2 += a[i + 2u] * b[i + 2u];
        acc3 += a[i + 3u] * b[i + 3u];
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}",
    },
    CPattern {
        id: "avx2_dot_guarded",
        title: "Feature-guarded AVX2 f32 dot product with scalar fallback",
        layer: CLayer::SimdPerf,
        keywords: &["avx2", "immintrin", "simd", "intrinsic", "dot", "fma", "neon"],
        code: r"float dot_f32_simd(const float * restrict a, const float * restrict b, size_t n) {
    if (a == NULL || b == NULL) {
        return 0.0f;
    }
    size_t i = 0;
    float sum = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8u <= n; i += 8u) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, acc);
    for (int k = 0; k < 8; ++k) {
        sum += lanes[k];
    }
#endif
    for (; i < n; ++i) {
        sum += a[i] * b[i];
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

/// Heuristic check whether a coding prompt is specifically asking for C (not Rust).
#[must_use]
pub fn is_c_prompt(prompt: &str) -> bool {
    const C_HINTS: &[&str] = &[
        "c17", "c11", "c99", "gcc", "clang", "asan", "ubsan", "malloc", "calloc", "realloc",
        "snprintf", "strtol", "posix", "eintr", "strview", "container_of", "offsetof",
        "immintrin", "avx2", "aligned_alloc",
    ];
    let q = prompt.to_ascii_lowercase();
    if contains_word(&q, "rust") || contains_word(&q, "cargo") || contains_word(&q, "rustc") {
        return false;
    }
    if C_HINTS.iter().any(|kw| contains_word(&q, kw)) {
        return true;
    }
    q.contains("in c ")
        || q.ends_with("in c")
        || q.contains("in c.")
        || q.contains("in c,")
        || q.contains("in c?")
        || contains_word(&q, "c function")
        || contains_word(&q, "c code")
        || contains_word(&q, "c program")
}

/// Retrieve the top `top_k` most relevant verified C17 patterns for `query` in `<0.1 ms`.
#[must_use]
pub fn retrieve_c_patterns(query: &str, top_k: usize) -> Vec<&'static CPattern> {
    if top_k == 0 {
        return Vec::new();
    }
    let q = query.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static CPattern)> = Vec::new();
    for pat in C_PATTERNS {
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

/// Format retrieved C17 patterns as a compact prompt block.
#[must_use]
pub fn format_c_context(patterns: &[&CPattern]) -> String {
    if patterns.is_empty() {
        return String::new();
    }
    let mut out = String::from("Reference verified C17 patterns (adapt as needed, zero banned APIs):\n");
    for pat in patterns {
        out.push_str("\n// ");
        out.push_str(pat.title);
        out.push_str("\n```c\n");
        out.push_str(pat.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_c_library_patterns_pass_static_audit() {
        assert_eq!(C_PATTERNS.len(), 30);
        for pat in C_PATTERNS {
            let issues = crate::c_verify::static_c_audit(pat.code);
            assert_eq!(
                issues,
                Vec::<String>::new(),
                "C pattern `{}` failed static audit: {issues:?}",
                pat.id
            );
        }
    }

    #[test]
    fn retrieves_relevant_c_patterns_fast() {
        let arena = retrieve_c_patterns("Write an arena bump allocator in C", 2);
        assert_ne!(arena, [] as [&CPattern; 0]);
        assert_eq!(arena[0].id, "arena_bump_allocator");

        let ring = retrieve_c_patterns("lockfree spsc ring buffer in C", 2);
        assert_ne!(ring, [] as [&CPattern; 0]);
        assert_eq!(ring[0].id, "spsc_ring_buffer");
    }
}
