//! Verified Java 21+ pattern library covering Data-Oriented Programming, deterministic
//! resource cleanup, Project Loom virtual threads, FFM zero-copy I/O, and concurrent collections.

/// Architectural layer of a Java 21+ pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JavaLayer {
    DataOriented,
    ResourceCleanup,
    VirtualThreads,
    ZeroAllocIoFfm,
    ConcurrentCollections,
}

/// Single verified Java 21+ pattern card.
#[derive(Debug, Clone, Copy)]
pub struct JavaPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: JavaLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// 20 senior Java 21+ patterns audited by `static_java_audit`.
pub const JAVA_PATTERNS: &[JavaPattern] = &[
    // --- Layer 1: Data-Oriented Programming ---
    JavaPattern {
        id: "record_immutable_dto",
        title: "Immutable Java 21 record with compact validation constructor",
        layer: JavaLayer::DataOriented,
        keywords: &["record", "immutable", "dto", "validate", "compact"],
        code: r#"public record TokenBudget(String model, int maxTokens) {
    public TokenBudget {
        if (model == null || model.isBlank()) {
            throw new IllegalArgumentException("model must not be blank");
        }
        if (maxTokens <= 0) {
            throw new IllegalArgumentException("maxTokens must be positive");
        }
    }
}"#,
    },
    JavaPattern {
        id: "sealed_interface_switch",
        title: "Sealed interface with exhaustive Java 21 pattern-matching switch",
        layer: JavaLayer::DataOriented,
        keywords: &["sealed", "switch", "pattern", "matching", "exhaustive", "enum"],
        code: r#"public sealed interface LoadState permits LoadState.Loading, LoadState.Ok, LoadState.Err {
    record Loading() implements LoadState {}
    record Ok(String value) implements LoadState {}
    record Err(String message) implements LoadState {}
}

public final class StateRenderer {
    public static String render(LoadState state) {
        return switch (state) {
            case LoadState.Loading() -> "loading";
            case LoadState.Ok(var value) -> value;
            case LoadState.Err(var message) -> message;
        };
    }
}"#,
    },
    JavaPattern {
        id: "optional_safe_lookup",
        title: "Returning Optional<T> instead of null on lookup misses",
        layer: JavaLayer::DataOriented,
        keywords: &["optional", "null", "lookup", "find", "safe"],
        code: r"import java.util.Map;
import java.util.Optional;

public final class SafeLookup {
    public static <K, V> Optional<V> get(Map<K, V> map, K key) {
        return Optional.ofNullable(map.get(key));
    }
}",
    },
    JavaPattern {
        id: "pattern_match_record_deconstruct",
        title: "Record deconstruction pattern matching with instanceof",
        layer: JavaLayer::DataOriented,
        keywords: &["deconstruct", "record", "instanceof", "pattern", "match"],
        code: r"public record Point(int x, int y) {}

public final class Geometry {
    public static int manhattan(Object obj) {
        if (obj instanceof Point(int x, int y)) {
            return Math.abs(x) + Math.abs(y);
        }
        return 0;
    }
}",
    },
    // --- Layer 2: Deterministic Resource Cleanup ---
    JavaPattern {
        id: "try_with_resources_reader",
        title: "Deterministic file reading via try-with-resources BufferedReader",
        layer: JavaLayer::ResourceCleanup,
        keywords: &["try", "resources", "file", "reader", "close", "leak"],
        code: r"import java.io.BufferedReader;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

public final class LineCounter {
    public static long countLines(Path path) throws IOException {
        try (BufferedReader reader = Files.newBufferedReader(path)) {
            long count = 0;
            while (reader.readLine() != null) {
                count++;
            }
            return count;
        }
    }
}",
    },
    JavaPattern {
        id: "autocloseable_handle",
        title: "AutoCloseable wrapper for deterministic native/resource release",
        layer: JavaLayer::ResourceCleanup,
        keywords: &["autocloseable", "close", "resource", "handle", "raii"],
        code: r"import java.util.concurrent.atomic.AtomicBoolean;

public final class ManagedResource implements AutoCloseable {
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final Runnable onClose;

    public ManagedResource(Runnable onClose) {
        this.onClose = onClose;
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            onClose.run();
        }
    }
}",
    },
    JavaPattern {
        id: "prepared_statement_query",
        title: "Parameterized JDBC PreparedStatement inside try-with-resources",
        layer: JavaLayer::ResourceCleanup,
        keywords: &["sql", "jdbc", "preparedstatement", "injection", "query", "optional"],
        code: r#"import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.Optional;

public final class UserQueries {
    public static Optional<String> findEmail(Connection conn, long userId) throws SQLException {
        String sql = "SELECT email FROM users WHERE id = ?";
        try (PreparedStatement ps = conn.prepareStatement(sql)) {
            ps.setLong(1, userId);
            try (ResultSet rs = ps.executeQuery()) {
                return rs.next() ? Optional.of(rs.getString(1)) : Optional.empty();
            }
        }
    }
}"#,
    },
    JavaPattern {
        id: "stringbuilder_loop_join",
        title: "O(n) String building inside loops using StringBuilder",
        layer: JavaLayer::ResourceCleanup,
        keywords: &["stringbuilder", "loop", "concat", "string", "performance"],
        code: r"import java.util.List;

public final class TextJoin {
    public static String joinCsv(List<String> items) {
        var sb = new StringBuilder(items.size() * 8);
        for (int i = 0; i < items.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append(items.get(i));
        }
        return sb.toString();
    }
}",
    },
    // --- Layer 3: Project Loom Virtual Threads ---
    JavaPattern {
        id: "virtual_thread_executor",
        title: "Project Loom virtual-thread-per-task executor with try-with-resources",
        layer: JavaLayer::VirtualThreads,
        keywords: &["virtual", "thread", "loom", "executor", "concurrent"],
        code: r"import java.util.concurrent.Executors;

public final class LoomRunner {
    public static void runAll(Iterable<Runnable> tasks) {
        try (var exec = Executors.newVirtualThreadPerTaskExecutor()) {
            for (Runnable task : tasks) {
                exec.submit(task);
            }
        }
    }
}",
    },
    JavaPattern {
        id: "virtual_thread_batch_futures",
        title: "Collecting parallel Callable results with virtual threads",
        layer: JavaLayer::VirtualThreads,
        keywords: &["virtual", "future", "callable", "batch", "parallel", "loom"],
        code: r"import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

public final class BatchRunner {
    public static <T> List<Future<T>> submitAll(List<Callable<T>> tasks) throws InterruptedException {
        try (var exec = Executors.newVirtualThreadPerTaskExecutor()) {
            return exec.invokeAll(tasks);
        }
    }
}",
    },
    JavaPattern {
        id: "structured_task_scope_all",
        title: "Structured concurrency fan-out using StructuredTaskScope.ShutdownOnFailure",
        layer: JavaLayer::VirtualThreads,
        keywords: &["structured", "task", "scope", "loom", "parallel", "fanout"],
        code: r#"import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.StructuredTaskScope;

public final class StructuredFanOut {
    public static <A, B> String combine(Callable<A> first, Callable<B> second)
            throws InterruptedException, ExecutionException {
        try (var scope = new StructuredTaskScope.ShutdownOnFailure()) {
            var f1 = scope.fork(first);
            var f2 = scope.fork(second);
            scope.join().throwIfFailed();
            return f1.get() + ":" + f2.get();
        }
    }
}"#,
    },
    JavaPattern {
        id: "reentrant_lock_instead_sync",
        title: "ReentrantLock replacing synchronized to avoid pinning virtual threads",
        layer: JavaLayer::VirtualThreads,
        keywords: &["reentrantlock", "lock", "synchronized", "pinning", "virtual", "thread"],
        code: r"import java.util.concurrent.locks.ReentrantLock;

public final class GuardedBox<T> {
    private final ReentrantLock lock = new ReentrantLock();
    private T value;

    public GuardedBox(T initial) {
        this.value = initial;
    }

    public T getAndSet(T next) {
        lock.lock();
        try {
            T old = value;
            value = next;
            return old;
        } finally {
            lock.unlock();
        }
    }
}",
    },
    // --- Layer 4: Zero-Allocation I/O & FFM API ---
    JavaPattern {
        id: "ffm_arena_confined_alloc",
        title: "Java 21 FFM Arena.ofConfined() zero-overhead native memory allocation",
        layer: JavaLayer::ZeroAllocIoFfm,
        keywords: &["ffm", "arena", "memorysegment", "native", "foreign", "zero", "copy"],
        code: r"import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

public final class NativeArraySum {
    public static float sumF32(float[] input) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment seg = arena.allocateArray(ValueLayout.JAVA_FLOAT, input);
            float total = 0f;
            for (long i = 0; i < input.length; i++) {
                total += seg.getAtIndex(ValueLayout.JAVA_FLOAT, i);
            }
            return total;
        }
    }
}",
    },
    JavaPattern {
        id: "ffm_memory_segment_slice",
        title: "Zero-copy MemorySegment slicing with bounds-checked layout access",
        layer: JavaLayer::ZeroAllocIoFfm,
        keywords: &["memorysegment", "slice", "ffm", "bounds", "zero", "copy"],
        code: r"import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

public final class SegmentSlice {
    public static int readIntAt(MemorySegment seg, long byteOffset) {
        MemorySegment view = seg.asSlice(byteOffset, ValueLayout.JAVA_INT.byteSize());
        return view.get(ValueLayout.JAVA_INT, 0);
    }
}",
    },
    JavaPattern {
        id: "direct_bytebuffer_zero_copy",
        title: "Direct ByteBuffer allocation and slice view for zero-copy I/O",
        layer: JavaLayer::ZeroAllocIoFfm,
        keywords: &["bytebuffer", "direct", "zero", "copy", "io", "buffer"],
        code: r"import java.nio.ByteBuffer;

public final class DirectSlice {
    public static ByteBuffer allocateAndSlice(int bytes, int offset, int length) {
        ByteBuffer direct = ByteBuffer.allocateDirect(bytes);
        return direct.slice(offset, length);
    }
}",
    },
    JavaPattern {
        id: "process_builder_safe_args",
        title: "Safe subprocess execution using ProcessBuilder explicit arg list",
        layer: JavaLayer::ZeroAllocIoFfm,
        keywords: &["processbuilder", "exec", "command", "injection", "safe", "security"],
        code: r#"import java.io.IOException;
import java.util.List;

public final class SafeExec {
    public static int runCommand(List<String> args) throws IOException, InterruptedException {
        if (args.isEmpty()) {
            throw new IllegalArgumentException("args must not be empty");
        }
        ProcessBuilder pb = new ProcessBuilder(args);
        pb.redirectErrorStream(true);
        Process process = pb.start();
        return process.waitFor();
    }
}"#,
    },
    // --- Layer 5: Lock-Free Concurrent Collections & Atomics ---
    JavaPattern {
        id: "concurrent_map_compute_absent",
        title: "Thread-safe lazy cache using ConcurrentHashMap.computeIfAbsent",
        layer: JavaLayer::ConcurrentCollections,
        keywords: &["concurrenthashmap", "cache", "computeifabsent", "thread", "safe", "map"],
        code: r"import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Function;

public final class ConcurrentCache<K, V> {
    private final ConcurrentHashMap<K, V> map = new ConcurrentHashMap<>();

    public V getOrCompute(K key, Function<K, V> loader) {
        return map.computeIfAbsent(key, loader);
    }
}",
    },
    JavaPattern {
        id: "atomic_long_cas_counter",
        title: "Lock-free counter using AtomicLong incrementAndGet",
        layer: JavaLayer::ConcurrentCollections,
        keywords: &["atomiclong", "atomic", "counter", "lockfree", "cas"],
        code: r"import java.util.concurrent.atomic.AtomicLong;

public final class LockFreeCounter {
    private final AtomicLong count = new AtomicLong(0L);

    public long next() {
        return count.incrementAndGet();
    }

    public long current() {
        return count.get();
    }
}",
    },
    JavaPattern {
        id: "long_adder_hot_counter",
        title: "Low-contention high-throughput metrics counter with LongAdder",
        layer: JavaLayer::ConcurrentCollections,
        keywords: &["longadder", "metrics", "counter", "contention", "throughput"],
        code: r"import java.util.concurrent.atomic.LongAdder;

public final class HotMetrics {
    private final LongAdder requests = new LongAdder();

    public void recordRequest() {
        requests.increment();
    }

    public long totalRequests() {
        return requests.sum();
    }
}",
    },
    JavaPattern {
        id: "copy_on_write_listeners",
        title: "Lock-free read-heavy observer list using CopyOnWriteArrayList",
        layer: JavaLayer::ConcurrentCollections,
        keywords: &["copyonwritearraylist", "listener", "observer", "concurrent", "list"],
        code: r"import java.util.concurrent.CopyOnWriteArrayList;

public final class EventBus {
    private final CopyOnWriteArrayList<Runnable> listeners = new CopyOnWriteArrayList<>();

    public void subscribe(Runnable listener) {
        listeners.add(listener);
    }

    public void publish() {
        for (Runnable listener : listeners) {
            listener.run();
        }
    }
}",
    },
];

fn has_word(haystack: &str, word: &str) -> bool {
    let bytes = haystack.as_bytes();
    let wlen = word.len();
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(word) {
        let pos = start + rel;
        let before_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let after_ok = pos + wlen == bytes.len() || !bytes[pos + wlen].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// Returns true when `prompt` asks for Java 21+ / JVM code (never matching `javascript`).
#[must_use]
pub fn is_java_prompt(prompt: &str) -> bool {
    let lower = prompt.to_ascii_lowercase();
    has_word(&lower, "java")
        || lower.contains("javac")
        || lower.contains("virtualthread")
        || lower.contains("structuredtaskscope")
        || lower.contains("memorysegment")
        || lower.contains("concurrenthashmap")
        || lower.contains("longadder")
}

/// Retrieves up to `limit` most relevant Java 21+ patterns for `prompt`.
#[must_use]
pub fn retrieve_java_patterns(prompt: &str, limit: usize) -> Vec<&'static JavaPattern> {
    if limit == 0 {
        return Vec::new();
    }
    let lower = prompt.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static JavaPattern)> = JAVA_PATTERNS
        .iter()
        .filter_map(|p| {
            let mut score = 0usize;
            for kw in p.keywords {
                if lower.contains(kw) {
                    score += if kw.len() >= 6 { 3 } else { 2 };
                }
            }
            if lower.contains(p.id) {
                score += 6;
            }
            (score > 0).then_some((score, p))
        })
        .collect();
    scored.sort_by_key(|a| std::cmp::Reverse(a.0));
    scored.into_iter().take(limit).map(|(_, p)| p).collect()
}

/// Formats retrieved Java 21+ patterns as a compact prompt context block.
#[must_use]
pub fn format_java_context(patterns: &[&JavaPattern]) -> String {
    if patterns.is_empty() {
        return String::new();
    }
    let mut out = String::from("Reference Java 21+ patterns (zero raw Thread, zero return null, try-with-resources):\n");
    for p in patterns {
        out.push_str("\n### ");
        out.push_str(p.title);
        out.push_str("\n```java\n");
        out.push_str(p.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::java_verify::static_java_audit;

    #[test]
    fn all_java_library_patterns_pass_static_audit() {
        assert_eq!(JAVA_PATTERNS.len(), 20);
        for p in JAVA_PATTERNS {
            let issues = static_java_audit(p.code);
            assert!(
                issues.is_empty(),
                "Java KB pattern `{}` failed static_java_audit: {issues:?}",
                p.id
            );
        }
    }

    #[test]
    fn detects_java_without_matching_javascript() {
        assert!(is_java_prompt("Write Java 21 virtual threads"));
        assert!(!is_java_prompt("Write ES2024 JavaScript WeakMap cache"));
    }
}
