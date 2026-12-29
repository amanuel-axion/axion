//! Verified Swift 6 pattern library covering value types/CoW, structured concurrency,
//! and zero-copy C/Rust `.xcframework` FFI bridging.

/// Architectural layer of a Swift 6 pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwiftLayer {
    ValueTypesArc,
    Concurrency,
    FfiBridging,
}

/// Single verified Swift 6 pattern card.
#[derive(Debug, Clone, Copy)]
pub struct SwiftPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: SwiftLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// 18 senior Swift 6 patterns audited by `static_swift_audit`.
pub const SWIFT_PATTERNS: &[SwiftPattern] = &[
    // --- Layer 1: Value Types, Copy-on-Write, Error Handling & ARC ---
    SwiftPattern {
        id: "enum_state_machine",
        title: "Associated-value enum state machine with exhaustive switch",
        layer: SwiftLayer::ValueTypesArc,
        keywords: &["enum", "state", "machine", "loadstate", "switch", "associated", "sendable"],
        code: r#"public enum LoadState<Value: Sendable>: Sendable {
    case idle
    case loading
    case loaded(Value)
    case failed(String)
}

public func describe<Value: Sendable>(_ state: LoadState<Value>) -> String {
    switch state {
    case .idle:
        return "idle"
    case .loading:
        return "loading"
    case .loaded:
        return "loaded"
    case .failed(let message):
        return message
    }
}"#,
    },
    SwiftPattern {
        id: "cow_buffer_struct",
        title: "Copy-on-Write value struct backed by isKnownUniquelyReferenced",
        layer: SwiftLayer::ValueTypesArc,
        keywords: &["cow", "copy", "write", "struct", "buffer", "unique", "reference", "value"],
        code: r"private final class Storage<Element> {
    var items: [Element]
    init(_ items: [Element]) {
        self.items = items
    }
}

public struct CowBuffer<Element> {
    private var storage: Storage<Element>

    public init(_ items: [Element] = []) {
        self.storage = Storage(items)
    }

    public mutating func append(_ element: Element) {
        if !isKnownUniquelyReferenced(&storage) {
            storage = Storage(storage.items)
        }
        storage.items.append(element)
    }

    public var count: Int { storage.items.count }
}",
    },
    SwiftPattern {
        id: "guard_let_safe_parse",
        title: "Safe optional unwrapping with guard let and zero force-unwraps",
        layer: SwiftLayer::ValueTypesArc,
        keywords: &["guard", "optional", "unwrap", "parse", "safe", "nil", "if let"],
        code: r"public func parsePositivePort(raw: String?) -> Int? {
    guard let raw, let port = Int(raw), (1...65535).contains(port) else {
        return nil
    }
    return port
}",
    },
    SwiftPattern {
        id: "result_typed_throws",
        title: "Swift 6 typed throws without untyped NSError or try!",
        layer: SwiftLayer::ValueTypesArc,
        keywords: &["throws", "typed", "error", "result", "catch", "parse"],
        code: r"public enum ParseError: Error, Sendable {
    case emptyInput
    case invalidInteger(String)
}

public func parseCount(_ text: String) throws(ParseError) -> Int {
    guard !text.isEmpty else { throw .emptyInput }
    guard let value = Int(text) else { throw .invalidInteger(text) }
    return value
}",
    },
    SwiftPattern {
        id: "protocol_generic_value",
        title: "Static-dispatch generic function over Sendable value protocol",
        layer: SwiftLayer::ValueTypesArc,
        keywords: &["protocol", "generic", "static", "dispatch", "some", "value"],
        code: r"public protocol IdentifiableValue: Sendable {
    var key: String { get }
}

public func indexByKey<Item: IdentifiableValue>(_ items: [Item]) -> [String: Item] {
    var map: [String: Item] = [:]
    map.reserveCapacity(items.count)
    for item in items {
        map[item.key] = item
    }
    return map
}",
    },
    SwiftPattern {
        id: "arc_weak_self_callback",
        title: "Escaping closure capturing [weak self] to prevent ARC retain cycles",
        layer: SwiftLayer::ValueTypesArc,
        keywords: &["weak", "self", "closure", "arc", "retain", "cycle", "callback", "escaping"],
        code: r"public final class Observer {
    public private(set) var events: Int = 0

    public func register(on trigger: @escaping (@escaping () -> Void) -> Void) {
        trigger { [weak self] in
            guard let self else { return }
            self.events += 1
        }
    }
}",
    },
    // --- Layer 2: Swift 6 Actors & Structured Concurrency ---
    SwiftPattern {
        id: "actor_isolated_cache",
        title: "Data-race-free key-value cache using Swift actor",
        layer: SwiftLayer::Concurrency,
        keywords: &["actor", "cache", "concurrent", "race", "thread", "safe", "isolation"],
        code: r"public actor ValueCache<Key: Hashable & Sendable, Value: Sendable> {
    private var entries: [Key: Value] = [:]

    public func get(_ key: Key) -> Value? {
        entries[key]
    }

    public func set(_ value: Value, for key: Key) {
        entries[key] = value
    }
}",
    },
    SwiftPattern {
        id: "task_group_fanout",
        title: "Structured parallel fan-out with withThrowingTaskGroup",
        layer: SwiftLayer::Concurrency,
        keywords: &["taskgroup", "group", "parallel", "fanout", "async", "await", "structured"],
        code: r"public func mapConcurrent<Input: Sendable, Output: Sendable>(
    _ inputs: [Input],
    operation: @escaping @Sendable (Input) async throws -> Output
) async throws -> [Output] {
    try await withThrowingTaskGroup(of: (Int, Output).self) { group in
        for (index, item) in inputs.enumerated() {
            group.addTask {
                (index, try await operation(item))
            }
        }
        var results = Array<Output?>(repeating: nil, count: inputs.count)
        for try await (index, value) in group {
            results[index] = value
        }
        return results.compactMap { $0 }
    }
}",
    },
    SwiftPattern {
        id: "async_let_parallel",
        title: "Parallel child tasks using structured async let bindings",
        layer: SwiftLayer::Concurrency,
        keywords: &["async", "let", "parallel", "await", "structured", "concurrent"],
        code: r"public func fetchSummary(
    loadUsers: @Sendable () async -> Int,
    loadJobs: @Sendable () async -> Int
) async -> (users: Int, jobs: Int) {
    async let users = loadUsers()
    async let jobs = loadJobs()
    return await (users: users, jobs: jobs)
}",
    },
    SwiftPattern {
        id: "async_stream_continuation",
        title: "Backpressure-friendly AsyncStream with explicit onTermination cleanup",
        layer: SwiftLayer::Concurrency,
        keywords: &["asyncstream", "stream", "continuation", "termination", "events", "async"],
        code: r"public func makeTickerStream(values: [Int]) -> AsyncStream<Int> {
    AsyncStream { continuation in
        let task = Task {
            for value in values {
                if Task.isCancelled { break }
                continuation.yield(value)
            }
            continuation.finish()
        }
        continuation.onTermination = { _ in
            task.cancel()
        }
    }
}",
    },
    SwiftPattern {
        id: "main_actor_view_model",
        title: "@MainActor state isolation without @unchecked Sendable",
        layer: SwiftLayer::Concurrency,
        keywords: &["mainactor", "ui", "viewmodel", "state", "sendable", "concurrency"],
        code: r#"@MainActor
public final class StatusModel {
    public private(set) var status: String = "ready"

    public func update(_ next: String) {
        status = next
    }
}"#,
    },
    SwiftPattern {
        id: "task_cancellation_check",
        title: "Cooperative cancellation inside long-running async loops",
        layer: SwiftLayer::Concurrency,
        keywords: &["cancel", "cancellation", "task", "loop", "cooperative", "async"],
        code: r"public func sumWithCancellation(_ values: [Int]) async throws -> Int {
    var total = 0
    for value in values {
        try Task.checkCancellation()
        total += value
    }
    return total
}",
    },
    // --- Layer 3: C / Rust FFI Bridging & Axion .xcframework ---
    SwiftPattern {
        id: "ffi_unsafe_buffer_read",
        title: "Zero-copy UnsafeBufferPointer slice bridge into Rust/C ABI",
        layer: SwiftLayer::FfiBridging,
        keywords: &["ffi", "rust", "c", "xcframework", "unsafebufferpointer", "zero", "copy", "pointer"],
        code: r"public func callWithReadOnlySlice<R>(
    _ values: [Float],
    _ body: (UnsafePointer<Float>, Int) -> R
) -> R {
    values.withUnsafeBufferPointer { buffer in
        guard let base = buffer.baseAddress else {
            return body(UnsafePointer<Float>.init(bitPattern: 4) ?? UnsafePointer(bitPattern: 8), 0)
        }
        return body(base, buffer.count)
    }
}",
    },
    SwiftPattern {
        id: "ffi_with_unsafe_bytes",
        title: "Zero-copy withUnsafeBytes tensor buffer view for Axion FFI",
        layer: SwiftLayer::FfiBridging,
        keywords: &["ffi", "withunsafebytes", "bytes", "tensor", "data", "rust", "xcframework"],
        code: r"public func checksumBytes(_ bytes: [UInt8]) -> UInt64 {
    bytes.withUnsafeBytes { raw in
        var hash: UInt64 = 14_695_981_039_346_656_037
        for byte in raw {
            hash ^= UInt64(byte)
            hash = hash &* 1_099_511_628_211
        }
        return hash
    }
}",
    },
    SwiftPattern {
        id: "ffi_cdecl_export",
        title: "Bounds-checked @_cdecl entrypoint bridging Swift to C/Rust",
        layer: SwiftLayer::FfiBridging,
        keywords: &["cdecl", "ffi", "abi", "export", "c", "rust", "bridge"],
        code: r#"@_cdecl("axion_swift_sum_f32")
public func axionSwiftSumF32(_ ptr: UnsafePointer<Float>?, _ len: Int) -> Float {
    guard let ptr, len > 0 else { return 0 }
    let buffer = UnsafeBufferPointer(start: ptr, count: len)
    var total: Float = 0
    for value in buffer {
        total += value
    }
    return total
}"#,
    },
    SwiftPattern {
        id: "ffi_opaque_handle_raii",
        title: "RAII wrapper around an OpaquePointer Rust handle with deinit cleanup",
        layer: SwiftLayer::FfiBridging,
        keywords: &["opaque", "handle", "raii", "deinit", "ffi", "rust", "pointer", "xcframework"],
        code: r"public final class NativeHandle {
    private let raw: OpaquePointer
    private let destroy: (OpaquePointer) -> Void

    public init(raw: OpaquePointer, destroy: @escaping (OpaquePointer) -> Void) {
        self.raw = raw
        self.destroy = destroy
    }

    public func withPointer<R>(_ body: (OpaquePointer) -> R) -> R {
        body(raw)
    }

    deinit {
        destroy(raw)
    }
}",
    },
    SwiftPattern {
        id: "ffi_cstring_bridge",
        title: "Safe UTF-8 C string bridging via withCString without force-unwraps",
        layer: SwiftLayer::FfiBridging,
        keywords: &["cstring", "utf8", "ffi", "string", "bridge", "c", "rust"],
        code: r"public func cStringLength(_ text: String) -> Int {
    text.withCString { cPtr in
        var len = 0
        while cPtr[len] != 0 {
            len += 1
        }
        return len
    }
}",
    },
    SwiftPattern {
        id: "ffi_error_status_decode",
        title: "Decoding C/Rust Int32 ABI status codes into typed Swift errors",
        layer: SwiftLayer::FfiBridging,
        keywords: &["status", "code", "ffi", "error", "abi", "rust", "int32", "decode"],
        code: r"public enum FfiError: Error, Sendable {
    case invalidInput
    case outOfMemory
    case unknown(Int32)
}

public func checkStatus(_ code: Int32) throws(FfiError) {
    switch code {
    case 0:
        return
    case 1:
        throw .invalidInput
    case 2:
        throw .outOfMemory
    default:
        throw .unknown(code)
    }
}",
    },
];

/// Returns true when `prompt` asks for Swift code or Swift 6 concurrency/FFI patterns.
#[must_use]
pub fn is_swift_prompt(prompt: &str) -> bool {
    let lower = prompt.to_ascii_lowercase();
    lower.contains("swift")
        || lower.contains("xcframework")
        || lower.contains("@_cdecl")
        || lower.contains("@mainactor")
        || lower.contains("taskgroup")
        || lower.contains("weak self")
        || lower.contains("unsafe buffer pointer")
        || lower.contains("withunsafebytes")
}

/// Retrieves up to `limit` most relevant Swift 6 patterns for `prompt`.
#[must_use]
pub fn retrieve_swift_patterns(prompt: &str, limit: usize) -> Vec<&'static SwiftPattern> {
    if limit == 0 {
        return Vec::new();
    }
    let lower = prompt.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static SwiftPattern)> = SWIFT_PATTERNS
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

/// Formats retrieved Swift 6 patterns as a compact prompt context block.
#[must_use]
pub fn format_swift_context(patterns: &[&SwiftPattern]) -> String {
    if patterns.is_empty() {
        return String::new();
    }
    let mut out = String::from("Reference Swift 6 patterns (strict safety, zero force-unwrap):\n");
    for p in patterns {
        out.push_str("\n### ");
        out.push_str(p.title);
        out.push_str("\n```swift\n");
        out.push_str(p.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::swift_verify::static_swift_audit;

    #[test]
    fn all_swift_library_patterns_pass_static_audit() {
        assert_eq!(SWIFT_PATTERNS.len(), 18);
        for p in SWIFT_PATTERNS {
            let issues = static_swift_audit(p.code);
            assert!(
                issues.is_empty(),
                "Swift KB pattern `{}` failed static_swift_audit: {issues:?}",
                p.id
            );
        }
    }

    #[test]
    fn retrieves_actor_and_ffi_patterns_by_keyword() {
        let actor_hits = retrieve_swift_patterns("Write a Swift actor cache", 2);
        assert!(actor_hits.iter().any(|p| p.id == "actor_isolated_cache"));

        let ffi_hits =
            retrieve_swift_patterns("Write a Swift @_cdecl xcframework FFI bridge", 2);
        assert!(ffi_hits.iter().any(|p| p.id == "ffi_cdecl_export"));
    }
}
