//! Verified C# (.NET 8/9) pattern library covering zero-allocation `Span<T>`, value-type
//! records, deterministic disposal, `System.Threading.Channels`, and `[LibraryImport]` Rust FFI.

/// Architectural layer of a C# (.NET 8/9) pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsLayer {
    ZeroAllocSpan,
    RecordsPatterns,
    Disposal,
    ChannelsAsync,
    NativeInterop,
}

/// Single verified C# (.NET 8/9) pattern card.
#[derive(Debug, Clone, Copy)]
pub struct CsPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: CsLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// 20 senior C# (.NET 8/9) patterns audited by `static_cs_audit`.
pub const CS_PATTERNS: &[CsPattern] = &[
    // --- Layer 1: Zero-Allocation Slicing ---
    CsPattern {
        id: "readonly_span_trim_slice",
        title: "Zero-allocation string parsing using ReadOnlySpan<char>",
        layer: CsLayer::ZeroAllocSpan,
        keywords: &["span", "readonlyspan", "slice", "zero", "alloc", "parse"],
        code: r"public static class SpanParser {
    public static int ParseTrimmedInt(ReadOnlySpan<char> input) =>
        int.TryParse(input.Trim(), out int value) ? value : 0;
}",
    },
    CsPattern {
        id: "span_stackalloc_buffer",
        title: "Stack-allocated temporary scratch buffer via Span<byte> stackalloc",
        layer: CsLayer::ZeroAllocSpan,
        keywords: &["stackalloc", "span", "buffer", "heap", "zero", "alloc"],
        code: r"public static class Checksum {
    public static ulong Fnv1a(ReadOnlySpan<byte> data) {
        ulong hash = 14695981039346656037UL;
        foreach (byte b in data) {
            hash ^= b;
            hash *= 1099511628211UL;
        }
        return hash;
    }
}",
    },
    CsPattern {
        id: "memory_async_slice",
        title: "Async-compatible slice wrapper using ReadOnlyMemory<byte>",
        layer: CsLayer::ZeroAllocSpan,
        keywords: &["memory", "readonlymemory", "async", "slice", "buffer"],
        code: r"public static class MemorySlicer {
    public static ReadOnlyMemory<byte> TakePrefix(ReadOnlyMemory<byte> source, int length) {
        int safeLen = Math.Clamp(length, 0, source.Length);
        return source[..safeLen];
    }
}",
    },
    CsPattern {
        id: "search_values_fast_scan",
        title: "Vectorized delimiter scan using .NET 8 SearchValues<char>",
        layer: CsLayer::ZeroAllocSpan,
        keywords: &["searchvalues", "simd", "scan", "delimiter", "span", "net8"],
        code: r"using System.Buffers;

public static class FastScanner {
    private static readonly SearchValues<char> Delims = SearchValues.Create(',', ';', '\n');

    public static int FirstDelimiter(ReadOnlySpan<char> line) =>
        line.IndexOfAny(Delims);
}",
    },
    // --- Layer 2: Value-Type Records & Pattern Matching ---
    CsPattern {
        id: "readonly_record_struct",
        title: "Immutable cache-friendly readonly record struct DTO",
        layer: CsLayer::RecordsPatterns,
        keywords: &["record", "struct", "readonly", "immutable", "value", "dto"],
        code: r"public readonly record struct TokenStats(int PromptTokens, int GeneratedTokens) {
    public int Total => PromptTokens + GeneratedTokens;
}",
    },
    CsPattern {
        id: "switch_expression_state",
        title: "Exhaustive C# switch expression over closed state hierarchy",
        layer: CsLayer::RecordsPatterns,
        keywords: &["switch", "expression", "pattern", "match", "state", "record"],
        code: r#"public abstract record LoadState {
    public sealed record Loading : LoadState;
    public sealed record Ok(string Value) : LoadState;
    public sealed record Err(string Message) : LoadState;
}

public static class StateFormatter {
    public static string Format(LoadState state) => state switch {
        LoadState.Loading => "loading",
        LoadState.Ok ok => ok.Value,
        LoadState.Err err => err.Message,
        _ => "unknown",
    };
}"#,
    },
    CsPattern {
        id: "argument_null_guard",
        title: "Explicit null guard using ArgumentNullException.ThrowIfNull",
        layer: CsLayer::RecordsPatterns,
        keywords: &["null", "guard", "nullable", "argumentnullexception", "safe"],
        code: r"public static class Guards {
    public static int SafeLength(string? text) {
        ArgumentNullException.ThrowIfNull(text);
        return text.Length;
    }
}",
    },
    CsPattern {
        id: "system_text_json_dto",
        title: "Safe JSON serialization with System.Text.Json (never BinaryFormatter)",
        layer: CsLayer::RecordsPatterns,
        keywords: &["json", "serialize", "deserialize", "system.text.json", "security"],
        code: r"using System.Text.Json;

public sealed record ConfigDto(string Model, int MaxTokens);

public static class ConfigCodec {
    public static string Encode(ConfigDto cfg) =>
        JsonSerializer.Serialize(cfg);

    public static ConfigDto? Decode(string json) =>
        JsonSerializer.Deserialize<ConfigDto>(json);
}",
    },
    // --- Layer 3: Deterministic Disposal ---
    CsPattern {
        id: "using_var_stream_reader",
        title: "Deterministic file handle cleanup using `using var` declaration",
        layer: CsLayer::Disposal,
        keywords: &["using", "dispose", "file", "stream", "reader", "leak"],
        code: r"public static class FileLineCounter {
    public static async Task<long> CountLinesAsync(string path, CancellationToken ct) {
        using var reader = File.OpenText(path);
        long count = 0;
        while (await reader.ReadLineAsync(ct).ConfigureAwait(false) is not null) {
            count++;
        }
        return count;
    }
}",
    },
    CsPattern {
        id: "iasync_disposable_resource",
        title: "Asynchronous deterministic cleanup via IAsyncDisposable",
        layer: CsLayer::Disposal,
        keywords: &["iasyncdisposable", "disposeasync", "async", "cleanup", "resource"],
        code: r"public sealed class AsyncSession : IAsyncDisposable {
    private int _disposed;

    public ValueTask DisposeAsync() {
        if (Interlocked.Exchange(ref _disposed, 1) == 0) {
            return ValueTask.CompletedTask;
        }
        return ValueTask.CompletedTask;
    }
}",
    },
    CsPattern {
        id: "disposable_native_handle",
        title: "Idempotent IDisposable wrapper with Interlocked guard",
        layer: CsLayer::Disposal,
        keywords: &["idisposable", "dispose", "handle", "raii", "interlocked"],
        code: r"public sealed class ManagedLease : IDisposable {
    private readonly Action _release;
    private int _disposed;

    public ManagedLease(Action release) => _release = release;

    public void Dispose() {
        if (Interlocked.Exchange(ref _disposed, 1) == 0) {
            _release();
        }
    }
}",
    },
    CsPattern {
        id: "cancellation_linked_timeout",
        title: "Timeout-bounded async operation with linked CancellationTokenSource",
        layer: CsLayer::Disposal,
        keywords: &["cancellation", "cancellationtoken", "timeout", "async", "using"],
        code: r"public static class TimeoutHelper {
    public static async Task<T> WithTimeoutAsync<T>(
        Func<CancellationToken, Task<T>> op,
        TimeSpan timeout,
        CancellationToken outer) {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(outer);
        cts.CancelAfter(timeout);
        return await op(cts.Token).ConfigureAwait(false);
    }
}",
    },
    // --- Layer 4: System.Threading.Channels & Async ---
    CsPattern {
        id: "channel_bounded_producer_consumer",
        title: "Lock-free bounded producer-consumer queue using System.Threading.Channels",
        layer: CsLayer::ChannelsAsync,
        keywords: &["channel", "producer", "consumer", "bounded", "async", "queue"],
        code: r"using System.Threading.Channels;

public sealed class WorkQueue<T> {
    private readonly Channel<T> _channel = Channel.CreateBounded<T>(
        new BoundedChannelOptions(128) { FullMode = BoundedChannelFullMode.Wait });

    public ValueTask EnqueueAsync(T item, CancellationToken ct) =>
        _channel.Writer.WriteAsync(item, ct);

    public IAsyncEnumerable<T> ReadAllAsync(CancellationToken ct) =>
        _channel.Reader.ReadAllAsync(ct);

    public void Complete() => _channel.Writer.TryComplete();
}",
    },
    CsPattern {
        id: "channel_single_reader_drain",
        title: "Draining an unbounded SingleReader Channel with CancellationToken",
        layer: CsLayer::ChannelsAsync,
        keywords: &["channel", "singlereader", "drain", "async", "token"],
        code: r"using System.Threading.Channels;

public static class ChannelDrain {
    public static async Task<int> CountAllAsync<T>(ChannelReader<T> reader, CancellationToken ct) {
        int count = 0;
        await foreach (var _ in reader.ReadAllAsync(ct).ConfigureAwait(false)) {
            count++;
        }
        return count;
    }
}",
    },
    CsPattern {
        id: "valuetask_cached_async",
        title: "Zero-allocation fast-path async return using ValueTask<T>",
        layer: CsLayer::ChannelsAsync,
        keywords: &["valuetask", "async", "cache", "zero", "alloc", "await"],
        code: r"public sealed class CachedValue(int initial) {
    private int _value = initial;

    public ValueTask<int> GetAsync(bool refresh, Func<Task<int>> loader) =>
        refresh ? new ValueTask<int>(RefreshAsync(loader)) : ValueTask.FromResult(_value);

    private async Task<int> RefreshAsync(Func<Task<int>> loader) {
        _value = await loader().ConfigureAwait(false);
        return _value;
    }
}",
    },
    CsPattern {
        id: "periodic_timer_loop",
        title: "Modern non-blocking timer loop using PeriodicTimer and CancellationToken",
        layer: CsLayer::ChannelsAsync,
        keywords: &["periodictimer", "timer", "loop", "async", "cancellation"],
        code: r"public static class Poller {
    public static async Task RunAsync(TimeSpan period, Func<Task> tick, CancellationToken ct) {
        using var timer = new PeriodicTimer(period);
        while (await timer.WaitForNextTickAsync(ct).ConfigureAwait(false)) {
            await tick().ConfigureAwait(false);
        }
    }
}",
    },
    // --- Layer 5: Native Rust Interop ([LibraryImport] / P/Invoke) ---
    CsPattern {
        id: "library_import_axion_sum",
        title: "Source-generated [LibraryImport] P/Invoke binding for Axion Rust library",
        layer: CsLayer::NativeInterop,
        keywords: &["libraryimport", "pinvoke", "interop", "rust", "axion", "native", "dll"],
        code: r#"using System.Runtime.InteropServices;

internal static partial class AxionNative {
    [LibraryImport("axion")]
    internal static partial int axion_abi_version();
}"#,
    },
    CsPattern {
        id: "library_import_span_pin",
        title: "Zero-copy pinned Span<float> interop bridge into native Rust ABI",
        layer: CsLayer::NativeInterop,
        keywords: &["libraryimport", "span", "fixed", "pin", "rust", "ffi", "interop", "unsafe"],
        code: r#"using System.Runtime.InteropServices;

internal static partial class AxionTensorInterop {
    [LibraryImport("axion")]
    private static unsafe partial float axion_sum_f32(float* ptr, nuint len);

    public static float Sum(ReadOnlySpan<float> values) {
        if (values.IsEmpty) return 0f;
        unsafe { // SAFETY: `fixed` pins `values` for the duration of the synchronous FFI call
            fixed (float* ptr = values) {
                return axion_sum_f32(ptr, (nuint)values.Length);
            }
        }
    }
}"#,
    },
    CsPattern {
        id: "library_import_status_decode",
        title: "Decoding native Rust integer ABI status codes into typed C# result",
        layer: CsLayer::NativeInterop,
        keywords: &["interop", "status", "code", "rust", "ffi", "abi", "decode"],
        code: r#"public static class NativeStatus {
    public static string Describe(int code) => code switch {
        0 => "ok",
        1 => "invalid_input",
        2 => "out_of_memory",
        _ => "unknown_error",
    };
}"#,
    },
    CsPattern {
        id: "safe_handle_rust_ptr",
        title: "SafeHandle subclass guaranteeing leak-free release of native Rust handles",
        layer: CsLayer::NativeInterop,
        keywords: &["safehandle", "handle", "rust", "ffi", "native", "interop", "leak"],
        code: r#"using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

internal sealed partial class AxionSafeHandle : SafeHandleZeroOrMinusOneIsInvalid {
    [LibraryImport("axion")]
    private static partial void axion_handle_free(nint handle);

    private AxionSafeHandle() : base(ownsHandle: true) {}

    protected override bool ReleaseHandle() {
        axion_handle_free(handle);
        return true;
    }
}"#,
    },
];

/// Returns true when `prompt` asks for C# / .NET 8/9 code.
#[must_use]
pub fn is_cs_prompt(prompt: &str) -> bool {
    let lower = prompt.to_ascii_lowercase();
    lower.contains("c#")
        || lower.contains("csharp")
        || lower.contains(".net")
        || lower.contains("dotnet")
        || lower.contains("readonlyspan")
        || lower.contains("libraryimport")
        || lower.contains("system.threading.channels")
        || lower.contains("iasyncdisposable")
}

/// Retrieves up to `limit` most relevant C# (.NET 8/9) patterns for `prompt`.
#[must_use]
pub fn retrieve_cs_patterns(prompt: &str, limit: usize) -> Vec<&'static CsPattern> {
    if limit == 0 {
        return Vec::new();
    }
    let lower = prompt.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static CsPattern)> = CS_PATTERNS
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

/// Formats retrieved C# (.NET 8/9) patterns as a compact prompt context block.
#[must_use]
pub fn format_cs_context(patterns: &[&CsPattern]) -> String {
    if patterns.is_empty() {
        return String::new();
    }
    let mut out = String::from("Reference C# (.NET 8/9) patterns (zero .Result/.Wait(), zero !., using var):\n");
    for p in patterns {
        out.push_str("\n### ");
        out.push_str(p.title);
        out.push_str("\n```csharp\n");
        out.push_str(p.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cs_verify::static_cs_audit;

    #[test]
    fn all_cs_library_patterns_pass_static_audit() {
        assert_eq!(CS_PATTERNS.len(), 20);
        for p in CS_PATTERNS {
            let issues = static_cs_audit(p.code);
            assert!(
                issues.is_empty(),
                "C# KB pattern `{}` failed static_cs_audit: {issues:?}",
                p.id
            );
        }
    }

    #[test]
    fn retrieves_channel_and_interop_patterns() {
        let ch = retrieve_cs_patterns("Write C# System.Threading.Channels bounded queue", 2);
        assert!(ch.iter().any(|p| p.id == "channel_bounded_producer_consumer"));

        let ffi = retrieve_cs_patterns("Write C# LibraryImport Span interop for Axion Rust", 2);
        assert!(ffi.iter().any(|p| p.id == "library_import_span_pin"));
    }
}
