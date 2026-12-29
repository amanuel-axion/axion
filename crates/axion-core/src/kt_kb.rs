//! Verified Kotlin 2.0+ pattern library covering sealed types/null-safety, structured
//! coroutines/Flow, `@JvmInline value class`, and zero-copy Android JNI bridging.

/// Architectural layer of a Kotlin 2.0+ pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KtLayer {
    SealedNullSafety,
    CoroutinesFlow,
    ValueClasses,
    JniNativeBridge,
}

/// Single verified Kotlin 2.0+ pattern card.
#[derive(Debug, Clone, Copy)]
pub struct KtPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: KtLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// 18 senior Kotlin 2.0+ patterns audited by `static_kt_audit`.
pub const KT_PATTERNS: &[KtPattern] = &[
    // --- Layer 1: Sealed Classes, Exhaustive when & Null Safety ---
    KtPattern {
        id: "sealed_result_type",
        title: "Covariant sealed interface Result<out T> for type-safe error handling",
        layer: KtLayer::SealedNullSafety,
        keywords: &["sealed", "result", "interface", "error", "handling", "out"],
        code: r"sealed interface Result<out T> {
    data class Ok<T>(val value: T) : Result<T>
    data class Err(val message: String, val cause: Throwable? = null) : Result<Nothing>
}",
    },
    KtPattern {
        id: "exhaustive_when_state",
        title: "Exhaustive when expression over sealed UI state machine",
        layer: KtLayer::SealedNullSafety,
        keywords: &["when", "exhaustive", "sealed", "state", "machine", "ui"],
        code: r#"sealed interface UiState {
    data object Loading : UiState
    data class Ready(val text: String) : UiState
    data class Failed(val reason: String) : UiState
}

fun renderState(state: UiState): String = when (state) {
    is UiState.Loading -> "loading"
    is UiState.Ready -> state.text
    is UiState.Failed -> state.reason
}"#,
    },
    KtPattern {
        id: "safe_call_elvis_parse",
        title: "Safe call ?. and Elvis ?: parsing with zero !! operators",
        layer: KtLayer::SealedNullSafety,
        keywords: &["null", "safe", "elvis", "parse", "optional", "bang"],
        code: r"fun parsePortOrDefault(raw: String?, fallback: Int = 8080): Int {
    val parsed = raw?.trim()?.toIntOrNull() ?: return fallback
    return if (parsed in 1..65535) parsed else fallback
}",
    },
    KtPattern {
        id: "let_scoped_unwrap",
        title: "Scoped null handling using ?.let instead of non-null assertion",
        layer: KtLayer::SealedNullSafety,
        keywords: &["let", "null", "unwrap", "safe", "scope"],
        code: r"fun normalizedLength(input: String?): Int =
    input?.trim()?.let { if (it.isEmpty()) 0 else it.length } ?: 0",
    },
    KtPattern {
        id: "immutable_data_copy",
        title: "Immutable data class state updates using copy()",
        layer: KtLayer::SealedNullSafety,
        keywords: &["data", "class", "immutable", "copy", "state"],
        code: r"data class Session(val userId: String, val tokenCount: Int) {
    fun withIncrementedTokens(delta: Int): Session =
        copy(tokenCount = tokenCount + delta.coerceAtLeast(0))
}",
    },
    // --- Layer 2: Structured Concurrency, Coroutines & Flow ---
    KtPattern {
        id: "structured_coroutine_scope",
        title: "Parallel async/await inside structured coroutineScope (no GlobalScope)",
        layer: KtLayer::CoroutinesFlow,
        keywords: &["coroutine", "coroutinescope", "async", "await", "parallel", "structured"],
        code: r"import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope

suspend fun fetchBoth(
    loadA: suspend () -> Int,
    loadB: suspend () -> Int
): Pair<Int, Int> = coroutineScope {
    val a = async { loadA() }
    val b = async { loadB() }
    a.await() to b.await()
}",
    },
    KtPattern {
        id: "cancellation_rethrow_guard",
        title: "Properly rethrowing CancellationException inside suspend catch blocks",
        layer: KtLayer::CoroutinesFlow,
        keywords: &["cancellation", "cancellationexception", "catch", "rethrow", "suspend", "coroutine"],
        code: r#"import kotlinx.coroutines.CancellationException

suspend fun <T> runCatchingSafe(block: suspend () -> T): Result<T> =
    try {
        Result.Ok(block())
    } catch (e: CancellationException) {
        throw e
    } catch (e: Exception) {
        Result.Err(e.message ?: "unexpected error", e)
    }"#,
    },
    KtPattern {
        id: "dispatchers_io_offload",
        title: "Offloading blocking work to Dispatchers.IO via withContext",
        layer: KtLayer::CoroutinesFlow,
        keywords: &["dispatchers", "io", "withcontext", "blocking", "thread", "coroutine"],
        code: r"import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

suspend fun <T> runBlockingIo(block: () -> T): T =
    withContext(Dispatchers.IO) {
        block()
    }",
    },
    KtPattern {
        id: "stateflow_immutable_ui",
        title: "Exposing read-only StateFlow backed by private MutableStateFlow",
        layer: KtLayer::CoroutinesFlow,
        keywords: &["stateflow", "mutablestateflow", "flow", "ui", "state", "stream"],
        code: r"import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

class CounterHolder {
    private val _count = MutableStateFlow(0)
    val count: StateFlow<Int> = _count.asStateFlow()

    fun increment() {
        _count.update { it + 1 }
    }
}",
    },
    KtPattern {
        id: "flow_catch_operator",
        title: "Cold Flow stream with upstream catch operator and safe fallback",
        layer: KtLayer::CoroutinesFlow,
        keywords: &["flow", "stream", "catch", "emit", "cold", "coroutines"],
        code: r"import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.flow

fun tokenStream(tokens: List<String>, onError: (Throwable) -> Unit): Flow<String> =
    flow {
        for (token in tokens) {
            emit(token)
        }
    }.catch { err -> onError(err) }",
    },
    // --- Layer 3: @JvmInline Value Classes & Immutability ---
    KtPattern {
        id: "inline_value_user_id",
        title: "Zero-overhead @JvmInline value class wrapper for strong IDs",
        layer: KtLayer::ValueClasses,
        keywords: &["jvminline", "value", "class", "inline", "wrapper", "id", "heap"],
        code: r#"@JvmInline
value class UserId(val raw: String) {
    init {
        require(raw.isNotBlank()) { "UserId must not be blank" }
    }
}"#,
    },
    KtPattern {
        id: "inline_value_meters",
        title: "Type-safe @JvmInline numeric unit wrapper preventing unit mixups",
        layer: KtLayer::ValueClasses,
        keywords: &["jvminline", "value", "unit", "numeric", "meters", "double"],
        code: r"@JvmInline
value class Meters(val value: Double) {
    operator fun plus(other: Meters): Meters = Meters(value + other.value)
}",
    },
    KtPattern {
        id: "inline_value_non_empty",
        title: "Validated NonEmptyString @JvmInline value class factory",
        layer: KtLayer::ValueClasses,
        keywords: &["jvminline", "value", "nonempty", "string", "validate", "factory"],
        code: r"@JvmInline
value class NonEmptyString private constructor(val value: String) {
    companion object {
        fun of(raw: String?): NonEmptyString? {
            val trimmed = raw?.trim().orEmpty()
            return if (trimmed.isEmpty()) null else NonEmptyString(trimmed)
        }
    }
}",
    },
    KtPattern {
        id: "read_only_list_view",
        title: "Defensive immutable snapshot returning List<T> instead of MutableList",
        layer: KtLayer::ValueClasses,
        keywords: &["immutable", "list", "mutablelist", "snapshot", "defensive", "copy"],
        code: r"fun <T> freezeList(source: MutableList<T>): List<T> =
    source.toList()",
    },
    // --- Layer 4: Android JNI Native Bridge for Axion Rust `.so` ---
    KtPattern {
        id: "jni_load_library_object",
        title: "Singleton JNI loader binding Axion Rust libaxion.so",
        layer: KtLayer::JniNativeBridge,
        keywords: &["jni", "loadlibrary", "axion", "native", "android", "rust", "so"],
        code: r#"object AxionNative {
    init {
        System.loadLibrary("axion")
    }

    external fun version(): String
}"#,
    },
    KtPattern {
        id: "jni_direct_bytebuffer_bridge",
        title: "Zero-copy direct ByteBuffer JNI bridge into Rust engine",
        layer: KtLayer::JniNativeBridge,
        keywords: &["jni", "bytebuffer", "direct", "zero", "copy", "rust", "native", "axion"],
        code: r#"import java.nio.ByteBuffer

object AxionTensorBridge {
    init {
        System.loadLibrary("axion")
    }

    external fun dotProductF32(a: ByteBuffer, b: ByteBuffer, count: Int): Float

    fun checkedDot(a: ByteBuffer, b: ByteBuffer, count: Int): Float {
        require(a.isDirect && b.isDirect) { "Buffers must be direct ByteBuffers" }
        require(count >= 0 && a.capacity() >= count * 4 && b.capacity() >= count * 4) {
            "Insufficient buffer capacity"
        }
        return dotProductF32(a, b, count)
    }
}"#,
    },
    KtPattern {
        id: "jni_native_error_decode",
        title: "Mapping native Int status codes from JNI into sealed Result",
        layer: KtLayer::JniNativeBridge,
        keywords: &["jni", "status", "error", "decode", "native", "rust", "int"],
        code: r#"fun decodeNativeStatus(code: Int): Result<Unit> = when (code) {
    0 -> Result.Ok(Unit)
    1 -> Result.Err("Invalid argument")
    2 -> Result.Err("Out of memory")
    else -> Result.Err("Native error code: $code")
}"#,
    },
    KtPattern {
        id: "jni_closeable_handle",
        title: "Deterministic AutoCloseable wrapper for native Rust pointer handles",
        layer: KtLayer::JniNativeBridge,
        keywords: &["jni", "handle", "closeable", "autocloseable", "pointer", "rust", "leak"],
        code: r#"import java.util.concurrent.atomic.AtomicLong

class AxionHandle(rawPtr: Long, private val destroyFn: (Long) -> Unit) : AutoCloseable {
    private val ptr = AtomicLong(rawPtr)

    fun borrow(): Long {
        val current = ptr.get()
        check(current != 0L) { "AxionHandle already closed" }
        return current
    }

    override fun close() {
        val old = ptr.getAndSet(0L)
        if (old != 0L) {
            destroyFn(old)
        }
    }
}"#,
    },
];

/// Returns true when `prompt` asks for Kotlin or Android JNI/coroutine code.
#[must_use]
pub fn is_kt_prompt(prompt: &str) -> bool {
    let lower = prompt.to_ascii_lowercase();
    lower.contains("kotlin")
        || lower.contains("kotlinc")
        || lower.contains("@jvminline")
        || lower.contains("stateflow")
        || lower.contains("coroutinescope")
        || lower.contains("system.loadlibrary")
        || (lower.contains("android") && lower.contains("jni"))
}

/// Retrieves up to `limit` most relevant Kotlin 2.0+ patterns for `prompt`.
#[must_use]
pub fn retrieve_kt_patterns(prompt: &str, limit: usize) -> Vec<&'static KtPattern> {
    if limit == 0 {
        return Vec::new();
    }
    let lower = prompt.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static KtPattern)> = KT_PATTERNS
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

/// Formats retrieved Kotlin 2.0+ patterns as a compact prompt context block.
#[must_use]
pub fn format_kt_context(patterns: &[&KtPattern]) -> String {
    if patterns.is_empty() {
        return String::new();
    }
    let mut out = String::from("Reference Kotlin 2.0+ patterns (zero !!, structured concurrency):\n");
    for p in patterns {
        out.push_str("\n### ");
        out.push_str(p.title);
        out.push_str("\n```kotlin\n");
        out.push_str(p.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kt_verify::static_kt_audit;

    #[test]
    fn all_kt_library_patterns_pass_static_audit() {
        assert_eq!(KT_PATTERNS.len(), 18);
        for p in KT_PATTERNS {
            let issues = static_kt_audit(p.code);
            assert!(
                issues.is_empty(),
                "Kotlin KB pattern `{}` failed static_kt_audit: {issues:?}",
                p.id
            );
        }
    }

    #[test]
    fn retrieves_coroutine_and_jni_patterns_by_keyword() {
        let cor = retrieve_kt_patterns("Write Kotlin StateFlow UI holder", 2);
        assert!(cor.iter().any(|p| p.id == "stateflow_immutable_ui"));

        let jni = retrieve_kt_patterns("Write Android JNI direct ByteBuffer bridge for Axion", 2);
        assert!(jni.iter().any(|p| p.id == "jni_direct_bytebuffer_bridge"));
    }
}
