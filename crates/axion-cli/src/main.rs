mod loops;
pub use loops::{
    asm_loop, c_loop, cpp_loop, cs_loop, go_loop, java_loop, js_loop, kt_loop, py_loop,
    rust_loop, sh_loop, sql_loop, swift_loop, ts_loop, zig_loop,
};
mod commands;
mod config;
mod output;

use std::path::PathBuf;

use anyhow::Result;
use axion_engine::runtime::SamplerConfig;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "axion",
    version,
    about = "Pure-Rust GPU-free AI inference engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Detect PC CPU cores and RAM and recommend the best model tier
    Doctor,
    /// List model catalog with hardware fit and current support status
    Models,
    /// Save a default local `.gguf` model (and optional alias like `3b` or `8b`)
    Use {
        path: PathBuf,
        #[arg(long)]
        name: Option<String>,
    },
    /// Memory-map and inspect a real GGUF model file
    Inspect {
        path: PathBuf,
        #[arg(long)]
        hash: bool,
    },
    /// Show quantization breakdown and sample tensors inside a real GGUF file
    Tensors {
        path: PathBuf,
        #[arg(long, default_value_t = 12)]
        limit: usize,
    },
    /// Format a prompt with the right chat template for a model architecture
    Template {
        arch: String,
        prompt: String,
        #[arg(long, default_value = "You are a helpful, concise assistant.")]
        system: String,
    },
    /// Run a deterministic Pillar 1–4 first-principles tool (try: `axion tool help`)
    Tool {
        call: String,
    },
    /// Statically audit and compile-check a Rust file or snippet
    VerifyRust {
        target: String,
        /// Run Miri (`cargo +nightly miri test`) on a Cargo.toml manifest
        #[arg(long)]
        miri: bool,
    },
    /// Statically audit, compile (C17 -Werror), and ASan+UBSan-run a C file or snippet
    VerifyC {
        target: String,
    },
    /// Statically audit, compile (C++20 -Werror), and ASan+UBSan-run a C++ file or snippet
    VerifyCpp {
        target: String,
    },
    /// Statically audit and compile/test (`ReleaseSafe` / zig test) a Zig file or snippet
    VerifyZig {
        target: String,
    },
    /// Statically audit and assemble (`x86_64` `as --64` / ARM64 `aarch64-linux-gnu-as`) an assembly snippet
    VerifyAsm {
        target: String,
    },
    /// Statically audit, syntax-check (`node --check`), and run `node:assert` tests on a JS file or snippet
    /// Build or incrementally update a persistent `.axrag` index for a file or folder.
    Index {
        /// File or directory path to index.
        path: String,
    },
    /// Query a `.axrag` index using Brain A (BM25 + Trigram) Reciprocal Rank Fusion, optionally answering with a local model.
    Ask {
        /// Natural-language or exact symbol query.
        query: String,
        /// Indexed project/file path (defaults to current directory `.`).
        #[arg(long, default_value = ".")]
        rag: String,
        /// Maximum number of ranked chunks to return.
        #[arg(long, default_value_t = 6)]
        top_k: usize,
        /// Optional model alias or path to generate a grounded, citation-verified answer.
        #[arg(long)]
        model: Option<String>,
        /// Maximum tokens to generate when `--model` is provided.
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        /// Maximum context length when `--model` is provided.
        #[arg(long, default_value_t = 4096)]
        max_seq: usize,
        /// Sampling temperature when `--model` is provided (0.0 = greedy for strict grounding).
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Top-p nucleus sampling threshold when `--model` is provided.
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        /// RNG seed when `--model` is provided.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Maximum context characters injected from retrieved chunks (bounds CPU prefill time).
        #[arg(long, default_value_t = 2400)]
        max_ctx_chars: usize,
    },
    VerifySh {
        /// Path to a `.sh`/`.ps1` file or inline shell snippet.
        target: String,
    },
    VerifyCs {
        /// Path to a `.cs` file or inline C# snippet.
        target: String,
    },
    VerifyJava {
        /// Path to a `.java` file or inline Java snippet.
        target: String,
    },
    VerifyKt {
        /// Path to a `.kt` file or inline Kotlin snippet.
        target: String,
    },
    VerifySwift {
        /// Path to a `.swift` file or inline Swift snippet.
        target: String,
    },
    VerifyJs {
        /// Path to a `.js`/`.mjs` file or an inline JavaScript snippet
        target: String,
    },
    /// Statically audit, type-check (`tsc --strict`), and run `node` tests on a TypeScript file or snippet
    VerifyTs {
        /// Path to a `.ts` file or an inline TypeScript snippet
        target: String,
    },
    /// Statically audit, execute (`sqlite3 :memory:`), and check query plans on a SQL file or snippet
    VerifySql {
        /// Path to a `.sql` file or an inline SQL snippet
        target: String,
    },
    /// Statically audit, vet (`go vet`), and run race tests (`go test -race`) on a Go file or snippet
    VerifyGo {
        /// Path to a `.go` file or an inline Go snippet
        target: String,
    },
    /// Statically audit, compile (`py_compile`), and run asserts on a Python file or snippet
    VerifyPy {
        target: String,
    },
    /// Export curated KB patterns and verified traces as chat-format SFT JSONL
    ExportSft {
        /// Output JSONL file path
        #[arg(long, default_value = "data/axion_sft.jsonl")]
        out: String,
        /// Optional custom traces.jsonl input path
        #[arg(long)]
        traces: Option<String>,
    },
    /// Run a real `Q8_0`, `Q4_K`, or `Q6_K` GGUF model and stream the full answer
    Run {
        path: String,
        prompt: String,
        #[arg(long, default_value_t = 4096)]
        max_tokens: usize,
        #[arg(long, default_value_t = 2048)]
        max_seq: usize,
        #[arg(long)]
        raw: bool,
        #[arg(long, default_value = "You are a helpful, concise assistant.")]
        system: String,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Enable single-pass `<think>...</think>` reasoning
        #[arg(long)]
        think: bool,
        /// Enable two-pass draft + self-verification reasoning
        #[arg(long)]
        verify: bool,
    },
    /// Interactive multi-turn chat session in your terminal
    Chat {
        path: Option<String>,
        #[arg(long, default_value_t = 4096)]
        max_tokens: usize,
        #[arg(long, default_value_t = 4096)]
        max_seq: usize,
        #[arg(long, default_value = "You are a helpful, concise assistant.")]
        system: String,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let Some(command) = cli.command else {
        return commands::cmd_chat(
            None,
            256,
            1024,
            "You are a helpful, concise assistant.",
            SamplerConfig::default(),
        );
    };
    match command {
        Commands::Doctor => commands::cmd_doctor(),
        Commands::Models => commands::cmd_models(),
        Commands::Use { path, name } => commands::cmd_use(&path, name.as_deref()),
        Commands::Inspect { path, hash } => commands::cmd_inspect(&path, hash),
        Commands::Tensors { path, limit } => commands::cmd_tensors(&path, limit),
        Commands::Template {
            arch,
            prompt,
            system,
        } => commands::cmd_template(&arch, &prompt, &system),
        Commands::Tool { call } => commands::cmd_tool(&call),
        Commands::VerifyRust { target, miri } => commands::cmd_verify_rust(&target, miri),
        Commands::VerifyC { target } => commands::cmd_verify_c(&target),
        Commands::VerifyCpp { target } => commands::cmd_verify_cpp(&target),
        Commands::VerifyZig { target } => commands::cmd_verify_zig(&target),
        Commands::VerifyAsm { target } => commands::cmd_verify_asm(&target),
        Commands::Index { path } => commands::cmd_index_rag(&path),
        Commands::Ask {
            query,
            rag,
            top_k,
            model,
            max_tokens,
            max_seq,
            temperature,
            top_p,
            seed,
            max_ctx_chars,
        } => {
            let sampler = SamplerConfig {
                temperature,
                top_p,
                seed,
            };
            commands::cmd_ask_rag(&commands::AskRagOptions {
                query: &query,
                rag_root: &rag,
                top_k,
                model_alias: model.as_deref(),
                max_tokens,
                max_seq,
                max_ctx_chars,
                sampler,
            })
        }
        Commands::VerifySh { target } => commands::cmd_verify_sh(&target),
        Commands::VerifyCs { target } => commands::cmd_verify_cs(&target),
        Commands::VerifyJava { target } => commands::cmd_verify_java(&target),
        Commands::VerifyKt { target } => commands::cmd_verify_kt(&target),
        Commands::VerifySwift { target } => commands::cmd_verify_swift(&target),
        Commands::VerifyJs { target } => commands::cmd_verify_js(&target),
        Commands::VerifyTs { target } => commands::cmd_verify_ts(&target),
        Commands::VerifySql { target } => commands::cmd_verify_sql(&target),
        Commands::VerifyGo { target } => commands::cmd_verify_go(&target),
        Commands::VerifyPy { target } => commands::cmd_verify_py(&target),
        Commands::ExportSft { out, traces } => commands::cmd_export_sft(&out, traces.as_deref()),
        Commands::Run {
            path,
            prompt,
            max_tokens,
            max_seq,
            raw,
            system,
            temperature,
            top_p,
            seed,
            think,
            verify,
        } => {
            let sampler = SamplerConfig {
                temperature,
                top_p,
                seed,
            };
            commands::cmd_run(&path, &prompt, max_tokens, max_seq, raw, &system, sampler, think, verify)
        }
        Commands::Chat {
            path,
            max_tokens,
            max_seq,
            system,
            temperature,
            top_p,
            seed,
        } => {
            let sampler = SamplerConfig {
                temperature,
                top_p,
                seed,
            };
            commands::cmd_chat(path.as_deref(), max_tokens, max_seq, &system, sampler)
        }
    }
}
