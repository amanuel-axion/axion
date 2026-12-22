<p align="center">
  <img src="assets/logo.jpg" alt="axion logo" width="96" />
</p>

# axion

Pure-Rust, GPU-free AI inference engine for commodity CPUs.

No C++, no CUDA, no Python, no external ML crates — GGUF parsing, quantized kernels (`Q8_0`, `Q4_K`, `Q6_K`), BPE tokenization, sampling, KV caching, and streaming UTF-8 output are written from scratch in Rust.

> **Status:** Early engineering release (`v0.2.x`). Runs local Llama GGUF models on CPU today. Mobile (iOS/Android) and auto-downloading (`axion pull`) are not built yet.

## Install

No Rust toolchain required — prebuilt binaries come straight from [GitHub Releases](https://github.com/amanuel-axion/axion/releases/latest).

### Windows (PowerShell)

```powershell
irm [https://raw.githubusercontent.com/amanuel-axion/axion/main/install.ps1](https://raw.githubusercontent.com/amanuel-axion/axion/main/install.ps1) | iex
```

### Linux & macOS (Apple Silicon / Intel)

```bash
curl -fsSL [https://raw.githubusercontent.com/amanuel-axion/axion/main/install.sh](https://raw.githubusercontent.com/amanuel-axion/axion/main/install.sh) | sh
```

### Build from source (requires Rust)

```bash
git clone [https://github.com/amanuel-axion/axion.git](https://github.com/amanuel-axion/axion.git)
cd axion
cargo build --release
./target/release/axion doctor
```

**Mobile (iOS / Android):** Not supported yet. Desktop CPUs come first.

## Quick start

```bash
# 1. Save a local Llama .gguf model once (optional short alias: 3b, 8b, etc.)
axion use ~/Downloads/model.gguf --name 3b

# 2. Launch chat anytime by just typing:
axion
```

Want to add an 8B model too and swap whenever you want?

```bash
axion use ~/Downloads/llama31-8b-q8.gguf --name 8b
axion chat 8b
```

Inside chat:
- `/models` — show your saved models
- `/switch 3b` or `/switch 8b` — swap models live without restarting
- `/clear` — reset conversation memory
- `/history` — show turn count
- `exit` — quit

> **Need a model file?** Auto-download (`axion pull`) is next on the roadmap. For now, download any Llama `Q8_0` or `Q4_K_M` `.gguf` file and save it with `axion use`.

## All commands

| Command | What it does |
| --- | --- |
| `axion` | Open full multi-turn chat with your default model |
| `axion use <file.gguf> --name <alias>` | Save a default model and optional alias (`1b`, `3b`, `8b`) |
| `axion chat [alias\|file.gguf]` | Start chat with a specific model or alias |
| `axion run <alias\|file.gguf> "prompt"` | Ask one question and exit |
| `axion doctor` | Show CPU cores, RAM, and recommended model tier |
| `axion models` | List model catalog fit and your saved local models |
| `axion inspect <file.gguf>` | View GGUF metadata and chat template |
| `axion tensors <file.gguf>` | Show quantization types and tensor list |

Optional flags for `chat` and `run`: `--max-tokens 256`, `--temperature 0.7`, `--top-p 0.9`, `--seed 42`.

## Measured CPU benchmarks

All numbers below were measured on real GGUF v3 weights on a **12-core, 12.7 GB RAM Ubuntu WSL** laptop (`--release`, no GPU):

| Model | Quant | Size | Speed | Notes |
| --- | --- | --- | --- | --- |
| SmolLM2 360M | `Q8_0` | 369 MB | **8.87 tok/s** | Greedy, scoped threads |
| Llama 3.2 1B Instruct | `Q8_0` | 1.3 GB | **8.08–12.81 tok/s** | Greedy, AVX2+FMA |
| Llama 3.2 1B Instruct | `Q8_0` | 1.3 GB | **4.94 tok/s** | With `--temperature 0.7` (full 128K vocab sort — optimization queued) |
| Llama 3.1 8B Instruct | `Q8_0` | 8.0 GB | **1.48–2.01 tok/s** | Greedy, AVX2+FMA |

Native Windows `axion.exe` installs and runs `axion doctor` / `axion models` out of the box (verified on PowerShell 5.1: 12 cores, 15.6 GB total RAM, 5.3 GB available).

## Engineering rules & architecture

```text
crates/
├── axion-core/     # Hardware detection, model catalog, chat templates
├── axion-engine/   # GGUF v3 parser, Q8_0/Q4_K/Q6_K kernels, BPE tokenizer, runtime, sampling
└── axion-cli/      # Streaming CLI (doctor, models, inspect, tensors, template, run, chat)
```

Workspace lints enforced in CI (`cargo clippy --all-targets -- -D warnings`):
- `unwrap_used = "deny"` and `expect_used = "deny"` (zero panicking unwraps)
- `undocumented_unsafe_blocks = "deny"` and `unsafe_op_in_unsafe_fn = "deny"`
- `pedantic` and `nursery` enabled at `warn`
- Strictly **2 `unsafe` blocks** across the entire workspace: `Mmap::map` (read-only model file mapping) and `dot_q8_0_avx2` (runtime-detected AVX2+FMA kernel), each with `// SAFETY:` proofs
- Typed library errors via `thiserror` (`EngineError`) in `axion-engine`; `anyhow` in `axion-cli` only

## Roadmap

- Verify `Q4_K` / `Q6_K` kernels end-to-end on real downloaded `Q4_K_M` GGUF models
- Replace full 128K-vocab sort in `sample_token` with partial top-K filtering
- Add `axion pull` / hardware-adaptive auto-download with `blake3` verification
- Add Qwen2 attention bias support (`attn_q/k/v.bias`)
- Add ARM NEON SIMD kernel for Apple Silicon (and later mobile)
- True zero-allocation persistent worker thread pool for CPU matmul

## License

MIT
