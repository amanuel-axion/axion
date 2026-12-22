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
# 1. Detect CPU cores, RAM, and recommended model tier
axion doctor

# 2. Check model catalog fit against your machine
axion models

# 3. Inspect a local GGUF file and its tensor quantization types
axion inspect path/to/model.gguf
axion tensors path/to/model.gguf --limit 12

# 4. Run a single prompt (streams output token by token)
axion run path/to/model.gguf "Explain Rust ownership in 3 bullet points." --max-tokens 128

# 5. Optional temperature / top-p sampling
axion run path/to/model.gguf "Give 2 short tips for debugging." --temperature 0.7 --top-p 0.9 --seed 42

# 6. Multi-turn interactive terminal chat (/history, /clear, exit)
axion chat path/to/model.gguf --max-tokens 256
```

### Where do I get a `.gguf` file?

Auto-downloading (`axion pull`) is next on the roadmap. For now, download any Llama-architecture `Q8_0` or `Q4_K_M` `.gguf` file locally and pass its path to `axion run` or `axion chat`.

> **Note:** Qwen2 models (`qwen2.5-*`) are marked `[PLANNED]` in `axion models` until Qwen2 attention bias tensors (`attn_q/k/v.bias`) are wired into the loader.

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
