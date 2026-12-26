<p align="center">
  <img src="assets/axion-logo.svg" alt="axion" width="420" />
</p>

<p align="center">
  <strong>Zero C++. Zero CUDA. Zero Python. Zero external ML crates.</strong><br/>
  Pure-Rust local AI inference across Dense, Sparse MoE, 1.58-bit Ternary, and O(1) State-Space GGUF models.
</p>

<p align="center">
  <a href="https://github.com/amanuel-axion/axion/actions"><img src="https://img.shields.io/github/actions/workflow/status/amanuel-axion/axion/ci.yml?branch=main&style=flat-square&label=CI" alt="CI" /></a>
  <a href="https://github.com/amanuel-axion/axion/releases/latest"><img src="https://img.shields.io/github/v/release/amanuel-axion/axion?style=flat-square&color=f0883e" alt="Release" /></a>
  <img src="https://img.shields.io/badge/rust-pure%20safe--first-d2512a?style=flat-square" alt="Rust" />
  <img src="https://img.shields.io/badge/license-MIT-8b949e?style=flat-square" alt="MIT" />
</p>

## Benchmarks vs llama.cpp

<p align="center">
  <img src="assets/benchmarks.svg" alt="axion vs llama.cpp b12994" width="760" />
</p>

**Hardware:** `13th Gen Intel(R) Core(TM) i5-1335U` (6 physical cores / 12 threads, `2496 MHz`, `AVX2` + `FMA` + `F16C`), `12 GiB` RAM, WSL2.  
**Method:** Same GGUF files, `AXION_THREADS=6` (1 warmup + 3 measured runs, greedy `--temperature 0`, 64 tok) vs `llama-bench` (`b12994`, `libggml-cpu-alderlake.so`, `-p 16 -n 64 -r 3 -t 6`).

| Model | Arch / Quant | Size | `axion` median (min-max) | `llama.cpp` (`tg64`) | vs `llama.cpp` | Speedup |
| --- | --- | ---: | --- | --- | ---: | ---: |
| **Mamba-2 130M** | SSM (`O(1)` state) · `Q8_0` | `170.6 MiB` | **`102.25 tok/s`** (`100.11-105.90`) | `110.37 ± 0.68 tok/s` | **`92.6%`** | `7.61×` (from `13.43`) |
| **Llama 3.2 1B** | Dense · `Q8_0` | `1.22 GiB` | **`16.24 tok/s`** (`15.95-17.17`) | `20.27 ± 0.54 tok/s` | **`80.1%`** | `1.43×` (from `11.33`) |
| **OLMoE-1B-7B** | MoE (64E top-8) · `Q4_K_M` | `3.92 GiB` | **`16.27 tok/s`** (`15.24-16.93`) | `20.66 ± 7.06 tok/s` | **`78.8%`** | `6.09×` (from `2.67`) |
| **Qwen 2.5 3B** | Dense · `Q4_K_M` | `1.95 GiB` | **`6.37 tok/s`** (`6.36-6.86`) | `9.42 ± 0.51 tok/s` | **`67.6%`** | `2.52×` (from `2.53`) |
| **BitNet b1.58 2B4T** | Ternary · `TQ2_0` | `1.11 GiB` | **`9.87 tok/s`** (`9.30-9.89`) | `15.81 ± 0.19 tok/s` | **`62.4%`** | `2.54×` (from `3.88`) |

<details>
<summary><strong>Output quality check</strong> (prompt: <code>"The capital of France is"</code>)</summary>

- **Llama 3.2 1B:** `The capital of France is Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also located in Paris.`
- **OLMoE-1B-7B:** `The capital of France is Paris. The country is located in Western Europe and is the second-largest country in the European Union.`
- **Qwen 2.5 3B:** `The capital of France is Paris. The capital of Spain is Madrid. The capital of Italy is Rome. The capital of Germany is Berlin.`
- **BitNet 2B4T:** `The capital of France is Paris. Paris is a city in the north of France, and it is the most important city in the country.`
- **Mamba-2 130M:** `a city of the French people, and the capital of the French Republic.` (130M base model)

</details>

## Install

Prebuilt binaries: [GitHub Releases](https://github.com/amanuel-axion/axion/releases/latest)

**Windows (PowerShell)**
```powershell
irm https://raw.githubusercontent.com/amanuel-axion/axion/main/install.ps1 | iex
```

**Linux & macOS**
```bash
curl -fsSL https://raw.githubusercontent.com/amanuel-axion/axion/main/install.sh | sh
```

**From source**
```bash
git clone https://github.com/amanuel-axion/axion.git
cd axion
cargo build --release
./target/release/axion doctor
```

## Quick Start

```bash
axion use ~/models/model.gguf --name 1b
axion
axion run 1b "The capital of France is" --raw --max-tokens 64 --temperature 0
```

## What's Inside

| Layer | Details |
| --- | --- |
| **Architectures** | Llama, Qwen 2.5, OLMoE (64E top-8 MoE, NeoX RoPE, QK-norm), BitNet b1.58, Mamba-2 (`O(1)` state + `AXM2` snapshots) |
| **Quantizations** | `Q8_0`, `Q4_K`, `Q6_K`, `TQ2_0`, `F16` (`f16c`), `F32` |
| **Runtime** | Spin-first atomic worker pool, physical-core default (`AXION_THREADS`), AVX2 + FMA + F16C + ARM NEON |
| **CI & Safety** | `ubuntu-latest` + `macos-15`, `unwrap_used = "deny"`, `expect_used = "deny"`, `undocumented_unsafe_blocks = "deny"` |

```text
crates/
├── axion-core/     # Hardware detection, model catalog, chat templates
├── axion-engine/   # GGUF v3 parser, SIMD kernels, BPE tokenizer, runtime, Mamba-2 SSM
├── axion-cli/      # Streaming CLI (chat, run, use, doctor, inspect, tensors)
└── axion-server/   # Local HTTP/SSE server + model management
apps/
└── web/            # React / TypeScript / Vite / Tailwind web UI
```

## License

MIT
