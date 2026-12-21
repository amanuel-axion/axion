# axion

GPU-free AI inference in Pure Rust—built from scratch with zero C++, zero CUDA, and zero external ML crates.

Includes automatic hardware detection (`doctor`), model-tier recommendation (`3B` / `8B`), zero-copy GGUF v2/v3 inspection (`inspect` / `tensors`), streaming BLAKE3 hashing, exact `Llama 3` / `ChatML` chat templates, and an AVX2+FMA `Q8_0` forward pass (`run` / `chat`).

## Build

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

## Commands

```bash
./target/release/axion doctor
./target/release/axion models
./target/release/axion inspect /path/to/model.gguf --hash
./target/release/axion tensors /path/to/model.gguf
./target/release/axion run /path/to/model.gguf "What is the capital of Ethiopia?"
./target/release/axion chat /path/to/model.gguf
```

## Measured CPU benchmarks (WSL, 12 cores, 12.7 GB RAM)

| Model | Params | Quant | Speed (AVX2 + FMA) |
| :--- | :---: | :---: | :---: |
| `Llama 3.2 1B Instruct` | 1B | `Q8_0` | **10.39 tok/s** |
| `Meta Llama 3.1 8B Instruct` | 8B | `Q8_0` | **1.91 tok/s** |

## Current `v0.1` limits

- Supports `Q8_0` and `F32` tensors only (`Q4_K_M` / `Q6_K` kernels are not implemented yet).
- CPU only (`x86_64` AVX2+FMA fast path with safe scalar fallback).
- Greedy decoding (`argmax`) and longest-match GGUF tokenizer.
