# axion

GPU-free AI inference in Pure Rust—built from scratch with zero C++, zero CUDA, and zero external ML crates.

## What `v0.1` does today

- **Hardware-adaptive model tiers (`doctor`, `models`):** Detects PC CPU cores and RAM, recommends a tier (`3B`, `8B`, `14B`, `32B`, or `70B`), and suggests a default context window (`512`–`4096`).
- **Zero-copy GGUF v2/v3 inspection (`inspect`, `tensors`):** Memory-maps `.gguf` files, rejects invalid files, prints architecture/layer/tensor metadata, and computes streaming **BLAKE3** hashes (`--hash`).
- **From-scratch transformer forward pass (`run`, `chat`):** RMSNorm, GQA attention, RoPE (with `rope_freqs.weight`), SwiGLU FFN, KV cache, tied & untied output heads, and an **x86_64 AVX2+FMA `Q8_0` kernel** with safe scalar fallback.
- **Clean streaming output:** Auto-detects `Llama 3` / `ChatML` chat templates (including embedded GGUF templates), maps special stop tokens (`<|eot_id|>`, `<|im_end|>`) accurately, and streams multi-byte UTF-8 and emojis across token boundaries.

## Build

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

## Usage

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
| `SmolLM2 360M` | 360M | `Q8_0` | **8.9 tok/s** (pre-AVX2) |
| `Llama 3.2 1B Instruct` | 1B | `Q8_0` | **10.3–12.8 tok/s** |
| `Meta Llama 3.1 8B Instruct` | 8B | `Q8_0` | **1.5–2.0 tok/s** |

## Current limits & roadmap

- Supports `Q8_0` and `F32` tensors only (`Q4_K_M` / `Q6_K` kernels are next so `3B`–`70B` models fit lighter and run faster).
- CPU only (`x86_64` AVX2+FMA fast path + scalar fallback; ARM NEON not added yet).
- Greedy decoding (`argmax`) and longest-match GGUF tokenizer.
- Each `axion chat` turn currently starts a fresh context (multi-turn history next).

## License

MIT
