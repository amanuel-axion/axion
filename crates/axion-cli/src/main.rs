use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use axion_core::{default_catalog, evaluate_fit, ChatTemplate, HardwareProfile};
use axion_engine::forward::{argmax, LlamaModel, RunState};
use axion_engine::gguf::{blake3_file, inspect_gguf_file};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "axion",
    version,
    about = "Pure-Rust CLI for 3B and 8B GGUF models"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Detect PC CPU cores and RAM and recommend the best model tier (3B or 8B)
    Doctor,
    /// List supported models and show which fits your PC best
    Models,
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
    /// Format a single-turn prompt with the right chat template for a model architecture
    Template {
        arch: String,
        prompt: String,
        #[arg(long, default_value = "You are a helpful, concise assistant.")]
        system: String,
    },
    /// Run a real Q8_0 GGUF model and stream the full answer
    Run {
        path: PathBuf,
        prompt: String,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long, default_value_t = 512)]
        max_seq: usize,
        #[arg(long)]
        raw: bool,
        #[arg(long, default_value = "You are a helpful, concise assistant.")]
        system: String,
    },
    /// Interactive chat session in your terminal
    Chat {
        path: PathBuf,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long, default_value_t = 1024)]
        max_seq: usize,
        #[arg(long, default_value = "You are a helpful, concise assistant.")]
        system: String,
    },
}

fn flush_utf8(buf: &mut Vec<u8>) -> Result<()> {
    loop {
        match std::str::from_utf8(buf) {
            Ok(valid) => {
                if !valid.is_empty() {
                    print!("{valid}");
                    io::stdout().flush()?;
                    buf.clear();
                }
                break;
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                if valid_up_to > 0 {
                    let valid = std::str::from_utf8(&buf[..valid_up_to])?;
                    print!("{valid}");
                    io::stdout().flush()?;
                    buf.drain(..valid_up_to);
                }
                if let Some(bad_len) = err.error_len() {
                    print!("\u{FFFD}");
                    io::stdout().flush()?;
                    buf.drain(..bad_len);
                } else {
                    // Wait for the rest of a split multi-byte UTF-8 sequence (e.g. emoji)
                    break;
                }
            }
        }
    }
    Ok(())
}

fn generate(
    model: &LlamaModel,
    state: &mut RunState,
    formatted_prompt: &str,
    max_tokens: usize,
) -> Result<(usize, f64)> {
    let prompt_ids = model.encode_basic(formatted_prompt);
    if prompt_ids.is_empty() {
        anyhow::bail!("prompt encoded to 0 tokens");
    }

    let mut pos = 0usize;
    for &id in &prompt_ids {
        if pos >= model.max_seq_len {
            break;
        }
        model.forward_token(id, pos, state);
        pos += 1;
    }

    let mut generated = 0usize;
    let mut utf8_buf: Vec<u8> = Vec::with_capacity(16);
    let gen_start = Instant::now();
    for _ in 0..max_tokens {
        if pos >= model.max_seq_len {
            break;
        }
        let next_id = argmax(&state.logits);
        if model.is_stop_token(next_id) {
            break;
        }
        utf8_buf.extend_from_slice(&model.decode_token_bytes(next_id));
        flush_utf8(&mut utf8_buf)?;
        generated += 1;
        model.forward_token(next_id, pos, state);
        pos += 1;
    }
    if !utf8_buf.is_empty() {
        print!("{}", String::from_utf8_lossy(&utf8_buf));
        io::stdout().flush()?;
    }
    println!();
    Ok((generated, gen_start.elapsed().as_secs_f64()))
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Doctor => {
            let hw = HardwareProfile::detect();
            println!("CPU cores:        {}", hw.cpu_cores);
            println!("Total RAM:        {:.1} GB", hw.total_ram_gb);
            println!("Available RAM:    {:.1} GB", hw.available_ram_gb);
            println!("Recommended tier: {}", hw.recommended_tier().label());
            println!("Suggested ctx:    {}", hw.recommended_context());
        }
        Commands::Models => {
            let hw = HardwareProfile::detect();
            println!(
                "Detected PC: {} cores, {:.1} GB RAM (recommended tier: {})\n",
                hw.cpu_cores,
                hw.total_ram_gb,
                hw.recommended_tier().label()
            );
            for spec in default_catalog() {
                let status = evaluate_fit(&hw, &spec);
                println!(
                    "[{:<8}] {:<24} {:<3} {:<6} ~{:.1} GB disk  - {}",
                    status.label(),
                    spec.display_name,
                    spec.tier.label(),
                    spec.quant,
                    spec.approx_disk_gb,
                    spec.best_for
                );
            }
        }
        Commands::Inspect { path, hash } => {
            let info = inspect_gguf_file(&path)?;
            let tpl = ChatTemplate::detect(
                &info.architecture,
                info.name.as_deref(),
                info.chat_template.as_deref(),
            );
            println!("File:          {}", path.display());
            println!("Size:          {:.1} MB", info.file_size_mb);
            println!("GGUF version:  {}", info.version);
            println!("Tensors:       {}", info.tensor_count);
            println!(
                "Data offset:   {} (align {})",
                info.data_offset, info.alignment
            );
            println!("Architecture:  {}", info.architecture);
            if let Some(name) = info.name {
                println!("Model name:    {name}");
            }
            println!(
                "Layers:        {}",
                info.block_count
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "unknown".into())
            );
            println!(
                "Embedding:     {}",
                info.embedding_length
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "unknown".into())
            );
            println!(
                "Heads:         {}",
                info.head_count
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "unknown".into())
            );
            println!(
                "Context len:   {}",
                info.context_length
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "unknown".into())
            );
            println!(
                "Chat template: {} (embedded in GGUF: {})",
                tpl.name(),
                info.chat_template.is_some()
            );
            if hash {
                println!("BLAKE3:        {}", blake3_file(&path)?);
            }
        }
        Commands::Tensors { path, limit } => {
            let info = inspect_gguf_file(&path)?;
            let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
            for t in &info.tensors {
                *counts.entry(t.type_name()).or_insert(0) += 1;
            }
            println!(
                "{} ({} tensors, data_offset={}):",
                path.display(),
                info.tensor_count,
                info.data_offset
            );
            let summary: Vec<String> = counts.iter().map(|(k, v)| format!("{k}: {v}")).collect();
            println!("Quant types: {}\n", summary.join(", "));
            for t in info.tensors.iter().take(limit) {
                println!(
                    "  {:<36} {:<6} dims={:?} offset={}",
                    t.name,
                    t.type_name(),
                    t.dims,
                    t.offset
                );
            }
        }
        Commands::Template {
            arch,
            prompt,
            system,
        } => {
            let tpl = ChatTemplate::detect_from_arch(&arch);
            print!("{}", tpl.format_single_turn(&system, &prompt));
        }
        Commands::Run {
            path,
            prompt,
            max_tokens,
            max_seq,
            raw,
            system,
        } => {
            let model = LlamaModel::load(&path, max_seq)?;
            let mut state = RunState::new(&model);
            let tpl = ChatTemplate::detect(
                &model.summary.architecture,
                model.summary.name.as_deref(),
                model.summary.chat_template.as_deref(),
            );
            let input = if raw {
                prompt.clone()
            } else {
                tpl.format_single_turn(&system, &prompt)
            };
            println!(
                "Loaded {} ({}L, {}d, {}h/{}kv, template={})",
                model.summary.name.as_deref().unwrap_or("unknown"),
                model.n_layers,
                model.dim,
                model.n_heads,
                model.n_kv_heads,
                if raw { "raw" } else { tpl.name() }
            );
            if raw {
                print!("{prompt}");
                io::stdout().flush()?;
            }
            let t0 = Instant::now();
            let (generated, gen_secs) = generate(&model, &mut state, &input, max_tokens)?;
            println!(
                "\n[generated {generated} tokens in {gen_secs:.2}s ({:.2} tok/s) | total {:.2}s]",
                if gen_secs > 0.0 {
                    generated as f64 / gen_secs
                } else {
                    0.0
                },
                t0.elapsed().as_secs_f64()
            );
        }
        Commands::Chat {
            path,
            max_tokens,
            max_seq,
            system,
        } => {
            let model = LlamaModel::load(&path, max_seq)?;
            let mut state = RunState::new(&model);
            let tpl = ChatTemplate::detect(
                &model.summary.architecture,
                model.summary.name.as_deref(),
                model.summary.chat_template.as_deref(),
            );
            println!(
                "Loaded {} (template={}). Type 'exit' to quit.\n",
                model.summary.name.as_deref().unwrap_or("unknown"),
                tpl.name()
            );
            let stdin = io::stdin();
            loop {
                print!("you> ");
                io::stdout().flush()?;
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 {
                    break;
                }
                let msg = line.trim();
                if msg.is_empty() {
                    continue;
                }
                if msg.eq_ignore_ascii_case("exit") || msg.eq_ignore_ascii_case("quit") {
                    break;
                }
                print!("axion> ");
                io::stdout().flush()?;
                let formatted = tpl.format_single_turn(&system, msg);
                let (generated, gen_secs) = generate(&model, &mut state, &formatted, max_tokens)?;
                println!(
                    "[{generated} tok, {:.2} tok/s]\n",
                    if gen_secs > 0.0 {
                        generated as f64 / gen_secs
                    } else {
                        0.0
                    }
                );
            }
        }
    }

    Ok(())
}
