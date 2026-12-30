use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Result};
use axion_core::{
    default_catalog, evaluate_fit, ChatMessage, ChatRole, ChatTemplate, HardwareProfile,
};
use axion_engine::gguf::{blake3_file, inspect_gguf_file};
use axion_engine::runtime::{sample_token, InferenceSession, LlamaModel, SamplerConfig};

use crate::config::{config_path, ModelConfig};
use crate::output::{fmt_opt_u64, GenerationStats, Utf8StreamWriter};

pub fn cmd_doctor() -> Result<()> {
    let hw = HardwareProfile::detect();
    let mut out = io::stdout().lock();
    writeln!(out, "CPU cores:        {}", hw.cpu_cores)?;
    writeln!(out, "Total RAM:        {:.1} GB", hw.total_ram_gb)?;
    writeln!(out, "Available RAM:    {:.1} GB", hw.available_ram_gb)?;
    writeln!(out, "Recommended tier: {}", hw.recommended_tier().label())?;
    writeln!(out, "Suggested ctx:    {}", hw.recommended_context())?;
    Ok(())
}

pub fn cmd_models() -> Result<()> {
    let hw = HardwareProfile::detect();
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Detected PC: {} cores, {:.1} GB RAM (recommended tier: {})\n",
        hw.cpu_cores,
        hw.total_ram_gb,
        hw.recommended_tier().label()
    )?;
    for spec in default_catalog() {
        let fit = evaluate_fit(&hw, &spec);
        writeln!(
            out,
            "[{:<8}] [{:<7}] {:<24} {:<3} {:<6} ~{:.1} GB disk  - {}",
            fit.label(),
            spec.support.label(),
            spec.display_name,
            spec.tier.label(),
            spec.quant,
            spec.approx_disk_gb,
            spec.best_for
        )?;
    }

    let cfg = ModelConfig::load();
    if cfg.default_model.is_some() || !cfg.aliases.is_empty() {
        writeln!(out, "\nSaved local models ({}):", config_path().display())?;
        if let Some(def) = &cfg.default_model {
            writeln!(out, "  default -> {}", def.display())?;
        }
        for (alias, path) in &cfg.aliases {
            writeln!(out, "  {alias:<7} -> {}", path.display())?;
        }
    }
    Ok(())
}

pub fn cmd_use(path: &Path, name: Option<&str>) -> Result<()> {
    if !path.exists() {
        bail!("model file not found: {}", path.display());
    }
    let mut cfg = ModelConfig::load();
    cfg.set_model(path, name);
    cfg.save()?;
    let mut out = io::stdout().lock();
    if let Some(alias) = name {
        writeln!(
            out,
            "Saved alias '{alias}' and set default -> {}",
            path.display()
        )?;
    } else {
        writeln!(out, "Set default model -> {}", path.display())?;
    }
    writeln!(out, "Now just run: axion")?;
    Ok(())
}

pub fn cmd_inspect(path: &Path, hash: bool) -> Result<()> {
    let info = inspect_gguf_file(path)?;
    let tpl = ChatTemplate::detect(
        &info.architecture,
        info.name.as_deref(),
        info.chat_template.as_deref(),
    );
    let mut out = io::stdout().lock();
    writeln!(out, "File:          {}", path.display())?;
    writeln!(out, "Size:          {:.1} MB", info.file_size_mb)?;
    writeln!(out, "GGUF version:  {}", info.version)?;
    writeln!(out, "Tensors:       {}", info.tensor_count)?;
    writeln!(
        out,
        "Data offset:   {} (align {})",
        info.data_offset, info.alignment
    )?;
    writeln!(out, "Architecture:  {}", info.architecture)?;
    if let Some(name) = info.name {
        writeln!(out, "Model name:    {name}")?;
    }
    writeln!(out, "Layers:        {}", fmt_opt_u64(info.block_count))?;
    writeln!(out, "Embedding:     {}", fmt_opt_u64(info.embedding_length))?;
    writeln!(out, "Heads:         {}", fmt_opt_u64(info.head_count))?;
    writeln!(out, "Context len:   {}", fmt_opt_u64(info.context_length))?;
    writeln!(
        out,
        "Chat template: {} (embedded in GGUF: {})",
        tpl.name(),
        info.chat_template.is_some()
    )?;
    if hash {
        writeln!(out, "BLAKE3:        {}", blake3_file(path)?)?;
    }
    Ok(())
}

pub fn cmd_tensors(path: &Path, limit: usize) -> Result<()> {
    let info = inspect_gguf_file(path)?;
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for t in &info.tensors {
        *counts.entry(t.type_name()).or_insert(0) += 1;
    }
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "{} ({} tensors, data_offset={}):",
        path.display(),
        info.tensor_count,
        info.data_offset
    )?;
    let summary: Vec<String> = counts.iter().map(|(k, v)| format!("{k}: {v}")).collect();
    writeln!(out, "Quant types: {}\n", summary.join(", "))?;
    for t in info.tensors.iter().take(limit) {
        writeln!(
            out,
            "  {:<36} {:<6} dims={:?} offset={}",
            t.name,
            t.type_name(),
            t.dims,
            t.offset
        )?;
    }
    Ok(())
}

pub fn cmd_template(arch: &str, prompt: &str, system: &str) -> Result<()> {
    let tpl = ChatTemplate::detect_from_arch(arch);
    let mut out = io::stdout().lock();
    write!(out, "{}", tpl.format_single_turn(system, prompt))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn generate<W: Write>(
    model: &LlamaModel,
    session: &mut InferenceSession<'_>,
    writer: &mut Utf8StreamWriter<W>,
    formatted_prompt: &str,
    max_tokens: usize,
    sampler: SamplerConfig,
    rng_state: &mut u64,
    cached_ids: &mut Vec<usize>,
    show_prefill: bool,
) -> Result<(usize, std::time::Duration, String)> {
    let prompt_ids = model.tokenizer.encode(formatted_prompt);
    if prompt_ids.is_empty() {
        bail!("prompt encoded to 0 tokens");
    }

    // Reuse KV cache for matching token prefix; keep at least 1 token to compute fresh logits.
    let raw_lcp = cached_ids
        .iter()
        .zip(prompt_ids.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let max_reuse = session.position().min(prompt_ids.len().saturating_sub(1));
    let lcp = raw_lcp.min(max_reuse);
    session.truncate(lcp);

    let new_tokens = prompt_ids.len().saturating_sub(lcp);
    if show_prefill && new_tokens >= 6 {
        let mut stderr = io::stderr().lock();
        let _ = write!(stderr, "[reading {new_tokens} new token(s)...]");
        let _ = stderr.flush();
    }

    let mut last_next = 0usize;
    for &id in &prompt_ids[lcp..] {
        if session.position() >= model.max_seq_len {
            break;
        }
        let logits = session.forward(id)?;
        last_next = sample_token(logits, sampler, rng_state);
    }

    if show_prefill && new_tokens >= 6 {
        let mut stderr = io::stderr().lock();
        let _ = write!(stderr, "\r{}\r", " ".repeat(36));
        let _ = stderr.flush();
    }

    cached_ids.clear();
    cached_ids.extend_from_slice(&prompt_ids[..prompt_ids.len().min(model.max_seq_len)]);

    let mut generated = 0usize;
    let mut reply_bytes = Vec::new();
    let gen_start = Instant::now();
    for _ in 0..max_tokens {
        if session.position() >= model.max_seq_len {
            break;
        }
        if model.tokenizer.is_stop_token(last_next) {
            break;
        }
        let tok_bytes = model.tokenizer.decode_token_bytes(last_next);
        reply_bytes.extend_from_slice(&tok_bytes);
        writer.push_bytes(&tok_bytes)?;
        cached_ids.push(last_next);
        generated += 1;
        let logits = session.forward(last_next)?;
        last_next = sample_token(logits, sampler, rng_state);
    }
    writer.finish()?;
    let reply_text = String::from_utf8_lossy(&reply_bytes).into_owned();
    Ok((generated, gen_start.elapsed(), reply_text))
}

fn fit_history_prompt(
    model: &LlamaModel,
    tpl: ChatTemplate,
    history: &mut Vec<ChatMessage>,
) -> String {
    let budget = model.max_seq_len.saturating_sub(16);
    loop {
        let augmented = axion_core::augment_messages_with_kb(history);
        let formatted = tpl.format_multi_turn(&augmented);
        let token_len = model.tokenizer.encode(&formatted).len();
        if token_len <= budget || history.len() <= 2 {
            return formatted;
        }
        history.remove(1);
        if history.len() > 2 && history[1].role == ChatRole::Assistant {
            history.remove(1);
        }
    }
}

pub fn cmd_tool(call: &str) -> Result<()> {
    match axion_core::dispatch_tool(call) {
        Ok(out) => {
            println!("{out}");
            Ok(())
        }
        Err(err) => anyhow::bail!("{err}"),
    }
}

pub fn cmd_verify_rust(target: &str, miri: bool) -> Result<()> {
    let source = if Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let target_path = std::path::Path::new(target);
    let is_manifest = target_path.file_name().is_some_and(|n| n == "Cargo.toml") && target_path.exists();
    let res = if miri && is_manifest {
        crate::rust_loop::verify_rust_miri(target_path, 180)
    } else if is_manifest {
        crate::rust_loop::verify_rust_workspace(target_path, 120)
    } else {
        let code = axion_core::rust_verify::extract_rust_block(&source).unwrap_or(source);
        crate::rust_loop::verify_rust_snippet(&code, 15)
    };
    println!("{}", axion_core::rust_verify::format_compiler_feedback(&res));
    if !res.is_clean() {
        bail!("rust verification failed");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_run(
    target: &str,
    prompt: &str,
    max_tokens: usize,
    max_seq: usize,
    raw: bool,
    system: &str,
    sampler: SamplerConfig,
    force_think: bool,
    force_verify: bool,
) -> Result<()> {
    use axion_core::{build_verify_prompt, route_prompt, select_alias, system_prompt_for, solve_prompt_linear, verify_prompt_draft, ReasoningMode};
    let cfg = ModelConfig::load();
    let is_auto = target.eq_ignore_ascii_case("auto");
    let mut reasoning_mode = if force_verify {
        ReasoningMode::Verify
    } else if force_think {
        ReasoningMode::Think
    } else {
        ReasoningMode::Direct
    };
    let resolved_target = if is_auto {
        let rt0 = Instant::now();
        let decision = route_prompt(prompt);
        let rt_us = rt0.elapsed().as_micros();
        if !force_think && !force_verify {
            reasoning_mode = decision.reasoning;
        }
        let aliases: Vec<String> = cfg.aliases.keys().cloned().collect();
        let picked = select_alias(&decision, &aliases).map(str::to_string);
        picked.as_ref().map_or_else(
            || target.to_string(),
            |alias| {
                eprintln!(
                    "[router: {} · {} | {}.{:03}ms | reason={} | est_tok={}]",
                    alias,
                    reasoning_mode.label(),
                    rt_us / 1000,
                    rt_us % 1000,
                    decision.reason,
                    decision.est_tokens,
                );
                alias.clone()
            },
        )
    } else {
        target.to_string()
    };
    let path = cfg
        .resolve(if is_auto && resolved_target == "auto" { None } else { Some(&resolved_target) })
        .ok_or_else(|| anyhow::anyhow!("no model found for '{target}'"))?;
    if axion_engine::gguf::inspect_gguf_file(&path)
        .is_ok_and(|info| info.architecture.eq_ignore_ascii_case("mamba2"))
    {
        let model = axion_engine::ssm::Mamba2Model::load(&path)?;
        let mut rng_state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut session = model.new_session();
        let prompt_ids = model.tokenizer.encode(prompt);
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "Loaded {} (Mamba-2, {}L, {}d, {}h, d_state={}, O(1) state={:.2} MB)",
            model.summary.name.as_deref().unwrap_or("unknown"),
            model.n_layers,
            model.d_model,
            model.n_heads,
            model.state_size,
            session.state_bytes() as f64 / (1024.0 * 1024.0),
        )?;
        let t0 = std::time::Instant::now();
        let mut last_tok = 0usize;
        for &tid in &prompt_ids {
            let logits = model.forward_token(tid, &mut session);
            last_tok = axion_engine::runtime::sampling::sample_token(logits, sampler, &mut rng_state);
        }
        let t_gen = std::time::Instant::now();
        let mut generated = 0usize;
        let mut pending = Vec::<u8>::new();
        for _ in 0..max_tokens {
            if model.tokenizer.is_stop_token(last_tok) {
                break;
            }
            pending.extend_from_slice(&model.tokenizer.decode_token_bytes(last_tok));
            if let Ok(s) = std::str::from_utf8(&pending) {
                write!(out, "{s}")?;
                out.flush()?;
                pending.clear();
            }
            generated += 1;
            let logits = model.forward_token(last_tok, &mut session);
            last_tok = axion_engine::runtime::sampling::sample_token(logits, sampler, &mut rng_state);
        }
        let gen_s = t_gen.elapsed().as_secs_f64();
        let tot_s = t0.elapsed().as_secs_f64();
        let tps = if gen_s > 0.0 { generated as f64 / gen_s } else { 0.0 };
        writeln!(out, "\n\n[generated {generated} tokens in {gen_s:.2}s ({tps:.2} tok/s) | total {tot_s:.2}s | O(1) state]")?;
        return Ok(());
    }
    let model = LlamaModel::load(&path, max_seq)?;
    let mut session = model.new_session();
    let tpl = ChatTemplate::detect(
        &model.summary.architecture,
        model.summary.name.as_deref(),
        model.summary.chat_template.as_deref(),
    );
    let is_code_prompt = !raw && route_prompt(prompt).intent == axion_core::router::Intent::Code;
    let is_py = !raw && axion_core::py_kb::is_py_prompt(prompt);
    let py_pats = if is_py {
        axion_core::retrieve_py_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let is_asm = !raw && !is_py && axion_core::asm_kb::is_asm_prompt(prompt);
    let asm_pats = if is_asm {
        axion_core::retrieve_asm_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let is_zig = !raw && !is_py && !is_asm && axion_core::zig_kb::is_zig_prompt(prompt);
    let zig_pats = if is_zig {
        axion_core::retrieve_zig_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let is_cpp = !raw && !is_py && !is_asm && !is_zig && axion_core::cpp_kb::is_cpp_prompt(prompt);
    let cpp_pats = if is_cpp {
        axion_core::retrieve_cpp_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let is_c = !raw && !is_py && !is_asm && !is_zig && !is_cpp && axion_core::c_kb::is_c_prompt(prompt);
    let c_pats = if is_c {
        axion_core::retrieve_c_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let is_go = axion_core::go_kb::is_go_prompt(prompt);
    let go_pats = if is_go && !is_py {
        axion_core::go_kb::retrieve_go_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let is_sql = axion_core::sql_kb::is_sql_prompt(prompt);
    let sql_pats = if is_sql && !is_py && !is_go {
        axion_core::sql_kb::retrieve_sql_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let is_ts = axion_core::ts_kb::is_ts_prompt(prompt);
    let ts_pats = if is_ts && !is_py && !is_go && !is_sql {
        axion_core::ts_kb::retrieve_ts_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let is_sh = axion_core::sh_kb::is_sh_prompt(prompt);
    let is_cs = axion_core::cs_kb::is_cs_prompt(prompt);
    let is_java = axion_core::java_kb::is_java_prompt(prompt);
    let is_kt = axion_core::kt_kb::is_kt_prompt(prompt);
    let is_swift = axion_core::swift_kb::is_swift_prompt(prompt);
    let is_js = axion_core::js_kb::is_js_prompt(prompt);
    let js_pats = if is_js && !is_ts && !is_py && !is_go && !is_sql {
        axion_core::js_kb::retrieve_js_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let sh_pats = if !raw && is_sh {
        axion_core::sh_kb::retrieve_sh_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let cs_pats = if !raw && is_cs {
        axion_core::cs_kb::retrieve_cs_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let java_pats = if !raw && is_java {
        axion_core::java_kb::retrieve_java_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let kt_pats = if !raw && is_kt {
        axion_core::kt_kb::retrieve_kt_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let swift_pats = if !raw && is_swift {
        axion_core::swift_kb::retrieve_swift_patterns(prompt, 1)
    } else {
        Vec::new()
    };
    let rust_pats = if is_code_prompt && !is_js && !is_swift && !is_kt && !is_java && !is_cs && !is_sh && !is_ts && !is_sql && !is_go && !is_py && !is_asm && !is_zig && !is_cpp && !is_c {
        axion_core::retrieve_rust_patterns(prompt, 2)
    } else {
        Vec::new()
    };
    let sys_prompt = if !raw && !sh_pats.is_empty() {
        let ids: Vec<&str> = sh_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[sh-kb: injected {} pattern(s): {}]",
            sh_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::sh_kb::format_sh_context(&sh_pats);
        Cow::Owned(format!(
            "{system}\nWrite safe Bash (`set -euo pipefail`, quoted variables, `trap EXIT`, never `rm -rf /` or `curl | sh`) or PowerShell (`$ErrorActionPreference = 'Stop'`, never `Invoke-Expression`). Output ONLY one fenced code block.\n\n{ctx}"
        ))
    } else if !raw && !cs_pats.is_empty() {
        let ids: Vec<&str> = cs_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[cs-kb: injected {} pattern(s): {}]",
            cs_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::cs_kb::format_cs_context(&cs_pats);
        Cow::Owned(format!(
            "{system}\nWrite safe C# (.NET 8/9): zero `.Result`/`.Wait()`, zero `async void` outside event handlers, zero `!.`, use `Span<T>`, `readonly record struct`, `using var`, and `System.Threading.Channels`. Output ONLY one ```csharp block.\n\n{ctx}"
        ))
    } else if !raw && !java_pats.is_empty() {
        let ids: Vec<&str> = java_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[java-kb: injected {} pattern(s): {}]",
            java_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::java_kb::format_java_context(&java_pats);
        Cow::Owned(format!(
            "{system}\nWrite safe Java 21+: zero raw `new Thread(`, zero empty `catch {{}}`, zero `return null;`, zero SQL string concatenation, use records, sealed interfaces, `try-with-resources`, and virtual threads. Output ONLY one ```java block.\n\n{ctx}"
        ))
    } else if !raw && !kt_pats.is_empty() {
        let ids: Vec<&str> = kt_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[kt-kb: injected {} pattern(s): {}]",
            kt_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::kt_kb::format_kt_context(&kt_pats);
        Cow::Owned(format!(
            "{system}\nWrite safe Kotlin 2.0+: zero `!!`, zero `GlobalScope`, always rethrow `CancellationException`, use sealed interfaces/exhaustive `when`, `@JvmInline value class`, and direct `ByteBuffer` JNI. Output ONLY one ```kotlin block.\n\n{ctx}"
        ))
    } else if !raw && !swift_pats.is_empty() {
        let ids: Vec<&str> = swift_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[swift-kb: injected {} pattern(s): {}]",
            swift_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::swift_kb::format_swift_context(&swift_pats);
        Cow::Owned(format!(
            "{system}\nWrite safe Swift 6: zero force-unwrap (`!`), `try!`, `as!`, or unjustified `fatalError`/`@unchecked Sendable`; use `guard let`/`if let`, `[weak self]` in escaping closures, value types/actors, and zero-copy `UnsafeBufferPointer` FFI. Output ONLY one ```swift block.\n\n{ctx}"
        ))
    } else if !raw && !go_pats.is_empty() {
        let ids: Vec<&str> = go_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[go-kb: injected {} pattern(s): {}]",
            go_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::go_kb::format_go_context(&go_pats);
        Cow::Owned(format!(
            "{system}\nWrite safe, idiomatic Go 1.26 (handle all errors explicitly with `if err != nil` and `%w`, import every package used including `sync/atomic`, pass `*sync.Mutex` by pointer, bound goroutines with `sync.WaitGroup`/`context.Context`). Start immediately with ```go and end with ```.\n\n{ctx}"
        ))
    } else if !raw && !js_pats.is_empty() {
        let ids: Vec<&str> = js_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[js-kb: injected {} pattern(s): {}]",
            js_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::js_kb::format_js_context(&js_pats);
        Cow::Owned(format!(
            "{system}\nWrite safe ES2024+ JavaScript (use const/let never var, strict ===/!==, no eval/innerHTML/__proto__). Start immediately with ```js and end with ```.\n\n{ctx}"
        ))
    } else if !raw && !ts_pats.is_empty() {
        let ids: Vec<&str> = ts_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[ts-kb: injected {} pattern(s): {}]",
            ts_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::ts_kb::format_ts_context(&ts_pats);
        Cow::Owned(format!(
            "{system}\nWrite strict TypeScript (no `: any`, `as any`, `@ts-ignore`, `!.`, `eval`, or `innerHTML`; use `unknown` + type guards and handle `undefined`). Start immediately with ```ts and end with ```.\n\n{ctx}"
        ))
    } else if !raw && !sql_pats.is_empty() {
        let ids: Vec<&str> = sql_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[sql-kb: injected {} pattern(s): {}]",
            sql_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::sql_kb::format_sql_context(&sql_pats);
        Cow::Owned(format!(
            "{system}\nWrite safe, optimized SQL (no SELECT *, DROP TABLE, TRUNCATE, DELETE/UPDATE without WHERE, string interpolation, or CROSS JOIN). Start immediately with ```sql and end with ```.\n\n{ctx}"
        ))
    } else if !raw && !py_pats.is_empty() {
        let ids: Vec<&str> = py_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[py-kb: injected {} pattern(s): {}]",
            py_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::format_py_context(&py_pats);
        Cow::Owned(format!(
            "{system}\nWrite safe typed Python 3 (no eval/exec/pickle/shell=True, no mutable defaults, use `is None`). Start immediately with ```python and end with ```.\n\n{ctx}"
        ))
    } else if !raw && !asm_pats.is_empty() {
        let ids: Vec<&str> = asm_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[asm-kb: injected {} pattern(s): {}]",
            asm_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::format_asm_context(&asm_pats);
        Cow::Owned(format!(
            "{system}\nUse GNU assembler syntax (AT&T for x86_64 with % registers, AAPCS64 for ARM64). Preserve callee-saved registers and emit vzeroupper after AVX2 ymm usage. Start immediately with ```asm and end with ```. No prose or explanations.\n\n{ctx}"
        ))
    } else if !raw && !zig_pats.is_empty() {
        let ids: Vec<&str> = zig_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[zig-kb: injected {} pattern(s): {}]",
            zig_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::format_zig_context(&zig_pats);
        Cow::Owned(format!(
            "{system}\nWrite safe Zig 0.17.1. Only accept std.mem.Allocator if the task requires allocation (with defer/errdefer). Avoid @panic and catch unreachable. For wrapping multiplication use *%= (never *= % or *=). Return only one complete ```zig code block with no extra prose.\n\n{ctx}"
        ))
    } else if !raw && !cpp_pats.is_empty() {
        let ids: Vec<&str> = cpp_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[cpp-kb: injected {} pattern(s): {}]",
            cpp_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::format_cpp_context(&cpp_pats);
        Cow::Owned(format!(
            "{system}\nInclude only the minimal C++20 headers actually used by the code. No raw new/delete, no old-style casts, no using namespace std;. Return only one complete ```cpp code block with no extra prose.\n\n{ctx}"
        ))
    } else if !raw && !c_pats.is_empty() {
        let ids: Vec<&str> = c_pats.iter().map(|p| p.id).collect();
        eprintln!(
            "[c-kb: injected {} pattern(s): {}]",
            c_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::format_c_context(&c_pats);
        Cow::Owned(format!(
            "{system}\nInclude required C17 standard headers (<stddef.h>, <stdint.h>, <stdlib.h>, <string.h>, <stdio.h> as needed). Do NOT redefine standard macros like SIZE_MAX, INT32_MAX, INT32_MIN, NULL, or errno. Return only one complete ```c code block with no extra prose.\n\n{ctx}"
        ))
    } else if raw {
        Cow::Borrowed(system)
    } else if !rust_pats.is_empty() {
        let ids: Vec<&str> = rust_pats.iter().map(|pat| pat.id).collect();
        eprintln!(
            "[rust-kb: injected {} pattern(s): {}]",
            rust_pats.len(),
            ids.join(", ")
        );
        let ctx = axion_core::format_rust_context(&rust_pats);
        Cow::Owned(format!(
            "{system}\nReturn only a single ```rust code block with no extra prose.\n\n{ctx}"
        ))
    } else if is_code_prompt && reasoning_mode == ReasoningMode::Verify {
        Cow::Owned(format!(
            "{system}\nReturn only a single ```rust code block with no extra prose."
        ))
    } else {
        let cards = axion_core::retrieve_knowledge_cards(prompt, 2);
        let base_sys = system_prompt_for(system, reasoning_mode);
        if cards.is_empty() {
            Cow::Owned(base_sys)
        } else {
            let ids: Vec<&str> = cards.iter().map(|c| c.id).collect();
            eprintln!(
                "[kb: injected {} card(s): {}]",
                cards.len(),
                ids.join(", ")
            );
            let ctx = axion_core::format_knowledge_context(&cards);
            Cow::Owned(format!("{base_sys}\n\n{ctx}"))
        }
    };
    let input: Cow<'_, str> = if raw {
        Cow::Borrowed(prompt)
    } else {
        Cow::Owned(tpl.format_single_turn(&sys_prompt, prompt))
    };

    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Loaded {} ({}L, {}d, {}h/{}kv, template={}, temp={:.2}, top_p={:.2})",
        model.summary.name.as_deref().unwrap_or("unknown"),
        model.n_layers,
        model.dim,
        model.n_heads,
        model.n_kv_heads,
        if raw { "raw" } else { tpl.name() },
        sampler.temperature,
        sampler.top_p
    )?;
    if raw {
        write!(out, "{prompt}")?;
        out.flush()?;
    }

    let t0 = Instant::now();
    let mut rng_state = sampler.seed;
    let mut cached_ids = Vec::new();
    let (generated, gen_elapsed, _) = if reasoning_mode == ReasoningMode::Verify && !raw {
        let mut draft_bytes = Vec::new();
        let (g1, e1, s1) = {
            let mut draft_stream = Utf8StreamWriter::new(&mut draft_bytes);
            generate(
                &model,
                &mut session,
                &mut draft_stream,
                &input,
                max_tokens,
                sampler,
                &mut rng_state,
                &mut cached_ids,
                false,
            )?
        };
        let draft_text = String::from_utf8_lossy(&draft_bytes);
        let draft_trimmed = draft_text.trim();
        let math_verdict = verify_prompt_draft(prompt, draft_trimmed);
        if let Some(ref verdict) = math_verdict {
            writeln!(out, "{verdict}")?;
            out.flush()?;
            if verdict.contains("PASS") {
                writeln!(out, "{draft_trimmed}")?;
                out.flush()?;
                let _ = axion_core::append_trace(
                    &axion_core::default_trace_path(),
                    &axion_core::VerifiedTrace {
                        kind: "math_verify",
                        model: &resolved_target,
                        prompt,
                        response: draft_trimmed,
                        verdict,
                        elapsed_ms: u64::try_from(e1.as_millis()).unwrap_or(u64::MAX),
                    },
                );
                (g1, e1, s1)
            } else if let Some((exact_verdict, root)) = solve_prompt_linear(prompt) {
                writeln!(out, "{exact_verdict}")?;
                writeln!(out, "Final answer: {root}")?;
                out.flush()?;
                let exact_resp = format!("Final answer: {root}");
                let _ = axion_core::append_trace(
                    &axion_core::default_trace_path(),
                    &axion_core::VerifiedTrace {
                        kind: "math_solve_exact",
                        model: &resolved_target,
                        prompt,
                        response: &exact_resp,
                        verdict: &exact_verdict,
                        elapsed_ms: u64::try_from(e1.as_millis()).unwrap_or(u64::MAX),
                    },
                );
                (g1, e1, s1)
            } else {
                writeln!(
                    out,
                    "[verify: math check failed, running pass 2 ({g1} tok draft in {:.2}s)...]",
                    e1.as_secs_f64()
                )?;
                out.flush()?;
                let verify_user = format!(
                    "{}\n\nDETERMINISTIC CHECK: {verdict}\nYour draft answer is mathematically WRONG. Recompute step by step and output the corrected Final answer.",
                    build_verify_prompt(prompt, draft_trimmed)
                );
                let verify_input = tpl.format_single_turn(&sys_prompt, &verify_user);
                session.reset();
                cached_ids.clear();
                let mut stream = Utf8StreamWriter::new(&mut out);
                let (g2, e2, stop) = generate(
                    &model,
                    &mut session,
                    &mut stream,
                    &verify_input,
                    max_tokens,
                    sampler,
                    &mut rng_state,
                    &mut cached_ids,
                    false,
                )?;
                (g1 + g2, e1 + e2, stop)
            }
        } else if let Some(call) = axion_core::extract_tool_call(draft_trimmed) {
            let tool_out = match axion_core::dispatch_tool(call) {
                Ok(res) => res,
                Err(err) => format!("[tool-error] {err}"),
            };
            writeln!(out, "[tool: {call}] -> {tool_out}")?;
            out.flush()?;
            let verify_user = format!(
                "{}\n\nVERIFIED TOOL OUTPUT: {tool_out}\nUse this exact verified output to write the final answer.",
                build_verify_prompt(prompt, draft_trimmed)
            );
            let verify_input = tpl.format_single_turn(&sys_prompt, &verify_user);
            session.reset();
            cached_ids.clear();
            let mut verify_bytes = Vec::new();
            let (g2, e2, stop) = {
                let mut stream = Utf8StreamWriter::new(&mut verify_bytes);
                generate(
                    &model,
                    &mut session,
                    &mut stream,
                    &verify_input,
                    max_tokens,
                    sampler,
                    &mut rng_state,
                    &mut cached_ids,
                    false,
                )?
            };
            let verify_text = String::from_utf8_lossy(&verify_bytes);
            let verify_trimmed = verify_text.trim();
            writeln!(out, "{verify_trimmed}")?;
            if let Some(py_code) = axion_core::py_verify::extract_py_block(verify_trimmed) {
                let res = crate::py_loop::verify_py_snippet(&py_code, 15);
                let verdict = axion_core::py_verify::format_py_feedback(&res);
                writeln!(out, "{verdict}")?;
                if res.is_clean() {
                    let trace_path = axion_core::trace::default_trace_path();
                    let model_label = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("unknown");
                    let elapsed_ms = u64::try_from((e1 + e2).as_millis()).unwrap_or(u64::MAX);
                    let trace = axion_core::trace::VerifiedTrace {
                        kind: "py_verify",
                        model: model_label,
                        prompt,
                        response: verify_trimmed,
                        verdict: &verdict,
                        elapsed_ms,
                    };
                    let _ = axion_core::trace::append_trace(&trace_path, &trace);
                }
            }
            out.flush()?;
            (g1 + g2, e1 + e2, stop)
        } else if let Some(rust_code) = axion_core::rust_verify::extract_rust_block(draft_trimmed) {
            const MAX_RUST_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::rust_loop::verify_rust_snippet(&rust_code, 15);
            if res1.is_clean() {
                writeln!(out, "[rust-verify: PASS]")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "rust_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: "[rust-verify: PASS]",
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior Rust compiler-repair assistant. Apply the compiler help hint exactly. Output only valid, panic-free Rust code in a single ```rust block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = rust_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::rust_verify::format_compiler_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_RUST_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_RUST_PASSES} to repair Rust snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nKeep the exact function name and signature. Output ONLY one ```rust code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(220),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::rust_verify::extract_rust_block(repair_trimmed)
                    {
                        let res = crate::rust_loop::verify_rust_snippet(&repaired_code, 15);
                        if res.is_clean() {
                            writeln!(out, "[rust-verify: PASS (pass {pass})]")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "rust_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: "[rust-verify: PASS]",
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::rust_verify::format_compiler_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if repaired_code.trim() == last_code.trim() {
                            writeln!(
                                out,
                                "[rust-verify: FAIL] Model repeated identical failing code on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[rust-verify: FAIL] No ```rust block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```rust code block. Output ONLY one valid ```rust code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some((sh_kind, sh_code)) = axion_core::sh_verify::extract_sh_block(draft_trimmed) {
            const MAX_SH_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let fence = match sh_kind {
                axion_core::sh_verify::ShellKind::Bash => "bash",
                axion_core::sh_verify::ShellKind::PowerShell => "powershell",
            };
            let res1 = crate::sh_loop::verify_sh_snippet(sh_kind, &sh_code, 15);
            if res1.is_clean() {
                let verdict = axion_core::sh_verify::format_sh_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "sh_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior Bash & PowerShell repair assistant. Always include `set -euo pipefail` (Bash) or `$ErrorActionPreference = 'Stop'` (PowerShell). Quote all variables, remove rm -rf /, curl | sh, Invoke-Expression, and fix every syntax/shellcheck error. Output ONLY one fenced code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = sh_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::sh_verify::format_sh_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_SH_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_SH_PASSES} to repair {fence} script ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nOutput ONLY one ```{fence} code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(240),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some((rk, repaired_code)) =
                        axion_core::sh_verify::extract_sh_block(repair_trimmed)
                    {
                        let res = crate::sh_loop::verify_sh_snippet(rk, &repaired_code, 15);
                        if res.is_clean() {
                            let verdict = axion_core::sh_verify::format_sh_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "sh_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::sh_verify::format_sh_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if norm_code_lines(&repaired_code) == norm_code_lines(&last_code) {
                            writeln!(
                                out,
                                "[sh-verify: FAIL] Model repeated identical failing script on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[sh-verify: FAIL] No ```{fence} block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = format!(
                            "Your previous reply did not contain a ```{fence} code block. Output ONLY one valid ```{fence} code block."
                        );
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(cs_code) = axion_core::cs_verify::extract_cs_block(draft_trimmed) {
            const MAX_CS_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::cs_loop::verify_cs_snippet(&cs_code, 45);
            if res1.is_clean() {
                let verdict = axion_core::cs_verify::format_cs_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "cs_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior C# (.NET 8/9) repair assistant. Fix every .Result/.Wait(), async void, !., undocumented unsafe, BinaryFormatter, SQL interpolation, hardcoded secret, and compiler error. Output ONLY one ```csharp code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = cs_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::cs_verify::format_cs_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_CS_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_CS_PASSES} to repair C# snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nOutput ONLY one ```csharp code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(240),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::cs_verify::extract_cs_block(repair_trimmed)
                    {
                        let res = crate::cs_loop::verify_cs_snippet(&repaired_code, 45);
                        if res.is_clean() {
                            let verdict = axion_core::cs_verify::format_cs_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "cs_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::cs_verify::format_cs_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if norm_code_lines(&repaired_code) == norm_code_lines(&last_code) {
                            writeln!(
                                out,
                                "[cs-verify: FAIL] Model repeated identical failing code on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[cs-verify: FAIL] No ```csharp block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```csharp code block. Output ONLY one valid ```csharp code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(java_code) = axion_core::java_verify::extract_java_block(draft_trimmed) {
            const MAX_JAVA_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::java_loop::verify_java_snippet(&java_code, 30);
            if res1.is_clean() {
                let verdict = axion_core::java_verify::format_java_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "java_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior Java 21+ repair assistant. Fix every new Thread(, empty catch {}, return null;, SQL string concatenation, Runtime.getRuntime().exec(, blocking synchronized block, loop String +=, and javac error. Output ONLY one ```java code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = java_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::java_verify::format_java_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_JAVA_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_JAVA_PASSES} to repair Java snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nOutput ONLY one ```java code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(240),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::java_verify::extract_java_block(repair_trimmed)
                    {
                        let res = crate::java_loop::verify_java_snippet(&repaired_code, 30);
                        if res.is_clean() {
                            let verdict = axion_core::java_verify::format_java_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "java_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::java_verify::format_java_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if norm_code_lines(&repaired_code) == norm_code_lines(&last_code) {
                            writeln!(
                                out,
                                "[java-verify: FAIL] Model repeated identical failing code on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[java-verify: FAIL] No ```java block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```java code block. Output ONLY one valid ```java code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(kt_code) = axion_core::kt_verify::extract_kt_block(draft_trimmed) {
            const MAX_KT_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::kt_loop::verify_kt_snippet(&kt_code, 30);
            if res1.is_clean() {
                let verdict = axion_core::kt_verify::format_kt_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "kt_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior Kotlin 2.0+ repair assistant. Fix every !!, GlobalScope, swallowed CancellationException, Runtime.getRuntime().exec, hardcoded secret, and syntax error. Output ONLY one ```kotlin code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = kt_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::kt_verify::format_kt_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_KT_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_KT_PASSES} to repair Kotlin snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nOutput ONLY one ```kotlin code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(240),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::kt_verify::extract_kt_block(repair_trimmed)
                    {
                        let res = crate::kt_loop::verify_kt_snippet(&repaired_code, 30);
                        if res.is_clean() {
                            let verdict = axion_core::kt_verify::format_kt_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "kt_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::kt_verify::format_kt_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if norm_code_lines(&repaired_code) == norm_code_lines(&last_code) {
                            writeln!(
                                out,
                                "[kt-verify: FAIL] Model repeated identical failing code on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[kt-verify: FAIL] No ```kotlin block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```kotlin code block. Output ONLY one valid ```kotlin code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(swift_code) = axion_core::swift_verify::extract_swift_block(draft_trimmed) {
            const MAX_SWIFT_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::swift_loop::verify_swift_snippet(&swift_code, 20);
            if res1.is_clean() {
                let verdict = axion_core::swift_verify::format_swift_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "swift_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior Swift 6 repair assistant. Fix every force-unwrap (!), try!, as!, unjustified fatalError, missing [weak self], unjustified @unchecked Sendable, and syntax error. Output ONLY one ```swift code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = swift_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::swift_verify::format_swift_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_SWIFT_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_SWIFT_PASSES} to repair Swift snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nOutput ONLY one ```swift code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(240),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::swift_verify::extract_swift_block(repair_trimmed)
                    {
                        let res = crate::swift_loop::verify_swift_snippet(&repaired_code, 20);
                        if res.is_clean() {
                            let verdict = axion_core::swift_verify::format_swift_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "swift_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::swift_verify::format_swift_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if norm_code_lines(&repaired_code) == norm_code_lines(&last_code) {
                            writeln!(
                                out,
                                "[swift-verify: FAIL] Model repeated identical failing code on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[swift-verify: FAIL] No ```swift block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```swift code block. Output ONLY one valid ```swift code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(js_code) = axion_core::js_verify::extract_js_block(draft_trimmed) {
            const MAX_JS_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::js_loop::verify_js_snippet(&js_code, 10);
            if res1.is_clean() {
                let verdict = axion_core::js_verify::format_js_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "js_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior JavaScript (ES2024+) repair assistant. Fix every node syntax/runtime error, replace var with const/let, replace ==/!= with ===/!==, and remove eval/innerHTML/__proto__. Output ONLY one ```js code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = js_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::js_verify::format_js_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_JS_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_JS_PASSES} to repair JS snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nOutput ONLY one ```js code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(260),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::js_verify::extract_js_block(repair_trimmed)
                    {
                        let res = crate::js_loop::verify_js_snippet(&repaired_code, 10);
                        if res.is_clean() {
                            let verdict = axion_core::js_verify::format_js_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "js_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::js_verify::format_js_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if norm_code_lines(&repaired_code) == norm_code_lines(&last_code) {
                            writeln!(
                                out,
                                "[js-verify: FAIL] Model repeated identical failing JS on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[js-verify: FAIL] No ```js block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```js code block. Output ONLY one valid ```js code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(ts_code) = axion_core::ts_verify::extract_ts_block(draft_trimmed) {
            const MAX_TS_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::ts_loop::verify_ts_snippet(&ts_code, 20);
            if res1.is_clean() {
                let verdict = axion_core::ts_verify::format_ts_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "ts_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior TypeScript repair assistant. Fix every tsc --strict / noUncheckedIndexedAccess / exactOptionalPropertyTypes error and remove any `: any`, `as any`, `@ts-ignore`, `!.`, `eval`, or `innerHTML`. Output ONLY one ```ts code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = ts_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::ts_verify::format_ts_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_TS_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_TS_PASSES} to repair TypeScript snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nOutput ONLY one ```ts code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(280),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::ts_verify::extract_ts_block(repair_trimmed)
                    {
                        let res = crate::ts_loop::verify_ts_snippet(&repaired_code, 20);
                        if res.is_clean() {
                            let verdict = axion_core::ts_verify::format_ts_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "ts_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::ts_verify::format_ts_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if norm_code_lines(&repaired_code) == norm_code_lines(&last_code) {
                            writeln!(
                                out,
                                "[ts-verify: FAIL] Model repeated identical failing TypeScript on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[ts-verify: FAIL] No ```ts block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```ts code block. Output ONLY one valid ```ts code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(sql_code) = axion_core::sql_verify::extract_sql_block(draft_trimmed) {
            const MAX_SQL_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::sql_loop::verify_sql_snippet(&sql_code, 10);
            if res1.is_clean() {
                let verdict = axion_core::sql_verify::format_sql_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "sql_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior SQL repair assistant (PostgreSQL & SQLite). Fix every syntax, schema, destructive-query, SELECT *, CROSS JOIN, and interpolation error. Output ONLY one ```sql code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = sql_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::sql_verify::format_sql_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_SQL_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_SQL_PASSES} to repair SQL snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nOutput ONLY one ```sql code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(240),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::sql_verify::extract_sql_block(repair_trimmed)
                    {
                        let res = crate::sql_loop::verify_sql_snippet(&repaired_code, 10);
                        if res.is_clean() {
                            let verdict = axion_core::sql_verify::format_sql_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "sql_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::sql_verify::format_sql_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if norm_code_lines(&repaired_code) == norm_code_lines(&last_code) {
                            writeln!(
                                out,
                                "[sql-verify: FAIL] Model repeated identical failing SQL on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[sql-verify: FAIL] No ```sql block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```sql code block. Output ONLY one valid ```sql code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(go_code) = axion_core::go_verify::extract_go_block(draft_trimmed) {
            const MAX_GO_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::go_loop::verify_go_snippet(&go_code, 30);
            if res1.is_clean() {
                let verdict = axion_core::go_verify::format_go_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "go_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior Go 1.26 repair assistant. Fix every gofmt/go vet/race/security error (add any missing stdlib import such as \"sync/atomic\" on undefined errors; on atomic.Int64 call x.Add(1), never atomic.AddInt64(&x, 1)), handle errors with if err != nil, pass *sync.Mutex by pointer, and bound goroutines with WaitGroup/context. Output ONLY one ```go code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = go_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::go_verify::format_go_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_GO_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_GO_PASSES} to repair Go snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nOutput ONLY one ```go code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(280),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::go_verify::extract_go_block(repair_trimmed)
                    {
                        let res = crate::go_loop::verify_go_snippet(&repaired_code, 30);
                        if res.is_clean() {
                            let verdict = axion_core::go_verify::format_go_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "go_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::go_verify::format_go_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if norm_code_lines(&repaired_code) == norm_code_lines(&last_code) {
                            writeln!(
                                out,
                                "[go-verify: FAIL] Model repeated identical failing code on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[go-verify: FAIL] No ```go block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```go code block. Output ONLY one valid ```go code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(py_code) = axion_core::py_verify::extract_py_block(draft_trimmed) {
            const MAX_PY_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::py_loop::verify_py_snippet(&py_code, 15);
            if res1.is_clean() {
                let verdict = axion_core::py_verify::format_py_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "py_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior Python 3 repair assistant. Fix every syntax error, assertion failure, missing container type annotation on empty locals (e.g. set[int], list[int]), security ban, mutable default, bare except, and == None. When order must be preserved, NEVER use list(set(...)); use list(dict.fromkeys(...)) or a seen loop. Output ONLY one ```python code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = py_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::py_verify::format_py_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_PY_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_PY_PASSES} to repair Python snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nOutput ONLY one ```python code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(240),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::py_verify::extract_py_block(repair_trimmed)
                    {
                        let res = crate::py_loop::verify_py_snippet(&repaired_code, 15);
                        if res.is_clean() {
                            let verdict = axion_core::py_verify::format_py_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "py_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::py_verify::format_py_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if norm_code_lines(&repaired_code) == norm_code_lines(&last_code) {
                            writeln!(
                                out,
                                "[py-verify: FAIL] Model repeated identical failing code on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[py-verify: FAIL] No ```python block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```python code block. Output ONLY one valid ```python code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(asm_code) = axion_core::asm_verify::extract_asm_block(draft_trimmed) {
            const MAX_ASM_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::asm_loop::verify_asm_snippet(&asm_code, 15);
            if res1.is_clean() {
                let verdict = axion_core::asm_verify::format_asm_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "asm_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior x86_64/ARM64 assembly repair assistant. Fix every assembler error, callee-saved register leak, stack alignment issue, and missing vzeroupper. Output ONLY one ```asm code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = asm_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::asm_verify::format_asm_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_ASM_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_ASM_PASSES} to repair assembly snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nOutput ONLY one ```asm code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(220),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::asm_verify::extract_asm_block(repair_trimmed)
                    {
                        let res = crate::asm_loop::verify_asm_snippet(&repaired_code, 15);
                        if res.is_clean() {
                            let verdict = axion_core::asm_verify::format_asm_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "asm_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::asm_verify::format_asm_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if repaired_code.trim() == last_code.trim() {
                            writeln!(
                                out,
                                "[asm-verify: FAIL] Model repeated identical failing code on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[asm-verify: FAIL] No ```asm block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```asm code block. Output ONLY one valid ```asm code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(zig_code) = axion_core::zig_verify::extract_zig_block(draft_trimmed) {
            const MAX_ZIG_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::zig_loop::verify_zig_snippet(&zig_code, 30);
            if res1.is_clean() {
                let verdict = axion_core::zig_verify::format_zig_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "zig_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior Zig 0.17.1 compiler repair assistant. Fix every compiler/test error, memory leak, @panic, and catch unreachable. In Zig wrapping multiply is `*%=` (never `*= %` or `*=` for hashes), e.g. `h *%= 1099511628211;`. Output ONLY one ```zig code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = zig_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::zig_verify::format_zig_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_ZIG_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_ZIG_PASSES} to repair Zig snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nKeep the exact function name and signature. Output ONLY one ```zig code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(260),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::zig_verify::extract_zig_block(repair_trimmed)
                    {
                        let res = crate::zig_loop::verify_zig_snippet(&repaired_code, 30);
                        if res.is_clean() {
                            let verdict = axion_core::zig_verify::format_zig_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "zig_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::zig_verify::format_zig_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if repaired_code.trim() == last_code.trim() {
                            writeln!(
                                out,
                                "[zig-verify: FAIL] Model repeated identical failing code on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[zig-verify: FAIL] No ```zig block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```zig code block. Output ONLY one valid ```zig code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(cpp_code) = axion_core::cpp_verify::extract_cpp_block(draft_trimmed) {
            const MAX_CPP_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::cpp_loop::verify_cpp_snippet(&cpp_code, 20);
            if res1.is_clean() {
                let verdict = axion_core::cpp_verify::format_cpp_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "cpp_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior Modern C++20 compiler and ASan/UBSan repair assistant. Fix every warning, error, leak, old-style cast, non-virtual destructor, raw new/delete, and using namespace std;. Output ONLY one ```cpp code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = cpp_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::cpp_verify::format_cpp_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_CPP_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_CPP_PASSES} to repair C++20 snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nKeep the exact function name and signature. Output ONLY one ```cpp code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(260),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::cpp_verify::extract_cpp_block(repair_trimmed)
                    {
                        let res = crate::cpp_loop::verify_cpp_snippet(&repaired_code, 20);
                        if res.is_clean() {
                            let verdict = axion_core::cpp_verify::format_cpp_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "cpp_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::cpp_verify::format_cpp_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if repaired_code.trim() == last_code.trim() {
                            writeln!(
                                out,
                                "[cpp-verify: FAIL] Model repeated identical failing code on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[cpp-verify: FAIL] No ```cpp block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```cpp code block. Output ONLY one valid ```cpp code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else if let Some(c_code) = axion_core::c_verify::extract_c_block(draft_trimmed) {
            const MAX_C_PASSES: usize = 4;
            let trace_path = axion_core::trace::default_trace_path();
            let model_label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let res1 = crate::c_loop::verify_c_snippet(&c_code, 15);
            if res1.is_clean() {
                let verdict = axion_core::c_verify::format_c_feedback(&res1);
                writeln!(out, "{verdict}")?;
                writeln!(out, "{draft_trimmed}")?;
                let elapsed_ms = u64::try_from(e1.as_millis()).unwrap_or(u64::MAX);
                let trace = axion_core::trace::VerifiedTrace {
                    kind: "c_verify",
                    model: model_label,
                    prompt,
                    response: draft_trimmed,
                    verdict: &verdict,
                    elapsed_ms,
                };
                let _ = axion_core::trace::append_trace(&trace_path, &trace);
                out.flush()?;
                (g1, e1, s1)
            } else {
                let repair_sys = "You are a senior C17 compiler and ASan/UBSan repair assistant. Fix every warning, error, leak, and banned API. Check allocations for NULL, set pointers to NULL after free, and remove any redefinition of standard macros (SIZE_MAX, INT32_MAX, INT32_MIN, NULL, errno). Output ONLY one ```c code block.";
                let mut total_tok = g1;
                let mut total_elapsed = e1;
                let mut last_stop = s1;
                let mut last_code = c_code;
                let mut last_draft = draft_trimmed.to_string();
                let mut last_feedback = axion_core::c_verify::format_c_feedback(&res1);
                writeln!(out, "{last_feedback}")?;
                out.flush()?;

                for pass in 2..=MAX_C_PASSES {
                    writeln!(
                        out,
                        "[verify: running pass {pass}/{MAX_C_PASSES} to repair C snippet ({total_tok} tok so far in {:.2}s)...]",
                        total_elapsed.as_secs_f64()
                    )?;
                    out.flush()?;
                    let verify_user = format!(
                        "Task: {prompt}\n\nFailing draft:\n{last_draft}\n\n{last_feedback}\nKeep the exact function name and signature. Output ONLY one ```c code block."
                    );
                    let verify_input = tpl.format_single_turn(repair_sys, &verify_user);
                    session.reset();
                    cached_ids.clear();
                    let mut repair_bytes = Vec::new();
                    let (gp, ep, stop) = {
                        let mut repair_stream = Utf8StreamWriter::new(&mut repair_bytes);
                        generate(
                            &model,
                            &mut session,
                            &mut repair_stream,
                            &verify_input,
                            max_tokens.min(260),
                            sampler,
                            &mut rng_state,
                            &mut cached_ids,
                            false,
                        )?
                    };
                    total_tok += gp;
                    total_elapsed += ep;
                    last_stop = stop;
                    let repair_text = String::from_utf8_lossy(&repair_bytes);
                    let repair_trimmed = repair_text.trim();
                    writeln!(out, "{repair_trimmed}")?;
                    out.flush()?;

                    if let Some(repaired_code) =
                        axion_core::c_verify::extract_c_block(repair_trimmed)
                    {
                        let res = crate::c_loop::verify_c_snippet(&repaired_code, 15);
                        if res.is_clean() {
                            let verdict = axion_core::c_verify::format_c_feedback(&res);
                            writeln!(out, "{verdict} (pass {pass})")?;
                            let elapsed_ms =
                                u64::try_from(total_elapsed.as_millis()).unwrap_or(u64::MAX);
                            let trace = axion_core::trace::VerifiedTrace {
                                kind: "c_verify_repaired",
                                model: model_label,
                                prompt,
                                response: repair_trimmed,
                                verdict: &verdict,
                                elapsed_ms,
                            };
                            let _ = axion_core::trace::append_trace(&trace_path, &trace);
                            out.flush()?;
                            break;
                        }
                        let fb = axion_core::c_verify::format_c_feedback(&res);
                        writeln!(out, "{fb}")?;
                        out.flush()?;
                        if repaired_code.trim() == last_code.trim() {
                            writeln!(
                                out,
                                "[c-verify: FAIL] Model repeated identical failing code on pass {pass}; stopping retries."
                            )?;
                            out.flush()?;
                            break;
                        }
                        last_code = repaired_code;
                        last_draft = repair_trimmed.to_string();
                        last_feedback = fb;
                    } else {
                        writeln!(
                            out,
                            "[c-verify: FAIL] No ```c block found in pass {pass} output."
                        )?;
                        out.flush()?;
                        last_draft = repair_trimmed.to_string();
                        last_feedback =
                            "Your previous reply did not contain a ```c code block. Output ONLY one valid ```c code block."
                                .to_string();
                    }
                }
                (total_tok, total_elapsed, last_stop)
            }
        } else {
            writeln!(out, "[verify: checking draft ({g1} tok in {:.2}s)...]", e1.as_secs_f64())?;
            out.flush()?;
            let verify_user = build_verify_prompt(prompt, draft_trimmed);
            let verify_input = tpl.format_single_turn(&sys_prompt, &verify_user);
            session.reset();
            cached_ids.clear();
            let mut stream = Utf8StreamWriter::new(&mut out);
            let (g2, e2, stop) = generate(
                &model,
                &mut session,
                &mut stream,
                &verify_input,
                max_tokens,
                sampler,
                &mut rng_state,
                &mut cached_ids,
                false,
            )?;
            (g1 + g2, e1 + e2, stop)
        }
    } else {
        let mut stream = Utf8StreamWriter::new(&mut out);
        generate(
            &model,
            &mut session,
            &mut stream,
            &input,
            max_tokens,
            sampler,
            &mut rng_state,
            &mut cached_ids,
            false,
        )?
    };

    let stats = GenerationStats {
        tokens: generated,
        gen_elapsed,
        total_elapsed: Some(t0.elapsed()),
    };
    writeln!(out, "\n{stats}")?;
    Ok(())
}

pub fn cmd_chat(
    target: Option<&str>,
    max_tokens: usize,
    max_seq: usize,
    system: &str,
    sampler: SamplerConfig,
) -> Result<()> {
    let cfg = ModelConfig::load();
    let Some(initial_path) = cfg.resolve(target) else {
        bail!("no default model set yet. Save one with: axion use <path/to/model.gguf> --name 3b");
    };

    let mut model = LlamaModel::load(&initial_path, max_seq)?;
    let mut tpl = ChatTemplate::detect(
        &model.summary.architecture,
        model.summary.name.as_deref(),
        model.summary.chat_template.as_deref(),
    );

    let mut history = vec![ChatMessage {
        role: ChatRole::System,
        content: system.to_string(),
    }];
    let mut cached_ids = Vec::new();
    let mut session_cache = model.new_session();
    let mut rng_state = sampler.seed;

    let stdin = io::stdin();
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Loaded {} (template={}, temp={:.2}, top_p={:.2}).\nCommands: /models, /switch <alias|path>, /history, /clear, exit\n",
        model.summary.name.as_deref().unwrap_or("unknown"),
        tpl.name(),
        sampler.temperature,
        sampler.top_p
    )?;

    loop {
        write!(out, "you> ")?;
        out.flush()?;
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
        if msg == "/clear" {
            history.truncate(1);
            cached_ids.clear();
            session_cache.reset();
            writeln!(out, "[history cleared]\n")?;
            continue;
        }
        if msg == "/history" {
            let turns = history.len().saturating_sub(1) / 2;
            writeln!(out, "[{turns} completed turn(s) in context]\n")?;
            continue;
        }
        if msg == "/models" {
            let fresh = ModelConfig::load();
            if fresh.aliases.is_empty() && fresh.default_model.is_none() {
                writeln!(
                    out,
                    "[no saved aliases yet — use: axion use <file.gguf> --name 8b]\n"
                )?;
            } else {
                if let Some(def) = &fresh.default_model {
                    writeln!(out, "  default -> {}", def.display())?;
                }
                for (alias, path) in &fresh.aliases {
                    writeln!(out, "  {alias:<7} -> {}", path.display())?;
                }
                writeln!(out)?;
            }
            continue;
        }
        if let Some(next_target) = msg.strip_prefix("/switch ").map(str::trim) {
            let fresh = ModelConfig::load();
            let Some(next_path) = fresh.resolve(Some(next_target)) else {
                writeln!(out, "[unknown model '{next_target}']\n")?;
                continue;
            };
            match LlamaModel::load(&next_path, max_seq) {
                Ok(new_model) => {
                    // Drop the old session borrowing `model` before replacing `model`.
                    let temp_session = new_model.new_session();
                    let _ = temp_session;
                    tpl = ChatTemplate::detect(
                        &new_model.summary.architecture,
                        new_model.summary.name.as_deref(),
                        new_model.summary.chat_template.as_deref(),
                    );
                    drop(session_cache);
                    model = new_model;
                    session_cache = model.new_session();
                    cached_ids.clear();
                    writeln!(
                        out,
                        "[switched to {} (template={})]\n",
                        model.summary.name.as_deref().unwrap_or("unknown"),
                        tpl.name()
                    )?;
                }
                Err(err) => {
                    writeln!(out, "[failed to load {}: {err}]\n", next_path.display())?;
                }
            }
            continue;
        }

        history.push(ChatMessage {
            role: ChatRole::User,
            content: msg.to_string(),
        });
        let formatted = fit_history_prompt(&model, tpl, &mut history);

        write!(out, "axion> ")?;
        out.flush()?;
        let mut stream = Utf8StreamWriter::new(&mut out);
        let (generated, gen_elapsed, reply) = generate(
            &model,
            &mut session_cache,
            &mut stream,
            &formatted,
            max_tokens,
            sampler,
            &mut rng_state,
            &mut cached_ids,
            true,
        )?;
        drop(stream);

        history.push(ChatMessage {
            role: ChatRole::Assistant,
            content: reply.trim().to_string(),
        });

        let stats = GenerationStats {
            tokens: generated,
            gen_elapsed,
            total_elapsed: None,
        };
        writeln!(out, "{stats}\n")?;
    }
    Ok(())
}

/// Export curated `rust_kb` patterns, `knowledge_kb` cards, and verified traces as SFT JSONL.
pub fn cmd_export_sft(out: &str, traces: Option<&str>) -> Result<()> {
    let trace_path = traces.map_or_else(
        axion_core::trace::default_trace_path,
        std::path::PathBuf::from,
    );
    let out_path = std::path::Path::new(out);
    let stats = axion_core::trace::export_sft_dataset(&trace_path, out_path)?;
    println!(
        "Exported {} SFT examples to {} (rust_kb: {}, c_kb: {}, cpp_kb: {}, zig_kb: {}, asm_kb: {}, py_kb: {}, go_kb: {}, sql_kb: {}, ts_kb: {}, js_kb: {}, swift_kb: {}, kt_kb: {}, java_kb: {}, cs_kb: {}, sh_kb: {}, knowledge_kb: {}, verified_traces: {})",
        stats.total(),
        out_path.display(),
        stats.rust_patterns,
        stats.c_patterns,
        stats.cpp_patterns,
        stats.zig_patterns,
        stats.asm_patterns,
        stats.py_patterns,
        stats.go_patterns,
        stats.sql_patterns,
        stats.ts_patterns,
        stats.js_patterns,
        stats.swift_patterns,
        stats.kt_patterns,
        stats.java_patterns,
        stats.cs_patterns,
        stats.sh_patterns,
        stats.knowledge_cards,
        stats.verified_traces,
    );
    Ok(())
}

/// Statically audit, compile (`gcc -std=c17 -Werror`), and ASan+UBSan-run a C file or snippet.
pub fn cmd_verify_c(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::c_verify::extract_c_block(&source).unwrap_or(source);
    let res = crate::c_loop::verify_c_snippet(&code, 15);
    println!("{}", axion_core::c_verify::format_c_feedback(&res));
    if !res.is_clean() {
        bail!("C verification failed");
    }
    Ok(())
}

/// Statically audit, compile (`g++ -std=c++20 -Werror`), and ASan+UBSan-run a C++ file or snippet.
pub fn cmd_verify_cpp(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::cpp_verify::extract_cpp_block(&source).unwrap_or(source);
    let res = crate::cpp_loop::verify_cpp_snippet(&code, 20);
    println!("{}", axion_core::cpp_verify::format_cpp_feedback(&res));
    if !res.is_clean() {
        bail!("C++ verification failed");
    }
    Ok(())
}

/// Statically audit and compile/test a Zig file or snippet.
pub fn cmd_verify_zig(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::zig_verify::extract_zig_block(&source).unwrap_or(source);
    let res = crate::zig_loop::verify_zig_snippet(&code, 30);
    println!("{}", axion_core::zig_verify::format_zig_feedback(&res));
    if !res.is_clean() {
        bail!("Zig verification failed");
    }
    Ok(())
}

/// Statically audit and assemble an `x86_64` or ARM64 assembly file or snippet.
pub fn cmd_verify_asm(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::asm_verify::extract_asm_block(&source).unwrap_or(source);
    let res = crate::asm_loop::verify_asm_snippet(&code, 15);
    println!("{}", axion_core::asm_verify::format_asm_feedback(&res));
    if !res.is_clean() {
        bail!("Assembly verification failed");
    }
    Ok(())
}

fn norm_code_lines(code: &str) -> String {
    code.lines()
        .map(str::trim_end)
        .filter(|line| !line.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Statically audit, compile (`py_compile`), and run asserts on a Python file or snippet.
pub fn cmd_verify_py(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::py_verify::extract_py_block(&source).unwrap_or(source);
    let res = crate::py_loop::verify_py_snippet(&code, 15);
    println!("{}", axion_core::py_verify::format_py_feedback(&res));
    if !res.is_clean() {
        bail!("Python verification failed");
    }
    Ok(())
}

/// Statically audit, format-check (`gofmt -e`), vet (`go vet`), and race-test (`go test -race`) a Go file or snippet.
pub fn cmd_verify_go(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::go_verify::extract_go_block(&source).unwrap_or(source);
    let res = crate::go_loop::verify_go_snippet(&code, 30);
    println!("{}", axion_core::go_verify::format_go_feedback(&res));
    if !res.is_clean() {
        bail!("Go verification failed");
    }
    Ok(())
}

/// Statically audit, execute in `sqlite3 :memory:`, and check `EXPLAIN QUERY PLAN` for a SQL file or snippet.
pub fn cmd_verify_sql(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::sql_verify::extract_sql_block(&source).unwrap_or(source);
    let res = crate::sql_loop::verify_sql_snippet(&code, 10);
    println!("{}", axion_core::sql_verify::format_sql_feedback(&res));
    if !res.is_clean() {
        bail!("SQL verification failed");
    }
    Ok(())
}

/// Statically audit, type-check (`tsc --strict`), and run `node` assertions on a TypeScript file or snippet.
pub fn cmd_verify_ts(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::ts_verify::extract_ts_block(&source).unwrap_or(source);
    let res = crate::ts_loop::verify_ts_snippet(&code, 20);
    println!("{}", axion_core::ts_verify::format_ts_feedback(&res));
    if !res.is_clean() {
        bail!("TypeScript verification failed");
    }
    Ok(())
}

/// Statically audit, syntax-check (`node --check`), and run `node:assert` tests on a JS file or snippet.
pub fn cmd_verify_js(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::js_verify::extract_js_block(&source).unwrap_or(source);
    let res = crate::js_loop::verify_js_snippet(&code, 10);
    println!("{}", axion_core::js_verify::format_js_feedback(&res));
    if !res.is_clean() {
        bail!("JavaScript verification failed");
    }
    Ok(())
}

/// Statically audit (and type-check with `swiftc -strict-concurrency=complete` if installed) a Swift file or snippet.
pub fn cmd_verify_swift(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::swift_verify::extract_swift_block(&source).unwrap_or(source);
    let res = crate::swift_loop::verify_swift_snippet(&code, 20);
    println!("{}", axion_core::swift_verify::format_swift_feedback(&res));
    if !res.is_clean() {
        bail!("Swift verification failed");
    }
    Ok(())
}

/// Statically audit (and compile with `kotlinc -Werror -nowarn` if installed) a Kotlin file or snippet.
pub fn cmd_verify_kt(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::kt_verify::extract_kt_block(&source).unwrap_or(source);
    let res = crate::kt_loop::verify_kt_snippet(&code, 30);
    println!("{}", axion_core::kt_verify::format_kt_feedback(&res));
    if !res.is_clean() {
        bail!("Kotlin verification failed");
    }
    Ok(())
}

/// Statically audit (and compile/run with `javac -Xlint:all -Werror` + `java -ea` if installed) a Java file or snippet.
pub fn cmd_verify_java(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::java_verify::extract_java_block(&source).unwrap_or(source);
    let res = crate::java_loop::verify_java_snippet(&code, 30);
    println!("{}", axion_core::java_verify::format_java_feedback(&res));
    if !res.is_clean() {
        bail!("Java verification failed");
    }
    Ok(())
}

/// Statically audit (and build with `dotnet build` if installed) a C# file or snippet.
pub fn cmd_verify_cs(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let code = axion_core::cs_verify::extract_cs_block(&source).unwrap_or(source);
    let res = crate::cs_loop::verify_cs_snippet(&code, 45);
    println!("{}", axion_core::cs_verify::format_cs_feedback(&res));
    if !res.is_clean() {
        bail!("C# verification failed");
    }
    Ok(())
}

/// Statically audit and syntax-check (`bash -n`/optional `shellcheck` or `pwsh`) a shell script.
pub fn cmd_verify_sh(target: &str) -> Result<()> {
    let source = if std::path::Path::new(target).exists() {
        std::fs::read_to_string(target)?
    } else {
        target.to_string()
    };
    let (kind, code) = axion_core::sh_verify::extract_sh_block(&source)
        .unwrap_or_else(|| (axion_core::sh_verify::detect_shell_kind(&source), source));
    let res = crate::sh_loop::verify_sh_snippet(kind, &code, 15);
    println!("{}", axion_core::sh_verify::format_sh_feedback(&res));
    if !res.is_clean() {
        bail!("Shell verification failed");
    }
    Ok(())
}

/// Build or incrementally update a persistent binary `.axrag` index for `target`.
pub fn cmd_index_rag(target: &str) -> Result<()> {
    let t0 = std::time::Instant::now();
    let root = std::path::Path::new(target);
    if !root.exists() {
        bail!("Path does not exist: {target}");
    }
    let idx_path = axion_core::rag::default_index_path(root);
    let mut index = if idx_path.exists() {
        axion_core::rag::RagIndex::load_binary(&idx_path)
            .unwrap_or_else(|_| axion_core::rag::RagIndex::new(target))
    } else {
        axion_core::rag::RagIndex::new(target)
    };
    let stats = index.update_from_path(root);
    index.save_binary(&idx_path)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Indexed `{}` in {:.2} ms -> {} (updated: {}, unchanged: {}, removed: {}, skipped_err: {}, compressed_pdf: {}, total_files: {}, total_chunks: {})",
        target,
        elapsed_ms,
        idx_path.display(),
        stats.indexed_files,
        stats.skipped_unchanged,
        stats.removed_files,
        stats.skipped_errors,
        stats.pdf_compressed_skipped,
        stats.total_files,
        stats.total_chunks
    );
    Ok(())
}

/// Options for `axion ask` (retrieval-only or grounded generation with citation audit).
pub struct AskRagOptions<'a> {
    pub query: &'a str,
    pub rag_root: &'a str,
    pub top_k: usize,
    pub model_alias: Option<&'a str>,
    pub max_tokens: usize,
    pub max_seq: usize,
    pub max_ctx_chars: usize,
    pub sampler: SamplerConfig,
}

/// Query a persistent `.axrag` index with Brain A (BM25 + Trigram) RRF fusion,
/// optionally generating a grounded answer with citation verification.
pub fn cmd_ask_rag(opts: &AskRagOptions<'_>) -> Result<()> {
    let query = opts.query;
    let rag_root = opts.rag_root;
    let top_k = opts.top_k;
    let model_alias = opts.model_alias;
    let max_tokens = opts.max_tokens;
    let max_seq = opts.max_seq;
    let max_ctx_chars = opts.max_ctx_chars;
    let sampler = opts.sampler;
    let root = std::path::Path::new(rag_root);
    let idx_path = axion_core::rag::default_index_path(root);
    let load_t0 = std::time::Instant::now();
    let index = if idx_path.exists() {
        axion_core::rag::RagIndex::load_binary(&idx_path)?
    } else {
        let mut fresh = axion_core::rag::RagIndex::new(rag_root);
        let _ = fresh.update_from_path(root);
        fresh.save_binary(&idx_path)?;
        fresh
    };
    let load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;

    let search_t0 = std::time::Instant::now();
    let hits = index.search_with_global(query, top_k.max(1), Some(&axion_core::rag::ProximityRanker));
    let search_ms = search_t0.elapsed().as_secs_f64() * 1000.0;

    if hits.is_empty() {
        println!("{}", axion_core::rag::INSUFFICIENT_CONTEXT_REFUSAL);
        return Ok(());
    }

    println!(
        "[rag: {} hit(s) in {:.2} ms (load {:.2} ms, {} chunks)]",
        hits.len(),
        search_ms,
        load_ms,
        index.chunks.len()
    );
    for hit in &hits {
        let sym = hit.chunk.symbol.as_deref().unwrap_or("");
        if sym.is_empty() {
            println!(
                "#{rank} [{cit}] (rrf={score:.4}, bm25={bm25:.2}, tri={tri:.2})",
                rank = hit.rank,
                cit = hit.chunk.citation(),
                score = hit.score,
                bm25 = hit.bm25_score,
                tri = hit.trigram_score
            );
        } else {
            println!(
                "#{rank} [{cit}] {sym} (rrf={score:.4}, bm25={bm25:.2}, tri={tri:.2})",
                rank = hit.rank,
                cit = hit.chunk.citation(),
                score = hit.score,
                bm25 = hit.bm25_score,
                tri = hit.trigram_score
            );
        }
        if model_alias.is_none() {
            for line in hit.chunk.content.lines().take(3) {
                println!("    {line}");
            }
        }
    }

    let Some(alias) = model_alias else {
        return Ok(());
    };

    let cfg = ModelConfig::load();
    let path = cfg
        .resolve(Some(alias))
        .ok_or_else(|| anyhow::anyhow!("no model found for '{alias}'"))?;
    let rag_ctx = axion_core::rag::format_rag_context_budgeted(&hits, max_ctx_chars);
    let user_prompt = format!("{rag_ctx}\nQuestion: {query}");

    let mut answer_bytes = Vec::new();
    let gen_t0 = Instant::now();
    let generated = if axion_engine::gguf::inspect_gguf_file(&path)
        .is_ok_and(|info| info.architecture.eq_ignore_ascii_case("mamba2"))
    {
        let model = axion_engine::ssm::Mamba2Model::load(&path)?;
        let mut session = model.new_session();
        let mut rng_state = sampler.seed;
        let full_prompt = format!("{}\n\n{user_prompt}\nAnswer:", axion_core::rag::RAG_STRICT_SYSTEM_RULE);
        let prompt_ids = model.tokenizer.encode(&full_prompt);
        let mut last_tok = 0usize;
        for &tid in &prompt_ids {
            let logits = model.forward_token(tid, &mut session);
            last_tok = axion_engine::runtime::sampling::sample_token(logits, sampler, &mut rng_state);
        }
        let mut count = 0usize;
        let mut pending = Vec::<u8>::new();
        for _ in 0..max_tokens {
            if model.tokenizer.is_stop_token(last_tok) {
                break;
            }
            pending.extend_from_slice(&model.tokenizer.decode_token_bytes(last_tok));
            if let Ok(s) = std::str::from_utf8(&pending) {
                print!("{s}");
                let _ = io::stdout().flush();
                answer_bytes.extend_from_slice(s.as_bytes());
                pending.clear();
            }
            count += 1;
            let logits = model.forward_token(last_tok, &mut session);
            last_tok = axion_engine::runtime::sampling::sample_token(logits, sampler, &mut rng_state);
        }
        println!();
        count
    } else {
        let model = LlamaModel::load(&path, max_seq)?;
        let mut session = model.new_session();
        let tpl = ChatTemplate::detect(
            &model.summary.architecture,
            model.summary.name.as_deref(),
            model.summary.chat_template.as_deref(),
        );
        let input = tpl.format_single_turn(axion_core::rag::RAG_STRICT_SYSTEM_RULE, &user_prompt);
        let mut rng_state = sampler.seed;
        let mut cached_ids = Vec::new();
        let mut stream = Utf8StreamWriter::new(&mut answer_bytes);
        let (count, _, _) = generate(
            &model,
            &mut session,
            &mut stream,
            &input,
            max_tokens,
            sampler,
            &mut rng_state,
            &mut cached_ids,
            false,
        )?;
        let text = String::from_utf8_lossy(&answer_bytes);
        println!("\n{text}");
        count
    };
    let gen_s = gen_t0.elapsed().as_secs_f64();
    let tps = if gen_s > 0.0 { generated as f64 / gen_s } else { 0.0 };

    let answer = String::from_utf8_lossy(&answer_bytes);
    let audit = axion_core::rag::verify_rag_citations(&answer, &hits);
    if audit.is_grounded && !audit.grounded_citations.is_empty() {
        println!(
            "[rag-verify: PASS ({} grounded citation(s))]",
            audit.grounded_citations.len()
        );
    } else if answer.contains(axion_core::rag::INSUFFICIENT_CONTEXT_REFUSAL) {
        println!("[rag-verify: REFUSED (model reported insufficient context)]");
    } else if !audit.ungrounded_citations.is_empty() {
        let bad: Vec<String> = audit
            .ungrounded_citations
            .iter()
            .map(|c| format!("{}:{}-{}", c.path, c.start_line, c.end_line))
            .collect();
        println!(
            "[rag-verify: FAIL ({} ungrounded: {}; {} grounded)]",
            bad.len(),
            bad.join(", "),
            audit.grounded_citations.len()
        );
    } else {
        println!("[rag-verify: WARN (0 inline [path:start-end] citations found)]");
    }
    println!("[generated {generated} tokens in {gen_s:.2}s ({tps:.2} tok/s) | ctx={ctx_chars} chars]", ctx_chars = rag_ctx.len());
    Ok(())
}

#[cfg(test)]
mod py_norm_tests {
    use super::norm_code_lines;

    #[test]
    fn norm_code_lines_ignores_blank_lines_and_keeps_indent() {
        let a = "def f():\n    return 1\n\nassert f() == 1\n";
        let b = "def f():\n\n    return 1  \n\n\nassert f() == 1";
        let c = "def f():\n        return 1\nassert f() == 1";
        assert_eq!(norm_code_lines(a), norm_code_lines(b));
        assert_ne!(norm_code_lines(a), norm_code_lines(c));
    }
}
