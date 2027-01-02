use std::fmt::Write as _;
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};

use axion_core::{ChatMessage, ChatRole, HardwareProfile};
use axion_engine::gguf::inspect_gguf_file;

use crate::config::ModelConfig;
use crate::http::{
    extract_json_f32, extract_json_string, extract_json_u64, json_escape, send_sse_event,
    serve_static_file, write_json, write_response, write_sse_headers, HttpRequest,
};
use crate::worker::{ChatJob, LoadedModel, ModelHandle, WorkerPool, NEXT_MODEL_GEN};

pub struct ServerState {
    pub active: Arc<RwLock<Arc<ModelHandle>>>,
    pub pool: WorkerPool,
    pub max_seq: usize,
    pub temporal: Arc<RwLock<axion_core::rag::temporal::TemporalGraph>>,
}

impl ServerState {
    pub fn new(
        model: LoadedModel,
        active_alias: String,
        max_seq: usize,
        max_concurrency: usize,
    ) -> Self {
        let gen = NEXT_MODEL_GEN.fetch_add(1, Ordering::Relaxed);
        let handle = Arc::new(ModelHandle::new(model, active_alias, gen));
        let active = Arc::new(RwLock::new(handle));
        let pool = WorkerPool::spawn(&active, max_concurrency);
        Self {
            active,
            pool,
            max_seq,
            temporal: Arc::new(RwLock::new(load_default_temporal_graph())),
        }
    }

    pub fn active_snapshot(&self) -> Option<Arc<ModelHandle>> {
        self.active.read().ok().map(|g| Arc::clone(&*g))
    }
}

pub fn handle_request(
    state: &ServerState,
    stream: &mut TcpStream,
    req: &HttpRequest,
    dist_dir: &Path,
) {
    if req.method == "OPTIONS" {
        write_response(stream, "204 No Content", "text/plain", b"");
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/status") => handle_status(state, stream),
        ("GET", "/api/models") => handle_models(state, stream),
        ("POST", "/api/switch") => handle_switch(state, stream, &req.body),
        ("POST", "/api/models/download") => handle_model_download(stream, &req.body),
        ("POST", "/api/extract") => handle_extract(stream, &req.body),
        ("POST", "/api/rag/index") => handle_rag_index(stream, &req.body),
        ("POST", "/api/rag/query") => handle_rag_query(stream, &req.body),
        ("POST", "/api/temporal/fact") => handle_temporal_fact(state, stream, &req.body),
        ("POST", "/api/temporal/diff") => handle_temporal_diff(state, stream, &req.body),
        ("POST", "/api/temporal/snapshot") => handle_temporal_snapshot(state, stream, &req.body),
        ("POST", "/api/temporal/restore") => handle_temporal_restore(state, stream, &req.body),
        ("GET", "/api/win/status") => handle_win_status(stream),
        ("POST", "/api/win/plan") => handle_win_plan(stream, &req.body),
        ("POST", "/api/win/action") => handle_win_action(stream, &req.body),
        ("POST", "/api/chat") => handle_chat(state, stream, &req.body),
        ("GET", p) if !p.starts_with("/api/") => {
            if !serve_static_file(stream, dist_dir, p) {
                write_json(
                    stream,
                    "200 OK",
                    r#"{"service":"axion-server","status":"running","hint":"Start React UI in apps/web"}"#,
                );
            }
        }
        _ => write_json(stream, "404 Not Found", r#"{"error":"not found"}"#),
    }
}

fn handle_status(state: &ServerState, stream: &mut TcpStream) {
    let Some(active) = state.active_snapshot() else {
        write_json(
            stream,
            "500 Internal Server Error",
            r#"{"error":"state unavailable"}"#,
        );
        return;
    };
    let hw = HardwareProfile::detect();
    let name = active.model.summary().name.as_deref().unwrap_or("unknown");
    let in_flight = state.pool.active_requests.load(Ordering::Relaxed);
    let json = format!(
        r#"{{"cpu_cores":{},"total_ram_gb":{:.1},"available_ram_gb":{:.1},"recommended_tier":"{}","active_alias":"{}","active_model":"{}","template":"{}","layers":{},"max_seq":{},"max_concurrency":{},"active_requests":{}}}"#,
        hw.cpu_cores,
        hw.total_ram_gb,
        hw.available_ram_gb,
        hw.recommended_tier().label(),
        json_escape(&active.active_alias),
        json_escape(name),
        active.tpl.name(),
        active.model.n_layers(),
        state.max_seq,
        state.pool.max_concurrency,
        in_flight,
    );
    write_json(stream, "200 OK", &json);
}

fn handle_models(state: &ServerState, stream: &mut TcpStream) {
    let Some(active) = state.active_snapshot() else {
        write_json(
            stream,
            "500 Internal Server Error",
            r#"{"error":"state unavailable"}"#,
        );
        return;
    };

    let cfg = ModelConfig::load();
    let items: Vec<String> = cfg
        .aliases
        .iter()
        .map(|(alias, path)| {
            let active = *alias == active.active_alias;
            let (name, quant, size_gb) = inspect_gguf_file(path).map_or_else(
                |_| (alias.clone(), "MISSING".to_string(), 0.0),
                |info| {
                    let display = info.name.unwrap_or_else(|| alias.clone());
                    let q = detect_quant_label(&info.tensors).to_string();
                    (display, q, info.file_size_mb / 1024.0)
                },
            );
            format!(
                r#"{{"alias":"{}","name":"{}","quant":"{}","size_gb":{size_gb:.1},"path":"{}","active":{active}}}"#,
                json_escape(alias),
                json_escape(&name),
                json_escape(&quant),
                json_escape(&path.display().to_string())
            )
        })
        .collect();
    let json = format!(
        r#"{{"active_alias":"{}","models":[{}]}}"#,
        json_escape(&active.active_alias),
        items.join(",")
    );
    write_json(stream, "200 OK", &json);
}

fn handle_switch(state: &ServerState, stream: &mut TcpStream, body: &str) {
    let Some(alias) = extract_json_string(body, "alias") else {
        write_json(stream, "400 Bad Request", r#"{"error":"missing alias"}"#);
        return;
    };
    let cfg = ModelConfig::load();
    let Some((resolved_alias, path)) = cfg.resolve(Some(&alias)) else {
        write_json(
            stream,
            "404 Not Found",
            r#"{"error":"unknown model alias"}"#,
        );
        return;
    };
    match LoadedModel::load(&path, state.max_seq) {
        Ok(new_model) => {
            let gen = NEXT_MODEL_GEN.fetch_add(1, Ordering::Relaxed);
            let next = Arc::new(ModelHandle::new(new_model, resolved_alias, gen));
            if let Ok(mut guard) = state.active.write() {
                *guard = next;
            }
            handle_status(state, stream);
        }
        Err(err) => {
            let json = format!(r#"{{"error":"{}"}}"#, json_escape(&err.to_string()));
            write_json(stream, "500 Internal Server Error", &json);
        }
    }
}

fn handle_chat(state: &ServerState, stream: &mut TcpStream, body: &str) {
    let system = extract_json_string(body, "system")
        .unwrap_or_else(|| "You are a helpful, concise assistant.".to_string());
    let max_tokens = extract_json_u64(body, "max_tokens")
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(4096)
        .clamp(1, 2048);
    let temperature = extract_json_f32(body, "temperature").unwrap_or(0.0);
    let top_p = extract_json_f32(body, "top_p").unwrap_or(0.9);
    let seed = extract_json_u64(body, "seed").unwrap_or(42);

    let mut messages = extract_json_messages(body);
    if messages.is_empty() {
        let Some(prompt) = extract_json_string(body, "prompt") else {
            write_json(
                stream,
                "400 Bad Request",
                r#"{"error":"missing prompt or messages"}"#,
            );
            return;
        };
        messages.push(ChatMessage {
            role: ChatRole::User,
            content: prompt,
        });
    }
    if !matches!(messages.first().map(|m| m.role), Some(ChatRole::System)) {
        messages.insert(
            0,
            ChatMessage {
                role: ChatRole::System,
                content: system,
            },
        );
    }

    maybe_inject_win_context(&mut messages);

    if write_sse_headers(stream).is_err() {
        return;
    }

    if state.pool.active_requests.load(Ordering::Relaxed) >= state.pool.max_concurrency {
        let _ = send_sse_event(stream, "status", r#"{"state":"queued"}"#);
    }

    let Ok(job_stream) = stream.try_clone() else {
        let _ = send_sse_event(stream, "error", r#"{"error":"stream clone failed"}"#);
        return;
    };

    let job = ChatJob {
        stream: job_stream,
        messages,
        max_tokens,
        temperature,
        top_p,
        seed,
    };
    if let Err(mut rejected) = state.pool.enqueue(job) {
        let _ = send_sse_event(
            &mut rejected.stream,
            "error",
            r#"{"error":"worker pool closed"}"#,
        );
    }
}

fn parse_json_str(chars: &[char], idx: &mut usize) -> Option<String> {
    if *chars.get(*idx)? != '"' {
        return None;
    }
    *idx += 1;
    let mut out = String::new();
    while *idx < chars.len() {
        let c = chars[*idx];
        *idx += 1;
        if c == '"' {
            return Some(out);
        }
        if c == '\\' {
            let esc = *chars.get(*idx)?;
            *idx += 1;
            match esc {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    if *idx + 4 > chars.len() {
                        return None;
                    }
                    let hex: String = chars[*idx..*idx + 4].iter().collect();
                    *idx += 4;
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                }
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
    }
    None
}

const fn skip_ws(chars: &[char], idx: &mut usize) {
    while *idx < chars.len() && chars[*idx].is_whitespace() {
        *idx += 1;
    }
}

fn extract_json_messages(body: &str) -> Vec<ChatMessage> {
    let Some(key_pos) = body.find("\"messages\"") else {
        return Vec::new();
    };
    let rest = &body[key_pos + "\"messages\"".len()..];
    let Some(arr_start) = rest.find('[') else {
        return Vec::new();
    };
    let chars: Vec<char> = rest[arr_start + 1..].chars().collect();
    let mut idx = 0usize;
    let mut out = Vec::new();

    while idx < chars.len() {
        skip_ws(&chars, &mut idx);
        match chars.get(idx).copied() {
            Some(']') | None => break,
            Some('{') => {
                idx += 1;
                let mut role: Option<String> = None;
                let mut content: Option<String> = None;
                while idx < chars.len() {
                    skip_ws(&chars, &mut idx);
                    match chars.get(idx).copied() {
                        Some('}') => {
                            idx += 1;
                            break;
                        }
                        Some('"') => {
                            let Some(k) = parse_json_str(&chars, &mut idx) else {
                                return out;
                            };
                            skip_ws(&chars, &mut idx);
                            if chars.get(idx).copied() != Some(':') {
                                return out;
                            }
                            idx += 1;
                            skip_ws(&chars, &mut idx);
                            if chars.get(idx).copied() == Some('"') {
                                let Some(v) = parse_json_str(&chars, &mut idx) else {
                                    return out;
                                };
                                match k.as_str() {
                                    "role" => role = Some(v),
                                    "content" => content = Some(v),
                                    _ => {}
                                }
                            } else {
                                while idx < chars.len() && !matches!(chars[idx], ',' | '}') {
                                    idx += 1;
                                }
                            }
                        }
                        _ => {
                            idx += 1;
                        }
                    }
                }
                if let (Some(r), Some(c)) = (role, content) {
                    let parsed_role = match r.as_str() {
                        "system" => ChatRole::System,
                        "assistant" => ChatRole::Assistant,
                        _ => ChatRole::User,
                    };
                    out.push(ChatMessage {
                        role: parsed_role,
                        content: c,
                    });
                }
            }
            _ => {
                idx += 1;
            }
        }
    }
    out
}

fn detect_quant_label(tensors: &[axion_engine::gguf::TensorInfo]) -> &'static str {
    let mut has_tq2 = false;
    let mut has_tq1 = false;
    let mut has_q4k = false;
    let mut has_q6k = false;
    let mut has_q8 = false;
    let mut has_f16 = false;
    for t in tensors {
        match format!("{:?}", t.ggml_type).as_str() {
            "Tq2_0" | "TQ2_0" => has_tq2 = true,
            "Tq1_0" | "TQ1_0" => has_tq1 = true,
            "Q4K" | "Q4_K" => has_q4k = true,
            "Q6K" | "Q6_K" => has_q6k = true,
            "Q8_0" => has_q8 = true,
            "F16" => has_f16 = true,
            _ => {}
        }
    }
    if has_tq2 {
        return "TQ2_0";
    }
    if has_tq1 {
        return "TQ1_0";
    }
    if has_q4k && has_q6k {
        "Q4_K_M"
    } else if has_q4k {
        "Q4_K"
    } else if has_q6k {
        "Q6_K"
    } else if has_q8 {
        "Q8_0"
    } else if has_f16 {
        "F16"
    } else {
        "F32"
    }
}

fn is_safe_filename(name: &str) -> bool {
    !name.is_empty()
        && std::path::Path::new(name).extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        && !name.contains("..")
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

fn is_safe_alias(alias: &str) -> bool {
    !alias.is_empty()
        && alias.len() <= 48
        && alias
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
}

fn parse_curl_pct(chunk: &str) -> Option<u32> {
    let idx = chunk.rfind('%')?;
    let prefix = &chunk[..idx];
    let num_str: String = prefix
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let val: f32 = num_str.parse().ok()?;
    let clamped = val.clamp(0.0, 100.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Some(clamped as u32)
}

fn handle_model_download(stream: &mut TcpStream, body: &str) {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};

    let url = extract_json_string(body, "url").unwrap_or_default();
    let alias = extract_json_string(body, "alias")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let filename = extract_json_string(body, "filename").unwrap_or_default();

    if !url.starts_with("https://huggingface.co/")
        || !std::path::Path::new(&url).extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        || url.chars().any(char::is_whitespace)
    {
        write_json(
            stream,
            "400 Bad Request",
            r#"{"error":"URL must be a direct https://huggingface.co/*.gguf link"}"#,
        );
        return;
    }
    if !is_safe_filename(&filename) || !is_safe_alias(&alias) {
        write_json(
            stream,
            "400 Bad Request",
            r#"{"error":"invalid alias or .gguf filename"}"#,
        );
        return;
    }

    let cfg = ModelConfig::load();
    let dest_dir = cfg
        .default_model
        .as_deref()
        .and_then(std::path::Path::parent)
        .map_or_else(|| std::path::PathBuf::from("."), std::path::Path::to_path_buf);
    let _ = std::fs::create_dir_all(&dest_dir);
    let dest_path = dest_dir.join(&filename);
    let dest_str = dest_path.to_string_lossy().into_owned();

    if write_sse_headers(stream).is_err() {
        return;
    }
    let _ = send_sse_event(stream, "progress", r#"{"state":"starting","pct":0}"#);

    let mut child = match Command::new("curl")
        .args(["-fL", "--progress-bar", "-o"])
        .arg(&dest_path)
        .arg(&url)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(err) => {
            let msg = format!(r#"{{"state":"error","error":"{}"}}"#, json_escape(&err.to_string()));
            let _ = send_sse_event(stream, "progress", &msg);
            return;
        }
    };

    if let Some(mut stderr) = child.stderr.take() {
        let mut buf = [0u8; 512];
        let mut last_pct: u32 = 0;
        loop {
            match stderr.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let s = String::from_utf8_lossy(&buf[..n]);
                    if let Some(pct) = parse_curl_pct(&s) {
                        if pct != last_pct {
                            last_pct = pct;
                            let payload = format!(r#"{{"state":"downloading","pct":{pct}}}"#);
                            if send_sse_event(stream, "progress", &payload).is_err() {
                                let _ = child.kill();
                                return;
                            }
                        }
                    }
                }
            }
        }
    }

    match child.wait() {
        Ok(status) if status.success() => {
            let conf = crate::config::config_path();
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&conf) {
                let _ = writeln!(f, "{alias}={dest_str}");
            }
            let payload = format!(
                r#"{{"state":"done","alias":"{}","filename":"{}"}}"#,
                json_escape(&alias),
                json_escape(&filename),
            );
            let _ = send_sse_event(stream, "progress", &payload);
        }
        Ok(status) => {
            let _ = std::fs::remove_file(&dest_path);
            let payload = format!(r#"{{"state":"error","error":"curl exited with {status}"}}"#);
            let _ = send_sse_event(stream, "progress", &payload);
        }
        Err(err) => {
            let _ = std::fs::remove_file(&dest_path);
            let payload = format!(r#"{{"state":"error","error":"{}"}}"#, json_escape(&err.to_string()));
            let _ = send_sse_event(stream, "progress", &payload);
        }
    }
}

fn handle_rag_index(stream: &mut TcpStream, body: &str) {
    let raw_path = extract_json_string(body, "path").unwrap_or_else(|| ".".to_string());
    let path_str = raw_path.trim();
    if path_str.is_empty() {
        write_json(stream, "400 Bad Request", r#"{"error":"path is required"}"#);
        return;
    }
    let root = Path::new(path_str);
    if !root.exists() {
        write_json(
            stream,
            "404 Not Found",
            &format!(r#"{{"error":"path not found: {}"}}"#, json_escape(path_str)),
        );
        return;
    }

    let idx_path = axion_core::rag::default_index_path(root);
    let t0 = std::time::Instant::now();
    let mut index = if idx_path.exists() {
        axion_core::rag::RagIndex::load_binary(&idx_path)
            .unwrap_or_else(|_| axion_core::rag::RagIndex::new(path_str))
    } else {
        axion_core::rag::RagIndex::new(path_str)
    };
    let stats = index.update_from_path(root);
    if let Err(err) = index.save_binary(&idx_path) {
        write_json(
            stream,
            "500 Internal Server Error",
            &format!(r#"{{"error":"failed to save index: {}"}}"#, json_escape(&err.to_string())),
        );
        return;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let json = format!(
        r#"{{"path":"{}","index_path":"{}","elapsed_ms":{elapsed_ms:.2},"updated":{},"unchanged":{},"removed":{},"skipped_err":{},"compressed_pdf":{},"total_files":{},"total_chunks":{}}}"#,
        json_escape(path_str),
        json_escape(&idx_path.display().to_string()),
        stats.indexed_files,
        stats.skipped_unchanged,
        stats.removed_files,
        stats.skipped_errors,
        stats.pdf_compressed_skipped,
        stats.total_files,
        stats.total_chunks
    );
    write_json(stream, "200 OK", &json);
}

fn handle_rag_query(stream: &mut TcpStream, body: &str) {
    let Some(query) = extract_json_string(body, "query")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    else {
        write_json(stream, "400 Bad Request", r#"{"error":"query is required"}"#);
        return;
    };
    let raw_path = extract_json_string(body, "path").unwrap_or_else(|| ".".to_string());
    let path_str = raw_path.trim();
    if path_str.is_empty() {
        write_json(stream, "400 Bad Request", r#"{"error":"path is required"}"#);
        return;
    }
    let root = Path::new(path_str);
    let top_k = extract_json_u64(body, "top_k")
        .map_or(6usize, |n| usize::try_from(n).unwrap_or(6))
        .clamp(1, 20);

    let idx_path = axion_core::rag::default_index_path(root);
    let load_t0 = std::time::Instant::now();
    let index = if idx_path.exists() {
        match axion_core::rag::RagIndex::load_binary(&idx_path) {
            Ok(loaded) => loaded,
            Err(err) => {
                write_json(
                    stream,
                    "500 Internal Server Error",
                    &format!(r#"{{"error":"failed to load index: {}"}}"#, json_escape(&err.to_string())),
                );
                return;
            }
        }
    } else if root.exists() {
        let mut fresh = axion_core::rag::RagIndex::new(path_str);
        let _ = fresh.update_from_path(root);
        let _ = fresh.save_binary(&idx_path);
        fresh
    } else {
        write_json(
            stream,
            "404 Not Found",
            &format!(r#"{{"error":"path not found: {}"}}"#, json_escape(path_str)),
        );
        return;
    };
    let load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;

    let mode = extract_json_string(body, "mode").unwrap_or_default();
    if mode.eq_ignore_ascii_case("agent") {
        let t0 = std::time::Instant::now();
        let graph = axion_core::rag::graph::SymbolGraph::build(&index.chunks);
        let cfg = axion_core::rag::AgentRagConfig {
            max_hops: 4,
            top_k_per_hop: top_k.min(2),
            graph_hops: 2,
            max_ctx_chars: 6000,
        };
        let rep = axion_core::rag::run_agent_rag(&index, &graph, &query, &cfg);
        let (safe_ctx, fw_hits) = axion_core::rag::sanitize_untrusted_text(&rep.context);
        let search_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut trace_json = String::from("[");
        for (i, s) in rep.trace.iter().enumerate() {
            if i > 0 {
                trace_json.push(',');
            }
            let _ = write!(
                trace_json,
                r#"{{"hop":{},"tool":"{:?}","query":"{}","hits_added":{},"summary":"{}"}}"#,
                s.hop,
                s.tool,
                json_escape(&s.query),
                s.hits_added,
                json_escape(&s.summary)
            );
        }
        trace_json.push(']');
        let json = format!(
            r#"{{"mode":"agent","query":"{}","path":"{}","load_ms":{load_ms:.2},"search_ms":{search_ms:.2},"total_chunks":{},"hops":{},"evidence_count":{},"firewall_hits":{fw_hits},"trace":{trace_json},"context":"{}"}}"#,
            json_escape(&query),
            json_escape(path_str),
            index.chunks.len(),
            rep.hops_executed,
            rep.evidence.len(),
            json_escape(&safe_ctx)
        );
        write_json(stream, "200 OK", &json);
        return;
    }
    if mode.eq_ignore_ascii_case("summarize") {
        let t0 = std::time::Instant::now();
        let hits = index.search_with_global(&query, top_k, Some(&axion_core::rag::ProximityRanker));
        let chunks: Vec<_> = hits.into_iter().map(|h| h.chunk).collect();
        let cfg = axion_core::rag::MapReduceConfig {
            batch_char_budget: 2400,
            target_char_budget: 1600,
            max_rounds: 6,
        };
        let mr = axion_core::rag::run_mapreduce(
            &chunks,
            &cfg,
            axion_core::rag::extractive_summarize_batch,
        );
        let (safe_sum, fw_hits) = axion_core::rag::sanitize_untrusted_text(&mr.summary);
        let search_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let json = format!(
            r#"{{"mode":"summarize","query":"{}","path":"{}","load_ms":{load_ms:.2},"search_ms":{search_ms:.2},"input_chunks":{},"input_chars":{},"rounds":{},"firewall_hits":{fw_hits},"summary":"{}"}}"#,
            json_escape(&query),
            json_escape(path_str),
            mr.input_chunks,
            mr.input_chars,
            mr.passes.len(),
            json_escape(&safe_sum)
        );
        write_json(stream, "200 OK", &json);
        return;
    }

    let search_t0 = std::time::Instant::now();
    let hits = index.search_with_global(&query, top_k, Some(&axion_core::rag::ProximityRanker));
    let search_ms = search_t0.elapsed().as_secs_f64() * 1000.0;

    let mut hits_json = String::from("[");
    for (i, hit) in hits.iter().enumerate() {
        if i > 0 {
            hits_json.push(',');
        }
        let snippet: String = hit
            .chunk
            .content
            .lines()
            .take(6)
            .collect::<Vec<_>>()
            .join("\n");
        let sym = hit.chunk.symbol.as_deref().unwrap_or("");
        let _ = write!(hits_json,
            r#"{{"rank":{},"citation":"{}","path":"{}","start_line":{},"end_line":{},"symbol":"{}","score":{:.4},"bm25":{:.2},"trigram":{:.2},"snippet":"{}"}}"#,
            hit.rank,
            json_escape(&hit.chunk.citation()),
            json_escape(&hit.chunk.path),
            hit.chunk.start_line,
            hit.chunk.end_line,
            json_escape(sym),
            hit.score,
            hit.bm25_score,
            hit.trigram_score,
            json_escape(&snippet)
        );
    }
    hits_json.push(']');

    let json = format!(
        r#"{{"query":"{}","path":"{}","load_ms":{load_ms:.2},"search_ms":{search_ms:.2},"total_chunks":{},"hits":{hits_json}}}"#,
        json_escape(&query),
        json_escape(path_str),
        index.chunks.len()
    );
    write_json(stream, "200 OK", &json);
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    const fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        return Some(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.as_chunks::<4>().0 {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Some(out)
}

fn handle_extract(stream: &mut TcpStream, body: &str) {
    const MAX_OUT_CHARS: usize = 64_000;
    let filename = extract_json_string(body, "filename")
        .unwrap_or_else(|| "file.txt".to_string());
    let Some(b64) = extract_json_string(body, "base64") else {
        write_json(stream, "400 Bad Request", r#"{"error":"base64 field is required"}"#);
        return;
    };
    let Some(bytes) = decode_base64(&b64) else {
        write_json(stream, "400 Bad Request", r#"{"error":"invalid base64 payload"}"#);
        return;
    };
    let ext = Path::new(&filename).extension();
    let mut images_found = 0usize;
    let mut is_likely_scanned = false;
    let mut tess_available = false;
    let (raw_text, warning) = if ext.is_some_and(|e| e.eq_ignore_ascii_case("pdf")) {
        let (text, undecoded) = axion_core::rag::extract_pdf_text(&bytes);
        let vision = axion_core::rag::pdf_vision::extract_pdf_images(&bytes, text.len());
        images_found = vision.images.len();
        is_likely_scanned = vision.is_likely_scanned;
        tess_available = axion_core::rag::ocr::tesseract_available();
        if text.is_empty() && vision.images.is_empty() {
            write_json(
                stream,
                "422 Unprocessable Entity",
                if undecoded {
                    r#"{"error":"Could not extract text from PDF (unsupported compression or scanned image PDF)."}"#
                } else {
                    r#"{"error":"No extractable text found in PDF."}"#
                },
            );
            return;
        }
        if text.is_empty() {
            if tess_available {
                if let Ok(ocr_text) = axion_core::rag::ocr::ocr_pdf_with_tesseract(&bytes, 10) {
                    if ocr_text.trim().is_empty() {
                        let mut summary = String::new();
                        for img in &vision.images {
                            let _ = writeln!(
                                summary,
                                "[{}] Embedded image {}x{} ({:?}, {} bpc, {} ch)",
                                img.citation(1),
                                img.width,
                                img.height,
                                img.filter,
                                img.bits_per_component,
                                img.components
                            );
                        }
                        (
                            summary,
                            format!(
                                "Detected {} embedded image(s); Tesseract OCR returned no text.",
                                vision.images.len()
                            ),
                        )
                    } else {
                        (
                            ocr_text,
                            format!(
                                "Extracted text via local Tesseract OCR ({} embedded image(s) detected).",
                                vision.images.len()
                            ),
                        )
                    }
                } else {
                    let mut summary = String::new();
                    for img in &vision.images {
                        let _ = writeln!(
                            summary,
                            "[{}] Embedded image {}x{} ({:?}, {} bpc, {} ch)",
                            img.citation(1),
                            img.width,
                            img.height,
                            img.filter,
                            img.bits_per_component,
                            img.components
                        );
                    }
                    (
                        summary,
                        format!(
                            "Detected {} embedded image(s) with no text layer; OCR fallback could not render PDF.",
                            vision.images.len()
                        ),
                    )
                }
            } else {
            let mut summary = String::new();
            for img in &vision.images {
                let _ = writeln!(
                    summary,
                    "[{}] Embedded image {}x{} ({:?}, {} bpc, {} ch)",
                    img.citation(1),
                    img.width,
                    img.height,
                    img.filter,
                    img.bits_per_component,
                    img.components
                );
            }
            let warn = if tess_available {
                format!(
                    "Detected {} embedded image(s) with no text layer; OCR engine available.",
                    vision.images.len()
                )
            } else {
                format!(
                    "Detected {} embedded image(s) (likely scanned PDF). No OCR text extracted because tesseract is not installed.",
                    vision.images.len()
                )
            };
            (summary, warn)
            }
        } else {
            let warn = if undecoded {
                "Some compressed PDF streams could not be decoded.".to_string()
            } else if !vision.images.is_empty() {
                format!(
                    "Extracted text; also detected {} embedded image(s){}.",
                    vision.images.len(),
                    if tess_available { "" } else { " (OCR unavailable: tesseract not installed)" }
                )
            } else {
                String::new()
            };
            (text, warn)
        }
    } else if ext.is_some_and(|e| {
        e.eq_ignore_ascii_case("png")
            || e.eq_ignore_ascii_case("jpg")
            || e.eq_ignore_ascii_case("jpeg")
            || e.eq_ignore_ascii_case("webp")
            || e.eq_ignore_ascii_case("bmp")
    }) {
        tess_available = axion_core::rag::ocr::tesseract_available();
        images_found = 1;
        let ext_str = ext.and_then(|e| e.to_str()).unwrap_or("png");
        if tess_available {
            match axion_core::rag::ocr::ocr_image_with_tesseract(&bytes, ext_str) {
                Ok(text) if !text.trim().is_empty() => (
                    text,
                    "Extracted text from image via local Tesseract OCR (diagram/visual meaning requires a VLM projector).".to_string(),
                ),
                Ok(_) => (
                    format!("[Image uploaded: {filename} ({} bytes)]", bytes.len()),
                    "No readable text detected in image. Full visual/diagram understanding requires a VLM (mmproj) model.".to_string(),
                ),
                Err(err) => (
                    format!("[Image uploaded: {filename} ({} bytes)]", bytes.len()),
                    format!("Image OCR failed: {err}"),
                ),
            }
        } else {
            (
                format!("[Image uploaded: {filename} ({} bytes)]", bytes.len()),
                "Image OCR unavailable (tesseract not installed). Full visual understanding requires a VLM (mmproj) model.".to_string(),
            )
        }
    } else if ext.is_some_and(|e| e.eq_ignore_ascii_case("docx")) {
        let Some(text) = axion_core::rag::extract_docx_text(&bytes) else {
            write_json(
                stream,
                "422 Unprocessable Entity",
                r#"{"error":"Could not read .docx file (missing word/document.xml or corrupt archive)."}"#,
            );
            return;
        };
        (text, String::new())
    } else {
        (String::from_utf8_lossy(&bytes).into_owned(), String::new())
    };

    let (sanitized_text, firewall_hits) = axion_core::rag::sanitize_untrusted_text(&raw_text);
    let char_count = sanitized_text.chars().count();
    let (text, truncated) = if char_count > MAX_OUT_CHARS {
        let cutoff = sanitized_text
            .char_indices()
            .nth(MAX_OUT_CHARS)
            .map_or(sanitized_text.len(), |(i, _)| i);
        (&sanitized_text[..cutoff], true)
    } else {
        (sanitized_text.as_str(), false)
    };
    let json = format!(
        r#"{{"filename":"{}","text":"{}","chars":{char_count},"truncated":{truncated},"firewall_hits":{firewall_hits},"images_found":{images_found},"is_likely_scanned":{is_likely_scanned},"tesseract_available":{tess_available},"warning":"{}"}}"#,
        json_escape(&filename),
        json_escape(text),
        json_escape(&warning)
    );
    write_json(stream, "200 OK", &json);
}


fn format_fact_json(fact: &axion_core::rag::temporal::TemporalFact) -> String {
    format!(
        r#"{{"id":{},"subject":"{}","predicate":"{}","object":"{}","valid_from":{},"valid_until":{},"source":"{}"}}"#,
        fact.id,
        json_escape(&fact.subject),
        json_escape(&fact.predicate),
        json_escape(&fact.object),
        fact.valid_from,
        fact.valid_until
            .map_or_else(|| "null".to_string(), |v| v.to_string()),
        json_escape(&fact.source)
    )
}

fn derive_snapshot_key(passphrase: &str) -> [u8; 32] {
    let mut key = [0u8; 32];
    let mut acc = 0xcbf2_9ce4_8422_2325u64;
    for (i, slot) in key.iter_mut().enumerate() {
        let b = passphrase
            .as_bytes()
            .get(i % passphrase.len().max(1))
            .copied()
            .unwrap_or(0x5a);
        acc = (acc ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        acc ^= (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        *slot = (acc >> ((i % 8) * 8)) as u8;
    }
    key
}

fn handle_temporal_fact(state: &ServerState, stream: &mut TcpStream, body: &str) {
    let Some(subject) = extract_json_string(body, "subject") else {
        write_json(stream, "400 Bad Request", r#"{"error":"subject is required"}"#);
        return;
    };
    let Some(predicate) = extract_json_string(body, "predicate") else {
        write_json(stream, "400 Bad Request", r#"{"error":"predicate is required"}"#);
        return;
    };
    let Some(object) = extract_json_string(body, "object") else {
        write_json(stream, "400 Bad Request", r#"{"error":"object is required"}"#);
        return;
    };
    let source = extract_json_string(body, "source").unwrap_or_else(|| "api".to_string());
    let timestamp = extract_json_u64(body, "timestamp").unwrap_or(1);

    let Ok(mut graph) = state.temporal.write() else {
        write_json(stream, "500 Internal Server Error", r#"{"error":"graph lock failed"}"#);
        return;
    };
    let id = graph.record_fact(subject, predicate, object, timestamp, source);
    let total = graph.len();
    let json = format!(r#"{{"id":{id},"total_versions":{total},"timestamp":{timestamp}}}"#);
    write_json(stream, "200 OK", &json);
}

fn handle_temporal_diff(state: &ServerState, stream: &mut TcpStream, body: &str) {
    let from_ts = extract_json_u64(body, "from_ts").unwrap_or(0);
    let to_ts = extract_json_u64(body, "to_ts").unwrap_or(u64::MAX);
    let Ok(graph) = state.temporal.read() else {
        write_json(stream, "500 Internal Server Error", r#"{"error":"graph lock failed"}"#);
        return;
    };
    let diff = graph.diff_between(from_ts, to_ts);
    let added: Vec<String> = diff.added.iter().map(format_fact_json).collect();
    let retired: Vec<String> = diff.retired.iter().map(format_fact_json).collect();
    let json = format!(
        r#"{{"from_ts":{from_ts},"to_ts":{to_ts},"added":[{}],"retired":[{}]}}"#,
        added.join(","),
        retired.join(",")
    );
    write_json(stream, "200 OK", &json);
}

fn handle_temporal_snapshot(state: &ServerState, stream: &mut TcpStream, body: &str) {
    let passphrase =
        extract_json_string(body, "passphrase").unwrap_or_else(|| "axion-local-key".to_string());
    let key = derive_snapshot_key(&passphrase);
    let nonce = [0x41u8, 0x58, 0x4d, 0x32, 0, 0, 0, 2, 1, 2, 3, 4];

    let Ok(graph) = state.temporal.read() else {
        write_json(stream, "500 Internal Server Error", r#"{"error":"graph lock failed"}"#);
        return;
    };
    let payload = graph.export_tsv();
    let envelope = axion_core::rag::temporal::seal_axm2(&payload, &key, &nonce);
    let verified = axion_core::rag::temporal::open_axm2(&envelope, &key).is_ok();
    let path = Path::new("data/temporal_snapshot.axm2");
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let saved = std::fs::write(path, &envelope).is_ok();
    let json = format!(
        r#"{{"magic":"AXM2","version":2,"bytes":{},"verified":{verified},"saved":{saved},"path":"data/temporal_snapshot.axm2"}}"#,
        envelope.len()
    );
    write_json(stream, "200 OK", &json);
}


fn load_default_temporal_graph() -> axion_core::rag::temporal::TemporalGraph {
    let path = Path::new("data/temporal_snapshot.axm2");
    let Ok(raw) = std::fs::read(path) else {
        return axion_core::rag::temporal::TemporalGraph::new();
    };
    let key = derive_snapshot_key("axion-local-key");
    let Ok(plain) = axion_core::rag::temporal::open_axm2(&raw, &key) else {
        return axion_core::rag::temporal::TemporalGraph::new();
    };
    axion_core::rag::temporal::TemporalGraph::import_tsv(&plain).unwrap_or_default()
}

fn handle_temporal_restore(state: &ServerState, stream: &mut TcpStream, body: &str) {
    let passphrase =
        extract_json_string(body, "passphrase").unwrap_or_else(|| "axion-local-key".to_string());
    let key = derive_snapshot_key(&passphrase);
    let path = Path::new("data/temporal_snapshot.axm2");
    let Ok(raw) = std::fs::read(path) else {
        write_json(stream, "404 Not Found", r#"{"error":"snapshot file not found"}"#);
        return;
    };
    let Ok(plain) = axion_core::rag::temporal::open_axm2(&raw, &key) else {
        write_json(stream, "401 Unauthorized", r#"{"error":"wrong passphrase or tampered AXM2 snapshot"}"#);
        return;
    };
    let Ok(restored) = axion_core::rag::temporal::TemporalGraph::import_tsv(&plain) else {
        write_json(stream, "422 Unprocessable Entity", r#"{"error":"corrupt temporal payload"}"#);
        return;
    };
    let total = restored.len();
    let Ok(mut graph) = state.temporal.write() else {
        write_json(stream, "500 Internal Server Error", r#"{"error":"graph lock failed"}"#);
        return;
    };
    *graph = restored;
    let json = format!(r#"{{"restored":true,"total_versions":{total},"path":"data/temporal_snapshot.axm2"}}"#);
    write_json(stream, "200 OK", &json);
}


fn detect_win_bridge_addr() -> String {
    if let Ok(env_addr) = std::env::var("AXION_WIN_BRIDGE") {
        if !env_addr.trim().is_empty() {
            return env_addr;
        }
    }
    // Pure-Rust WSL2 default gateway lookup from `/proc/net/route` (zero subprocesses).
    if let Ok(routes) = std::fs::read_to_string("/proc/net/route") {
        for line in routes.lines().skip(1) {
            let mut cols = line.split_whitespace();
            let _iface = cols.next();
            let dest = cols.next().unwrap_or("");
            let gw_hex = cols.next().unwrap_or("");
            if dest == "00000000" && gw_hex.len() == 8 {
                if let Ok(raw) = u32::from_str_radix(gw_hex, 16) {
                    let b = raw.to_le_bytes();
                    return format!("{}.{}.{}.{}:9095", b[0], b[1], b[2], b[3]);
                }
            }
        }
    }
    "127.0.0.1:9095".to_string()
}

fn call_win_bridge(payload: &str) -> Result<String, String> {
    use std::io::{Read, Write};
    use std::time::Duration;

    let addr = detect_win_bridge_addr();
    let sock = addr
        .parse()
        .map_err(|e| format!("invalid bridge addr `{addr}`: {e}"))?;
    let mut tcp = TcpStream::connect_timeout(&sock, Duration::from_millis(500))
        .map_err(|e| format!("win-bridge unreachable at {addr}: {e}"))?;
    let _ = tcp.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = tcp.set_write_timeout(Some(Duration::from_secs(5)));
    let req = format!(
        "POST / HTTP/1.1
Host: {addr}
Content-Type: application/json
Content-Length: {}
Connection: close

{payload}",
        payload.len()
    );
    tcp.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    tcp.read_to_end(&mut buf).map_err(|e| e.to_string())?;
    let raw = String::from_utf8_lossy(&buf);
    let body = raw
        .split_once("

")
        .map_or_else(|| raw.as_ref(), |(_, b)| b);
    Ok(body.to_string())
}

fn handle_win_status(stream: &mut TcpStream) {
    match call_win_bridge(r#"{"method":"active_window"}"#) {
        Ok(json) => write_json(stream, "200 OK", &json),
        Err(err) => {
            let json = format!(r#"{{"ok":false,"error":"{}"}}"#, json_escape(&err));
            write_json(stream, "503 Service Unavailable", &json);
        }
    }
}

fn handle_win_action(stream: &mut TcpStream, body: &str) {
    let payload = if body.trim().is_empty() {
        r#"{"method":"ping"}"#
    } else {
        body
    };
    match call_win_bridge(payload) {
        Ok(json) => write_json(stream, "200 OK", &json),
        Err(err) => {
            let json = format!(r#"{{"ok":false,"error":"{}"}}"#, json_escape(&err));
            write_json(stream, "503 Service Unavailable", &json);
        }
    }
}


fn maybe_inject_win_context(messages: &mut [ChatMessage]) {
    let Some(last) = messages.iter().rev().find(|m| m.role == ChatRole::User) else {
        return;
    };
    let trimmed = last.content.trim();
    let lower = trimmed.to_ascii_lowercase();

    let rpc = if let Some(rest) = lower.strip_prefix("invoke ") {
        let target = rest.trim().trim_matches('"').trim_matches('\'');
        if target.is_empty() {
            None
        } else {
            Some(format!(
                r#"{{"method":"invoke_element","name":"{}"}}"#,
                json_escape(target)
            ))
        }
    } else if let Some(rest) = lower.strip_prefix("fill ") {
        if let Some((target, val)) = rest.split_once(" with ") {
            let t = target.trim().trim_matches('"').trim_matches('\'');
            let v = trimmed[trimmed.len() - val.len()..].trim();
            if t.is_empty() {
                None
            } else {
                Some(format!(
                    r#"{{"method":"set_element_value","name":"{}","value":"{}"}}"#,
                    json_escape(t),
                    json_escape(v)
                ))
            }
        } else {
            None
        }
    } else if let Some(rest) = lower
        .strip_prefix("hotkey ")
        .or_else(|| lower.strip_prefix("shortcut "))
    {
        let combo = rest.trim();
        if combo.is_empty() {
            None
        } else {
            Some(format!(
                r#"{{"method":"press_combo","combo":"{}"}}"#,
                json_escape(combo)
            ))
        }
    } else if lower == "scroll up" || lower.starts_with("scroll up ") {
        Some(r#"{"method":"scroll","delta":240}"#.to_string())
    } else if lower == "scroll down" || lower.starts_with("scroll down ") {
        Some(r#"{"method":"scroll","delta":-240}"#.to_string())
    } else if let Some(rest) = lower.strip_prefix("click ").or_else(|| lower.strip_prefix("press ")) {
        let target = rest.trim().trim_matches('"').trim_matches('\'');
        if target.is_empty() {
            None
        } else {
            Some(format!(
                r#"{{"method":"click_element","name_contains":"{}"}}"#,
                json_escape(target)
            ))
        }
    } else if let Some(idx) = lower.strip_prefix("type ").map(|_| 5).or_else(|| lower.strip_prefix("write ").map(|_| 6)) {
        let text = trimmed[idx..].trim();
        if text.is_empty() {
            None
        } else {
            Some(format!(
                r#"{{"method":"type_text","text":"{}"}}"#,
                json_escape(text)
            ))
        }
    } else if lower.contains("kill switch") || lower == "stop status" {
        Some(r#"{"method":"kill_status"}"#.to_string())
    } else if lower.contains("focused element")
        || lower.contains("what is focused")
        || lower.contains("what's focused")
    {
        Some(r#"{"method":"focused_element"}"#.to_string())
    } else if lower.contains("ui elements")
        || lower.contains("ui children")
        || lower.contains("list ui")
        || lower.contains("screen map")
        || lower.contains("what can i click")
        || lower.contains("clickable")
    {
        Some(r#"{"method":"som_tree","limit":24,"depth":4}"#.to_string())
    } else if lower.contains("frame diff") || lower.contains("screen checksum") {
        Some(r#"{"method":"frame_diff"}"#.to_string())
    } else if lower.contains("active window")
        || lower.contains("what window")
        || lower.contains("which window")
    {
        Some(r#"{"method":"active_window"}"#.to_string())
    } else {
        None
    };

    let Some(rpc_body) = rpc else {
        return;
    };
    let note = match call_win_bridge(&rpc_body) {
        Ok(json) => format!(
            "Live Windows 11 desktop result: {json}\nReply in 1-2 short, natural human sentences confirming what you see or did. Do NOT mention PIDs, control type IDs, JSON fields, or pixel coordinates unless explicitly asked."
        ),
        Err(err) => format!(
            "Windows 11 desktop control is currently offline ({err}). Say so briefly."
        ),
    };
    if let Some(sys) = messages.first_mut() {
        if sys.role == ChatRole::System {
            sys.content.push_str("\n\n");
            sys.content.push_str(&note);
        }
    }
}

fn extract_json_object_array(body: &str, key: &str) -> Vec<String> {
    let needle = format!(r#""{key}""#);
    let Some(pos) = body.find(&needle) else {
        return Vec::new();
    };
    let rest = &body[pos + needle.len()..];
    let Some(arr_start) = rest.find('[') else {
        return Vec::new();
    };
    let bytes = rest[arr_start + 1..].as_bytes();
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    let mut start_idx: Option<usize> = None;

    for (i, &b) in bytes.iter().enumerate() {
        if escape {
            escape = false;
            continue;
        }
        if in_str {
            if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => {
                if depth == 0 {
                    start_idx = Some(i);
                }
                depth += 1;
            }
            b'}' => {
                if depth > 0 {
                    depth -= 1;
                    if depth == 0 {
                        if let Some(s) = start_idx {
                            if let Ok(slice) = std::str::from_utf8(&bytes[s..=i]) {
                                out.push(slice.to_string());
                            }
                            start_idx = None;
                        }
                    }
                }
            }
            b']' if depth == 0 => break,
            _ => {}
        }
    }
    out
}

fn handle_win_plan(stream: &mut TcpStream, body: &str) {
    let goal = extract_json_string(body, "goal")
        .unwrap_or_else(|| "Windows desktop task".to_string());
    let max_steps = extract_json_u64(body, "max_steps")
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(crate::operator::DEFAULT_MAX_STEPS);
    let actions = extract_json_object_array(body, "actions");
    if actions.is_empty() {
        write_json(
            stream,
            "400 Bad Request",
            r#"{"error":"missing actions array"}"#,
        );
        return;
    }
    let result = crate::operator::run_plan(
        goal,
        &actions,
        max_steps,
        call_win_bridge,
        json_escape,
    );
    write_json(stream, "200 OK", &result);
}
