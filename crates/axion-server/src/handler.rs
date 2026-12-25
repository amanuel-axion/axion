use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};

use axion_core::{ChatMessage, ChatRole, HardwareProfile};
use axion_engine::gguf::inspect_gguf_file;
use axion_engine::runtime::LlamaModel;

use crate::config::ModelConfig;
use crate::http::{
    extract_json_f32, extract_json_string, extract_json_u64, json_escape, send_sse_event,
    serve_static_file, write_json, write_response, write_sse_headers, HttpRequest,
};
use crate::worker::{ChatJob, ModelHandle, WorkerPool, NEXT_MODEL_GEN};

pub struct ServerState {
    pub active: Arc<RwLock<Arc<ModelHandle>>>,
    pub pool: WorkerPool,
    pub max_seq: usize,
}

impl ServerState {
    pub fn new(
        model: LlamaModel,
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
    let name = active.model.summary.name.as_deref().unwrap_or("unknown");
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
        active.model.n_layers,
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
    match LlamaModel::load(&path, state.max_seq) {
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
    let mut has_q4k = false;
    let mut has_q6k = false;
    let mut has_q8 = false;
    let mut has_f16 = false;
    for t in tensors {
        match format!("{:?}", t.ggml_type).as_str() {
            "Q4K" | "Q4_K" => has_q4k = true,
            "Q6K" | "Q6_K" => has_q6k = true,
            "Q8_0" => has_q8 = true,
            "F16" => has_f16 = true,
            _ => {}
        }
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
