use std::io::Write as _;
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::thread;
use std::time::Instant;

use axion_core::{ChatMessage, ChatTemplate, HardwareProfile};
use axion_engine::error::EngineResult;
use axion_engine::gguf::{inspect_gguf_file, GgufSummary};
use axion_engine::runtime::{sample_token, InferenceSession, LlamaModel, SamplerConfig};
use axion_engine::ssm::{Mamba2Model, Mamba2Session};
use axion_engine::tokenizer::Tokenizer;

use crate::http::{json_escape, send_sse_event};

pub enum LoadedModel {
    Transformer(LlamaModel),
    Mamba2(Mamba2Model),
}

impl LoadedModel {
    pub fn load(path: &std::path::Path, max_seq: usize) -> EngineResult<Self> {
        if inspect_gguf_file(path)
            .is_ok_and(|info| info.architecture.eq_ignore_ascii_case("mamba2"))
        {
            Ok(Self::Mamba2(Mamba2Model::load(path)?))
        } else {
            Ok(Self::Transformer(LlamaModel::load(path, max_seq)?))
        }
    }

    pub const fn summary(&self) -> &GgufSummary {
        match self {
            Self::Transformer(m) => &m.summary,
            Self::Mamba2(m) => &m.summary,
        }
    }

    pub const fn tokenizer(&self) -> &Tokenizer {
        match self {
            Self::Transformer(m) => &m.tokenizer,
            Self::Mamba2(m) => &m.tokenizer,
        }
    }

    pub const fn n_layers(&self) -> usize {
        match self {
            Self::Transformer(m) => m.n_layers,
            Self::Mamba2(m) => m.n_layers,
        }
    }

    pub const fn max_seq_len(&self) -> usize {
        match self {
            Self::Transformer(m) => m.max_seq_len,
            Self::Mamba2(_) => 1_048_576,
        }
    }
}

enum ActiveSession<'a> {
    Transformer(InferenceSession<'a>),
    Mamba2 { session: Mamba2Session, pos: usize },
}

impl ActiveSession<'_> {
    const fn position(&self) -> usize {
        match self {
            Self::Transformer(s) => s.position(),
            Self::Mamba2 { pos, .. } => *pos,
        }
    }

    fn forward(&mut self, token_id: usize, model: &LoadedModel) -> Result<&[f32], ()>
    {
        match (self, model) {
            (Self::Transformer(s), LoadedModel::Transformer(_)) => {
                s.forward(token_id).map_err(|_| ())
            }
            (Self::Mamba2 { session, pos }, LoadedModel::Mamba2(m)) => {
                *pos += 1;
                Ok(m.forward_token(token_id, session))
            }
            _ => Err(()),
        }
    }
}

pub struct ModelHandle {
    pub model: LoadedModel,
    pub active_alias: String,
    pub tpl: ChatTemplate,
    pub gen: u64,
}

impl ModelHandle {
    pub fn new(model: LoadedModel, active_alias: String, gen: u64) -> Self {
        let tpl = ChatTemplate::detect(
            &model.summary().architecture,
            model.summary().name.as_deref(),
            model.summary().chat_template.as_deref(),
        );
        Self {
            model,
            active_alias,
            tpl,
            gen,
        }
    }
}

pub struct ChatJob {
    pub stream: TcpStream,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

pub struct WorkerPool {
    tx: mpsc::Sender<ChatJob>,
    pub max_concurrency: usize,
    pub active_requests: Arc<AtomicUsize>,
}

pub fn auto_concurrency(hw: &HardwareProfile) -> usize {
    let by_cores = (hw.cpu_cores / 16).max(1);
    let by_ram = (hw.available_ram_gb / 8.0).floor().max(1.0) as usize;
    by_cores.min(by_ram).clamp(1, 8)
}

impl WorkerPool {
    pub fn spawn(active_model: &Arc<RwLock<Arc<ModelHandle>>>, max_concurrency: usize) -> Self {
        let (tx, rx) = mpsc::channel::<ChatJob>();
        let rx = Arc::new(Mutex::new(rx));
        let active_requests = Arc::new(AtomicUsize::new(0));

        for worker_id in 0..max_concurrency {
            let rx = Arc::clone(&rx);
            let active_model = Arc::clone(active_model);
            let active_requests = Arc::clone(&active_requests);
            let _ = thread::Builder::new()
                .name(format!("axion-worker-{worker_id}"))
                .spawn(move || {
                    worker_loop(&rx, &active_model, &active_requests);
                });
        }

        Self {
            tx,
            max_concurrency,
            active_requests,
        }
    }

    pub fn enqueue(&self, job: ChatJob) -> Result<(), ChatJob> {
        self.tx.send(job).map_err(|e| e.0)
    }
}

fn worker_loop(
    rx: &Arc<Mutex<mpsc::Receiver<ChatJob>>>,
    active_model: &Arc<RwLock<Arc<ModelHandle>>>,
    active_requests: &Arc<AtomicUsize>,
) {
    let mut cached_handle: Option<Arc<ModelHandle>> = None;
    let mut cached_tokens: Vec<usize> = Vec::new();
    let mut cached_k: Vec<f32> = Vec::new();
    let mut cached_v: Vec<f32> = Vec::new();
    let mut cached_session_gen: u64 = u64::MAX;

    loop {
        let job = {
            let Ok(guard) = rx.lock() else {
                break;
            };
            match guard.recv() {
                Ok(j) => j,
                Err(_) => break,
            }
        };

        let Some(handle) = active_model.read().ok().map(|g| Arc::clone(&*g)) else {
            continue;
        };

        if cached_session_gen != handle.gen {
            cached_handle = Some(Arc::clone(&handle));
            cached_tokens.clear();
            cached_k.clear();
            cached_v.clear();
            cached_session_gen = handle.gen;
        }

        active_requests.fetch_add(1, Ordering::Relaxed);
        if let Some(ref model_ref) = cached_handle {
            run_job(model_ref, job, &mut cached_tokens, &mut cached_k, &mut cached_v);
        }
        active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

fn longest_common_prefix(a: &[usize], b: &[usize]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

const STOP_SEQUENCES: &[&str] = &[
    "\nUser:",
    "\n\nUser:",
    "<|eot_id|>",
    "<|im_end|>",
    "<|end_of_text|>",
];

fn run_job(
    handle: &Arc<ModelHandle>,
    mut job: ChatJob,
    cached_tokens: &mut Vec<usize>,
    cached_k: &mut Vec<f32>,
    cached_v: &mut Vec<f32>,
) {
    let augmented = axion_core::augment_messages_with_kb(&job.messages);
    let formatted = handle.tpl.format_multi_turn(&augmented);
    let prompt_ids = handle.model.tokenizer().encode(&formatted);
    if prompt_ids.is_empty() {
        let _ = send_sse_event(
            &mut job.stream,
            "error",
            r#"{"error":"empty prompt tokens"}"#,
        );
        return;
    }

    let raw_lcp = longest_common_prefix(cached_tokens, &prompt_ids);
    let mut session = match &handle.model {
        LoadedModel::Transformer(m) => ActiveSession::Transformer(m.new_session()),
        LoadedModel::Mamba2(m) => ActiveSession::Mamba2 { session: m.new_session(), pos: 0 },
    };

    // Real O(1) KV-cache prefix reuse: skip already-prefilled prompt tokens.
    let mut start_pos = 0usize;
    if raw_lcp > 0 {
        let usable = raw_lcp.min(prompt_ids.len().saturating_sub(1));
        if let ActiveSession::Transformer(ref mut s) = session {
            if s.swap_kv_cache(usable, cached_k, cached_v) {
                start_pos = usable;
            }
        }
    }

    let new_tokens = prompt_ids.len().saturating_sub(start_pos);
    let status_json = format!(
        r#"{{"state":"reading","tokens":{new_tokens},"cached":{start_pos}}}"#
    );
    if send_sse_event(&mut job.stream, "status", &status_json).is_err() {
        if let ActiveSession::Transformer(ref mut s) = session {
            let _ = s.swap_kv_cache(start_pos, cached_k, cached_v);
        }
        return;
    }

    let sampler = SamplerConfig {
        temperature: job.temperature,
        top_p: job.top_p,
        seed: job.seed,
    };
    let mut rng_state = job.seed;

    let mut last_next = 0usize;
    let prefill_slice = &prompt_ids[start_pos..];
    match &mut session {
        ActiveSession::Transformer(ref mut s) => {
            let batch_size: usize = 16;
            let mut offset = 0usize;
            while offset < prefill_slice.len() && s.position() < handle.model.max_seq_len() {
                if offset > 0
                    && job.stream.write_all(b":\n\n").and_then(|()| job.stream.flush()).is_err()
                {
                    let done_pos = start_pos + offset;
                    s.save_kv_prefix(cached_k, cached_v);
                    *cached_tokens = prompt_ids[..done_pos].to_vec();
                    return;
                }
                let room = handle.model.max_seq_len().saturating_sub(s.position());
                let take = batch_size.min(prefill_slice.len() - offset).min(room);
                let chunk = &prefill_slice[offset..offset + take];
                let is_last = offset + take >= prefill_slice.len() || take == room;
                let Ok(logits) = s.forward_batch(chunk, is_last) else {
                    let _ = send_sse_event(&mut job.stream, "error", r#"{"error":"forward failed"}"#);
                    return;
                };
                if is_last {
                    last_next = sample_token(logits, sampler, &mut rng_state);
                }
                offset += take;
            }
        }
        ActiveSession::Mamba2 { .. } => {
            for (step, &id) in prefill_slice.iter().enumerate() {
                if session.position() >= handle.model.max_seq_len() {
                    break;
                }
                if step > 0
                    && step.is_multiple_of(8)
                    && job.stream.write_all(b":\n\n").and_then(|()| job.stream.flush()).is_err()
                {
                    return;
                }
                let Ok(logits) = session.forward(id, &handle.model) else {
                    let _ = send_sse_event(&mut job.stream, "error", r#"{"error":"forward failed"}"#);
                    return;
                };
                last_next = sample_token(logits, sampler, &mut rng_state);
            }
        }
    }

    // Save exact prefill KV state so the next follow-up turn skips reading this prefix.
    if let ActiveSession::Transformer(ref s) = session {
        s.save_kv_prefix(cached_k, cached_v);
    }
    *cached_tokens = prompt_ids;

    let gen_start = Instant::now();
    let mut generated = 0usize;
    let mut gen_tail = String::new();
    let mut utf8_buf = Vec::<u8>::new();

    for _ in 0..job.max_tokens {
        if session.position() >= handle.model.max_seq_len() {
            break;
        }
        if handle.model.tokenizer().is_stop_token(last_next) {
            break;
        }
        let bytes = handle.model.tokenizer().decode_token_bytes(last_next);
        utf8_buf.extend_from_slice(&bytes);

        let chunk = extract_valid_utf8(&mut utf8_buf);
        if !chunk.is_empty() {
            gen_tail.push_str(&chunk);
            if let Some(hit) = STOP_SEQUENCES.iter().find_map(|seq| gen_tail.find(seq)) {
                let clean = &gen_tail[..hit];
                if !clean.is_empty() {
                    let data = format!(r#"{{"text":"{}"}}"#, json_escape(clean));
                    let _ = send_sse_event(&mut job.stream, "token", &data);
                }
                gen_tail.clear();
                break;
            }
            let holdback: usize = 16;
            if gen_tail.len() > holdback {
                let mut emit_end = gen_tail.len() - holdback;
                while emit_end > 0 && !gen_tail.is_char_boundary(emit_end) {
                    emit_end -= 1;
                }
                if emit_end > 0 {
                    let emit = gen_tail[..emit_end].to_string();
                    gen_tail.drain(..emit_end);
                    let data = format!(r#"{{"text":"{}"}}"#, json_escape(&emit));
                    if send_sse_event(&mut job.stream, "token", &data).is_err() {
                        return;
                    }
                }
            }
        }
        generated += 1;
        if generated.is_multiple_of(4) {
            let el = gen_start.elapsed().as_secs_f64();
            let tps = if el > 0.0 {
                (generated as f64) / el
            } else {
                0.0
            };
            let stats = format!(r#"{{"tokens":{generated},"tok_per_sec":{tps:.2}}}"#);
            if send_sse_event(&mut job.stream, "stats", &stats).is_err() {
                return;
            }
        }

        let Ok(logits) = session.forward(last_next, &handle.model) else {
            let _ = send_sse_event(&mut job.stream, "error", r#"{"error":"forward failed"}"#);
            return;
        };
        last_next = sample_token(logits, sampler, &mut rng_state);
    }

    if !gen_tail.is_empty() {
        let data = format!(r#"{{"text":"{}"}}"#, json_escape(&gen_tail));
        let _ = send_sse_event(&mut job.stream, "token", &data);
    }
    let elapsed = gen_start.elapsed().as_secs_f64();
    let tok_per_sec = if elapsed > 0.0 {
        (generated as f64) / elapsed
    } else {
        0.0
    };
    let done = format!(r#"{{"tokens":{generated},"tok_per_sec":{tok_per_sec:.2}}}"#);
    let _ = send_sse_event(&mut job.stream, "done", &done);
}

fn extract_valid_utf8(buf: &mut Vec<u8>) -> String {
    match std::str::from_utf8(buf) {
        Ok(s) => {
            let out = s.to_owned();
            buf.clear();
            out
        }
        Err(e) => {
            let valid = e.valid_up_to();
            if valid == 0 {
                if e.error_len().is_some() {
                    buf.remove(0);
                }
                return String::new();
            }
            let out = String::from_utf8_lossy(&buf[..valid]).into_owned();
            buf.drain(..valid);
            out
        }
    }
}

pub static NEXT_MODEL_GEN: AtomicU64 = AtomicU64::new(1);
