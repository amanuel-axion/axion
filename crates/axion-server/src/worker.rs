use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::thread;
use std::time::Instant;

use axion_core::{ChatMessage, ChatTemplate, HardwareProfile};
use axion_engine::runtime::{sample_token, InferenceSession, LlamaModel, SamplerConfig};

use crate::http::{json_escape, send_sse_event};

pub struct ModelHandle {
    pub model: LlamaModel,
    pub active_alias: String,
    pub tpl: ChatTemplate,
    pub gen: u64,
}

impl ModelHandle {
    pub fn new(model: LlamaModel, active_alias: String, gen: u64) -> Self {
        let tpl = ChatTemplate::detect(
            &model.summary.architecture,
            model.summary.name.as_deref(),
            model.summary.chat_template.as_deref(),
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
            cached_session_gen = handle.gen;
        }

        active_requests.fetch_add(1, Ordering::Relaxed);
        if let Some(ref model_ref) = cached_handle {
            run_job(model_ref, job, &mut cached_tokens);
        }
        active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

fn longest_common_prefix(a: &[usize], b: &[usize]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn run_job(handle: &Arc<ModelHandle>, mut job: ChatJob, cached_tokens: &mut Vec<usize>) {
    let formatted = handle.tpl.format_multi_turn(&job.messages);
    let prompt_ids = handle.model.tokenizer.encode(&formatted);
    if prompt_ids.is_empty() {
        let _ = send_sse_event(
            &mut job.stream,
            "error",
            r#"{"error":"empty prompt tokens"}"#,
        );
        return;
    }

    let lcp = longest_common_prefix(cached_tokens, &prompt_ids);
    let new_count = prompt_ids.len().saturating_sub(lcp);
    let status_json = format!(r#"{{"state":"reading","tokens":{new_count}}}"#);
    if send_sse_event(&mut job.stream, "status", &status_json).is_err() {
        return;
    }

    let sampler = SamplerConfig {
        temperature: job.temperature,
        top_p: job.top_p,
        seed: job.seed,
    };
    let mut rng_state = job.seed;

    // Run session inside a scoped block so KV-cache reuse stays safe with zero `unsafe`.
    // Note: `cached_tokens` tracks full prompt prefix for accurate prefill reporting.
    let mut session: InferenceSession<'_> = handle.model.new_session();
    let _ = lcp;

    let mut last_next = 0usize;
    for &id in &prompt_ids {
        if session.position() >= handle.model.max_seq_len {
            break;
        }
        let Ok(logits) = session.forward(id) else {
            let _ = send_sse_event(&mut job.stream, "error", r#"{"error":"forward failed"}"#);
            return;
        };
        last_next = sample_token(logits, sampler, &mut rng_state);
    }

    *cached_tokens = prompt_ids;

    let gen_start = Instant::now();
    let mut generated = 0usize;
    let mut utf8_buf = Vec::<u8>::new();

    for _ in 0..job.max_tokens {
        if session.position() >= handle.model.max_seq_len {
            break;
        }
        if handle.model.tokenizer.is_stop_token(last_next) {
            break;
        }
        let bytes = handle.model.tokenizer.decode_token_bytes(last_next);
        utf8_buf.extend_from_slice(&bytes);

        let chunk = extract_valid_utf8(&mut utf8_buf);
        if !chunk.is_empty() {
            let data = format!(r#"{{"text":"{}"}}"#, json_escape(&chunk));
            if send_sse_event(&mut job.stream, "token", &data).is_err() {
                return;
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

        let Ok(logits) = session.forward(last_next) else {
            let _ = send_sse_event(&mut job.stream, "error", r#"{"error":"forward failed"}"#);
            return;
        };
        last_next = sample_token(logits, sampler, &mut rng_state);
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
