mod config;
mod handler;
mod http;
mod worker;

use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use anyhow::{bail, Result};
use axion_core::HardwareProfile;
use axion_engine::runtime::LlamaModel;

use crate::config::ModelConfig;
use crate::handler::{handle_request, ServerState};
use crate::http::read_request;
use crate::worker::auto_concurrency;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model_arg: Option<String> = None;
    let mut port: u16 = 8080;
    let mut max_seq: usize = 2048;
    let mut concurrency_override: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_arg = Some(args[i + 1].clone());
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse::<u16>().unwrap_or(8080);
                i += 2;
            }
            "--max-seq" if i + 1 < args.len() => {
                max_seq = args[i + 1].parse::<usize>().unwrap_or(2048);
                i += 2;
            }
            "--max-concurrency" if i + 1 < args.len() => {
                concurrency_override = args[i + 1].parse::<usize>().ok().map(|v| v.clamp(1, 16));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let hw = HardwareProfile::detect();
    let max_concurrency = concurrency_override.unwrap_or_else(|| auto_concurrency(&hw));

    let cfg = ModelConfig::load();
    let Some((alias, path)) = cfg.resolve(model_arg.as_deref()) else {
        bail!("no model set. Run: axion use <path/to/model.gguf> --name qwen3b");
    };

    println!("Loading {alias} ({}) ...", path.display());
    let model = LlamaModel::load(&path, max_seq)?;
    println!(
        "Loaded {} (template={})",
        model.summary.name.as_deref().unwrap_or("unknown"),
        axion_core::ChatTemplate::detect(
            &model.summary.architecture,
            model.summary.name.as_deref(),
            model.summary.chat_template.as_deref(),
        )
        .name()
    );
    println!(
        "Adaptive profile: {} cores, {:.1} GB free RAM -> max_concurrency={max_concurrency}",
        hw.cpu_cores, hw.available_ram_gb
    );

    let state = Arc::new(ServerState::new(model, alias, max_seq, max_concurrency));
    let dist_dir = Arc::new(PathBuf::from("apps/web/dist"));
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr)?;
    println!("axion-server listening on http://{addr}");

    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else {
            continue;
        };
        let state = Arc::clone(&state);
        let dist_dir = Arc::clone(&dist_dir);
        let _ = thread::spawn(move || {
            let Some(req) = read_request(&stream) else {
                return;
            };
            handle_request(&state, &mut stream, &req, &dist_dir);
        });
    }
    Ok(())
}
