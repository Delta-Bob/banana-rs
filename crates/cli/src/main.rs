//! `banana serve`: Qwen4 on one RX 9070 behind an HTTP server speaking the OpenAI chat completions and Anthropic
//! messages APIs (streaming, tools, reasoning, images).

mod api;
mod chat;
mod speculate;
mod hub;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, atomic::{AtomicBool, Ordering}, mpsc};

use anyhow::Result;
use clap::{Parser, Subcommand};
use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response, Server};

use api::{Api, Out};

#[derive(Parser)]
#[command(name = "banana", about = "Qwen4 inference server")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Serve the OpenAI (/v1/chat/completions) and Anthropic (/v1/messages) APIs.
    Serve {
        /// A model from `banana models` (downloaded to the Hugging Face cache if not there), or a .gguf (first part
        /// of a split file) or a folder holding one. Default: the first of `banana models` in the cache. Vision loads
        /// from an mmproj*.gguf next to the model or one folder up.
        #[arg(short, long)]
        model: Option<String>,
        /// Context per slot, in tokens.
        #[arg(short = 'c', long, default_value_t = 262144)]
        ctx_size: usize,
        /// Slots: requests served at once (1, 2 or 4; also -np). With more than one, decode is plain (no MTP).
        #[arg(long, default_value_t = 1)]
        parallel: usize,
        /// KV cache format.
        #[arg(long, default_value = "q8", value_parser = ["f16", "q8", "q4r", "q4r16"])]
        kv: String,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Decode one token at a time, without MTP speculative decoding.
        #[arg(long)]
        no_spec: bool,
    },
    /// The models banana runs, and which are in the Hugging Face cache.
    Models,
}

/// The first part of a split GGUF (or a single one) under d, not an mmproj, searched to depth 3.
fn first_gguf(d: &Path, depth: usize) -> Option<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(d).ok()?.flatten().map(|e| e.path()).collect();
    v.sort();
    let name = |p: &PathBuf| p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
    let ok = |n: &str| n.ends_with(".gguf") && !n.starts_with("mmproj") && (!n.contains("-of-") || n.contains("-00001-of-"));
    v.iter().find(|p| p.is_file() && ok(&name(p))).cloned().or_else(|| (depth > 0).then(|| v.iter().filter(|p| p.is_dir()).find_map(|p| first_gguf(p, depth - 1))).flatten())
}

/// The model to load: a path (a folder becomes the GGUF in it), else a model of `banana models`; none: the first of
/// those in the cache.
fn resolve_model(m: Option<String>) -> Result<PathBuf> {
    match m {
        Some(m) if Path::new(&m).is_dir() => first_gguf(Path::new(&m), 3).ok_or_else(|| anyhow::anyhow!("no .gguf in {m}")),
        Some(m) if Path::new(&m).exists() => Ok(m.into()),
        Some(m) => hub::find(&m)?.resolve(),
        None => hub::BUILDS.iter().find_map(|b| b.cached())
            .ok_or_else(|| anyhow::anyhow!("no model in the Hugging Face cache: `banana serve -m {}` downloads one (see `banana models`)", hub::BUILDS[0].name)),
    }
}

/// An mmproj*.gguf in the model's folder or the one above it.
fn find_mmproj(model: &Path) -> Option<PathBuf> {
    model.ancestors().skip(1).take(2).find_map(|d| {
        let mut v: Vec<PathBuf> = std::fs::read_dir(d).ok()?.flatten().map(|e| e.path()).collect();
        v.sort();
        v.into_iter().find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("mmproj") && n.ends_with(".gguf")))
    })
}

fn header(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap()
}

fn reply(req: Request, status: u16, body: &Value) {
    let r = Response::from_string(body.to_string())
        .with_status_code(status)
        .with_header(header("Content-Type", "application/json"))
        .with_header(header("Access-Control-Allow-Origin", "*"));
    let _ = req.respond(r);
}

/// A request for the model thread: a stream's connection already has its headers (so queued and prefilling
/// requests do not time out waiting for them).
struct Job {
    req: Result<Request, Box<dyn Write + Send>>,
    path: String,
    body: Value,
}

/// An error: a status code, or an SSE error event once the stream's headers are out.
fn fail(api: Api, req: Option<Request>, out: Out, msg: &str) {
    match req {
        Some(req) => reply(req, 400, &api::error_body(api, msg)),
        None => out.fail(msg),
    }
}

fn main() -> Result<()> {
    // llama.cpp's -np
    let args = std::env::args().map(|a| if a == "-np" { "--parallel".into() } else { a });
    match Cli::parse_from(args).cmd {
        Cmd::Serve { model, ctx_size, parallel, kv, host, port, no_spec } => serve(model, ctx_size, parallel, &kv, host, port, no_spec),
        Cmd::Models => {
            for b in hub::BUILDS {
                let state = b.cached().map_or("not downloaded".into(), |p| format!("cached  {}", p.display()));
                println!("{:<18} {}\n{:<18} {state}", b.name, b.about, "");
            }
            Ok(())
        }
    }
}

fn serve(model: Option<String>, ctx_size: usize, parallel: usize, kv: &str, host: String, port: u16, no_spec: bool) -> Result<()> {
    anyhow::ensure!([1, 2, 4].contains(&parallel), "--parallel must be 1, 2 or 4");
    anyhow::ensure!(ctx_size >= 4 && ctx_size % 4 == 0, "--ctx-size must be a positive multiple of 4");
    let path = resolve_model(model)?;
    let mmproj = find_mmproj(&path);
    let t0 = std::time::Instant::now();
    eprintln!("banana: loading Qwen4");
    eprintln!("  file      {}", path.display());
    eprintln!("  vision    {}", mmproj.as_ref().map_or("off (no mmproj found)".into(), |p| p.display().to_string()));
    let mut m = chat::Model::load(&path, mmproj.as_deref(), ctx_size, parallel, kv, !no_spec && parallel == 1)?;
    let s = m.sampling;
    let slots = if parallel == 1 { "1 slot".into() } else { format!("{parallel} slots") };
    eprintln!("  context   {slots} × {} tokens, {kv} KV, {}", m.ctx, if m.spec { "MTP speculative decoding" } else { "plain decode" });
    eprintln!("  defaults  temp {}, top_k {}, top_p {}, min_p {}", s.temp, s.top_k, s.top_p, s.min_p);
    eprintln!("  loaded in {:.1} s", t0.elapsed().as_secs_f64());

    let server = Server::http((host.as_str(), port)).map_err(|e| anyhow::anyhow!("{e}"))?;
    eprintln!("serving model id \"{}\" on http://{host}:{port}", m.name);
    let (tx, rx) = mpsc::channel::<Job>();
    let (name, ctx) = (m.name.clone(), m.ctx);
    std::thread::spawn(move || {
        for mut req in server.incoming_requests() {
            let path = req.url().split('?').next().unwrap_or("").trim_end_matches('/').to_string();
            match (req.method(), path.as_str()) {
                (Method::Options, _) => {
                    let r = Response::empty(204)
                        .with_header(header("Access-Control-Allow-Origin", "*"))
                        .with_header(header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"))
                        .with_header(header("Access-Control-Allow-Headers", "*"));
                    let _ = req.respond(r);
                }
                (Method::Get, "/health" | "/v1/health") => reply(req, 200, &json!({"status": "ok"})),
                (Method::Get, "/v1/models" | "/models") => {
                    let m = json!({"id": name, "object": "model", "created": 0, "owned_by": "banana", "meta": {"n_ctx_train": ctx}});
                    reply(req, 200, &json!({"object": "list", "data": [m]}));
                }
                (Method::Get, "/props") => reply(req, 200, &json!({"model_path": name, "default_generation_settings": {"n_ctx": ctx}, "modalities": {"vision": true}})),
                (Method::Post, "/v1/chat/completions" | "/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens") => {
                    let mut s = String::new();
                    let body = req.as_reader().read_to_string(&mut s).ok().and_then(|_| serde_json::from_str::<Value>(&s).ok());
                    match body {
                        Some(body) => {
                            let req = if body["stream"] == true && !path.ends_with("count_tokens") {
                                let mut w = req.into_writer();
                                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
                                if w.write_all(head.as_bytes()).and_then(|_| w.flush()).is_err() {
                                    continue;
                                }
                                Err(w)
                            } else {
                                Ok(req)
                            };
                            let _ = tx.send(Job { req, path, body });
                        }
                        None => {
                            eprintln!("400 {path}: the body is not JSON");
                            reply(req, 400, &json!({"error": {"message": "the body is not JSON", "type": "invalid_request_error"}}));
                        }
                    }
                }
                _ => {
                    eprintln!("404 {} {path}", req.method());
                    reply(req, 404, &json!({"error": {"message": format!("no endpoint {path}"), "type": "not_found_error"}}));
                }
            }
        }
    });

    if parallel > 1 {
        return serve_batched(&mut m, rx, parallel);
    }
    for (n, job) in rx.into_iter().enumerate() {
        if let Some((mut reply, g)) = prepare_job(&m, n + 1, job) {
            let result = m.generate(&g, &mut |ev| reply.out.ev(ev));
            reply.finish(result);
        }
    }
    Ok(())
}

struct JobReply {
    api: Api,
    id: usize,
    req: Option<Request>,
    out: Out,
}

impl JobReply {
    fn finish(self, result: Result<chat::Done>) {
        let Self { api, id, req, out } = self;
        match result {
            Ok(d) => {
                let finish = match &d.finish {
                    chat::Finish::Stop => "stop".into(),
                    chat::Finish::Length => "length".into(),
                    chat::Finish::Tools => "tool calls".into(),
                    chat::Finish::StopSeq(s) => format!("stop sequence {s:?}"),
                };
                let new = d.prompt - d.cached;
                eprintln!(
                    "#{id} done ({finish}): prompt {} tokens, {} cached, {new} in {:.2} s ({:.0} tok/s) | {} generated in {:.2} s ({:.1} tok/s)",
                    d.prompt, d.cached, d.prompt_ms / 1e3, new as f64 * 1e3 / d.prompt_ms.max(1e-9),
                    d.generated, d.gen_ms / 1e3, d.generated as f64 * 1e3 / d.gen_ms.max(1e-9)
                );
                if let (Some(b), Some(req)) = (out.finish(&d), req) {
                    reply(req, 200, &b);
                }
            }
            Err(e) => {
                eprintln!("#{id} error: {e}");
                fail(api, req, out, &e.to_string());
            }
        }
    }
}

fn prepare_job(m: &chat::Model, id: usize, Job { req, path, body }: Job) -> Option<(JobReply, chat::Gen)> {
    let api = if path.starts_with("/v1/messages") { Api::Anthropic } else { Api::OpenAi };
    // the model name the client asked for comes back
    let name = body["model"].as_str().map_or_else(|| m.name.clone(), String::from);
    let alias = if name == m.name { String::new() } else { format!(" as \"{name}\"") };
    let (req, out) = match req {
        Ok(req) => (Some(req), Out::new(api, &name, None, &body)),
        Err(w) => (None, Out::new(api, &name, Some(w), &body)),
    };
    let g = match api::parse(api, &body, m) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("#{id} {path}{alias}: bad request: {e}");
            fail(api, req, out, &e.to_string());
            return None;
        }
    };
    if path.ends_with("count_tokens") {
        match (m.count(&g), req) {
            (Ok(n), Some(req)) => {
                eprintln!("#{id} {path}{alias}: {n} tokens");
                reply(req, 200, &json!({"input_tokens": n}));
            }
            (Err(e), req) => {
                eprintln!("#{id} {path}{alias}: error: {e}");
                fail(api, req, out, &e.to_string());
            }
            _ => {}
        }
        return None;
    }
    let plural = |k: usize, w: &str| format!("{k} {w}{}", if k == 1 { "" } else { "s" });
    let mut what = vec![plural(g.messages.len(), "message")];
    if !g.tools.is_empty() {
        what.push(plural(g.tools.len(), "tool"));
    }
    if !g.images.is_empty() {
        what.push(plural(g.images.len(), "image"));
    }
    what.push(format!("reasoning {}", g.effort.as_deref().unwrap_or("default")));
    if let Some(k) = g.max_tokens {
        what.push(format!("max {k}"));
    }
    let mode = if req.is_some() { "" } else { ", stream" };
    eprintln!("#{id} {path}{alias}{mode}: {}", what.join(", "));
    Some((JobReply { api, id, req, out }, g))
}

struct BatchReply {
    id: usize,
    events: mpsc::SyncSender<chat::Ev>,
    result: mpsc::Sender<Result<chat::Done>>,
    alive: Arc<AtomicBool>,
}

impl BatchReply {
    fn new(mut reply: JobReply) -> Self {
        let id = reply.id;
        let (events, incoming) = mpsc::sync_channel(256);
        let (result, finished) = mpsc::channel();
        let alive = Arc::new(AtomicBool::new(true));
        let connected = Arc::clone(&alive);
        // A slow stream must not block decode or the other clients. Heartbeats also
        // let a disconnect retire a slot before a long prefill finishes.
        std::thread::spawn(move || {
            loop {
                let sent = match incoming.recv_timeout(std::time::Duration::from_secs(10)) {
                    Ok(ev) => reply.out.ev(ev),
                    Err(mpsc::RecvTimeoutError::Timeout) => reply.out.ping(),
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                };
                if !sent {
                    connected.store(false, Ordering::Relaxed);
                    return;
                }
            }
            if let Ok(result) = finished.recv() {
                reply.finish(result);
            }
        });
        Self { id, events, result, alive }
    }

    fn ev(&self, ev: chat::Ev) -> bool {
        self.events.try_send(ev).is_ok()
    }

    fn connected(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }

    fn finish(self, result: Result<chat::Done>) {
        let _ = self.result.send(result);
    }
}

#[derive(Clone, Copy)]
struct PromptFork {
    source: usize,
    request: usize,
    at: usize,
}

fn serve_batched(m: &mut chat::Model, rx: mpsc::Receiver<Job>, parallel: usize) -> Result<()> {
    use rayon::prelude::*;

    let mut active: Vec<Option<(BatchReply, chat::BatchGen)>> = (0..parallel).map(|_| None).collect();
    let mut forks: Vec<Option<PromptFork>> = vec![None; parallel];
    let mut id = 0;
    let mut prefill_cursor = 0;
    let mut next_prefill = std::time::Instant::now();
    let mut closed = false;
    loop {
        for (slot, entry) in active.iter_mut().enumerate() {
            if entry.as_ref().is_some_and(|(reply, _)| !reply.connected()) {
                *entry = None;
                forks[slot] = None;
            }
        }
        let mut free: Vec<_> = active.iter().enumerate().filter_map(|(slot, g)| g.is_none().then_some(slot)).collect();
        while !closed && !free.is_empty() {
            let job = if free.len() == parallel {
                m.release_prefill_scratch()?;
                rx.recv().map_err(|_| mpsc::TryRecvError::Disconnected)
            } else {
                rx.try_recv()
            };
            let job = match job {
                Ok(job) => job,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    closed = true;
                    break;
                }
            };
            id += 1;
            let Some((reply, generation)) = prepare_job(m, id, job) else { continue };
            match m.admit(generation, &free) {
                Ok((slot, generation)) => {
                    eprintln!("#{id} admitted to slot {}", slot + 1);
                    forks[slot] = active.iter().enumerate().filter_map(|(source, entry)| {
                        let (reply, src) = entry.as_ref()?;
                        if forks[source].is_some() { return None; }
                        let at = m.shared_prompt(slot, &generation, source, src)?;
                        Some(PromptFork { source, request: reply.id, at })
                    }).max_by_key(|fork| fork.at);
                    active[slot] = Some((BatchReply::new(reply), generation));
                    free.retain(|&available| available != slot);
                }
                Err(err) => reply.finish(Err(err)),
            }
        }
        if free.len() == parallel {
            break;
        }

        for (slot, fork) in forks.iter_mut().enumerate() {
            let Some(link) = *fork else { continue };
            let valid = active[link.source].as_ref().is_some_and(|(reply, _)| reply.id == link.request);
            let pos = m.prefix_len(link.source);
            if valid && pos < link.at {
                continue;
            }
            *fork = None;
            if valid && pos == link.at {
                let (reply, dst) = active[slot].as_mut().unwrap();
                m.fork_prompt(link.source, slot, dst)?;
                eprintln!("#{} reused {} prompt tokens from #{}", reply.id, pos, link.request);
            }
        }

        let decoding = active.iter().enumerate().any(|(slot, request)| {
            forks[slot].is_none() && request.as_ref().is_some_and(|(_, generation)| !m.needs_prefill(slot, generation))
        });
        let prefill_slot = (0..parallel).map(|n| (prefill_cursor + n) % parallel).find(|&slot| {
            forks[slot].is_none() && active[slot].as_ref().is_some_and(|(_, generation)| m.needs_prefill(slot, generation))
        });
        if let Some(slot) = prefill_slot.filter(|_| !decoding || std::time::Instant::now() >= next_prefill) {
            prefill_cursor = (slot + 1) % parallel;
            let start = std::time::Instant::now();
            let limit = forks.iter().flatten().filter(|fork| fork.source == slot)
                .map(|fork| fork.at).min().unwrap_or(usize::MAX);
            if let Err(err) = m.prefill_batch_chunk(slot, &mut active[slot].as_mut().unwrap().1, decoding, limit) {
                let (reply, _) = active[slot].take().unwrap();
                reply.finish(Err(err));
                m.reset_batch_slot(slot)?;
            }
            // Give ongoing generation time to run between chunks from a newly admitted prompt.
            next_prefill = std::time::Instant::now() + start.elapsed();
            if limit != usize::MAX && (m.prefix_len(slot) == limit || active[slot].is_none()) {
                // Resolve forks at this exact frontier before decoding or advancing the source again.
                continue;
            }
        }

        let ready: Vec<_> = active.iter().enumerate().filter_map(|(slot, request)| {
            let (_, generation) = request.as_ref()?;
            (forks[slot].is_none() && !m.needs_prefill(slot, generation)).then(|| (slot, generation.token()))
        }).collect();
        if ready.is_empty() {
            continue;
        }
        if !active.iter().enumerate().any(|(slot, request)| {
            request.as_ref().is_some_and(|(_, generation)| m.needs_prefill(slot, generation))
        }) {
            m.release_prefill_scratch()?;
        }
        for &(slot, _) in &ready {
            m.save_prompt(slot, &active[slot].as_ref().unwrap().1)?;
        }
        let logits = match m.decode_batch(&ready) {
            Ok(logits) => logits,
            Err(err) => {
                for (reply, _) in active.into_iter().flatten() {
                    reply.finish(Err(anyhow::anyhow!("{err}")));
                }
                return Err(err);
            }
        };
        let sampled = if let [(slot, _)] = ready.as_slice() {
            vec![(*slot, active[*slot].as_mut().unwrap().1.sample(&logits[0]))]
        } else {
            active.par_iter_mut().enumerate().filter_map(|(slot, request)| {
                let row = ready.binary_search_by_key(&slot, |&(slot, _)| slot).ok()?;
                Some((slot, request.as_mut().unwrap().1.sample(&logits[row])))
            }).collect::<Vec<_>>()
        };
        for (slot, token) in sampled {
            let (reply, generation) = active[slot].as_mut().unwrap();
            if let Some(done) = m.accept_batch(slot, generation, token, &mut |ev| reply.ev(ev)) {
                active[slot].take().unwrap().0.finish(Ok(done));
            }
        }
    }
    Ok(())
}
