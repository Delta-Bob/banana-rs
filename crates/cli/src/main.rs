//! `banana serve`: Qwen4 and Muse Glimmer 1.5 on one RX 9070 behind an HTTP server speaking the OpenAI chat
//! completions and Anthropic messages APIs (streaming, tools, reasoning, images).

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
#[command(name = "banana", about = "Qwen4 / Muse Glimmer inference server")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Serve the OpenAI (/v1/chat/completions) and Anthropic (/v1/messages) APIs.
    Serve {
        /// The model loaded at start: one of `banana models` (downloaded to the Hugging Face cache if not there), or a
        /// .gguf (first part of a split file) or a folder holding one. Default: the first of `banana models` in the
        /// cache, else the first of them (downloaded). Given, it is the only model served; without it, a request
        /// naming another downloaded one of `banana models` (as in "model": "gsq") swaps it for that one, loaded with
        /// the same flags. Vision loads from an mmproj*.gguf next to the model or one folder up.
        #[arg(short, long)]
        model: Option<String>,
        /// Context per slot, in tokens.
        #[arg(short = 'c', long, default_value_t = 262144)]
        ctx_size: usize,
        /// Slots: requests served at once (1, 2 or 4; also -np). With more than one, decode is plain (no MTP).
        /// Muse Glimmer currently supports one slot only.
        #[arg(long, default_value_t = 1)]
        parallel: usize,
        /// KV cache format.
        #[arg(long, default_value = "q4r", value_parser = ["f16", "q8", "q4r", "q4r16"])]
        kv: String,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Decode one token at a time, without speculative decoding.
        #[arg(long)]
        spec_off: bool,
        /// No vision: the mmproj is neither downloaded nor loaded.
        #[arg(long)]
        vision_off: bool,
        /// Directions to remove from the residual stream: a file of 1 to 4 orthonormal rows of 2048 f32
        /// for Qwen4, or one row of 6656 f32 for Muse (e.g. a refusal subspace, for abliteration without editing the
        /// weights). Bare --ablate: the built-in refusal subspace of Qwen4-35B-A3B (any quant) or Muse Glimmer 1.5.
        #[arg(long, num_args = 0..=1)]
        ablate: Option<Option<PathBuf>>,
    },
    /// The models banana runs, and which are in the Hugging Face cache.
    Models,
}

/// The first part of a split GGUF (or a single one) under d, not an mmproj, searched to depth 3.
fn first_gguf(d: &Path, depth: usize) -> Option<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(d).ok()?.flatten().map(|e| e.path()).collect();
    v.sort();
    let name = |p: &PathBuf| p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
    let ok = |n: &str| n.ends_with(".gguf") && !n.starts_with("mmproj") && !n.starts_with("dflash") && (!n.contains("-of-") || n.contains("-00001-of-"));
    v.iter().find(|p| p.is_file() && ok(&name(p))).cloned().or_else(|| (depth > 0).then(|| v.iter().filter(|p| p.is_dir()).find_map(|p| first_gguf(p, depth - 1))).flatten())
}

/// The model to load: a path (a folder becomes the GGUF in it), else a model of `banana models`; none: the first of
/// those in the cache.
fn resolve_model(m: Option<String>, vision: bool) -> Result<(PathBuf, Option<&'static hub::Build>)> {
    match m {
        Some(m) if Path::new(&m).is_dir() => Ok((first_gguf(Path::new(&m), 3).ok_or_else(|| anyhow::anyhow!("no .gguf in {m}"))?, None)),
        Some(m) if Path::new(&m).exists() => Ok((m.into(), None)),
        Some(m) => {
            let b = hub::find(&m)?;
            Ok((b.resolve(vision)?, Some(b)))
        }
        // the first supported model in the cache, else the first downloaded
        None => match hub::BUILDS.iter().find_map(|b| Some((b.cached(vision)?, Some(b)))) {
            Some(found) => Ok(found),
            None => Ok((hub::BUILDS[0].resolve(vision)?, Some(&hub::BUILDS[0]))),
        },
    }
}

/// Built-in refusal subspaces (bare --ablate), by base model: they hold for every quant of it.
const REFUSAL: &[(&str, &[u8])] = &[
    // 3 directions: the SVD of the weight edits of Qwara/Qwen4-35B-A3B-Unsloth-abliterated-GGUF (Apache-2.0)
    // against unsloth/Qwen4-35B-A3B-GGUF, an exact rank 3 projection shared by every layer
    ("Qwen4-35B-A3B", include_bytes!("refusal-qwen4-35b-a3b.f32")),
    // `direction` of OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored's abliteration_edit.safetensors (Apache-2.0)
    ("Muse-Glimmer-1.5", include_bytes!("refusal-muse-glimmer-1.5-30b.f32")),
];

/// The base model a GGUF says it is (general.basename, else general.name).
fn base_model(path: &Path) -> Result<String> {
    let g = model::gguf::Gguf::open(path)?;
    let name = g.str("general.basename").or_else(|_| g.str("general.name"))?;
    Ok(name.replace(' ', "-"))
}

/// What every model the server loads gets: the serve flags.
struct Settings {
    ctx: usize,
    parallel: usize,
    kv: String,
    spec: bool,
    vision: bool,
    ablate: Option<Option<PathBuf>>,
}

/// The loaded model, swapped for another of `banana models` when a request names one.
struct Router {
    s: Settings,
    /// the model to serve, and the build it is (None: a path)
    path: PathBuf,
    build: Option<&'static hub::Build>,
    m: Option<chat::Model>,
}

/// The build a request names, if it is one of `banana models` other than `loaded`. Other names (a client's
/// default, say) mean the loaded model.
fn wants(loaded: Option<&'static hub::Build>, body: &Value) -> Option<&'static hub::Build> {
    let b = hub::BUILDS.iter().find(|b| body["model"].as_str().is_some_and(|w| b.matches(w)))?;
    (!loaded.is_some_and(|l| std::ptr::eq(l, b))).then_some(b)
}

impl Router {
    /// Makes `b` the model to serve (loaded by `model`): it must be downloaded.
    fn select(&mut self, b: &'static hub::Build) -> Result<()> {
        let path = b.cached(self.s.vision).ok_or_else(|| anyhow::anyhow!("{} is not downloaded (`banana serve -m {}` downloads it)", b.name, b.name))?;
        eprintln!("banana: switching to {}", b.name);
        self.m = None; // frees its VRAM and pinned memory before the next loads
        (self.path, self.build) = (path, Some(b));
        Ok(())
    }

    /// The model to serve, loaded if it is not.
    fn model(&mut self) -> Result<&mut chat::Model> {
        if self.m.is_none() {
            self.m = Some(self.load()?);
        }
        Ok(self.m.as_mut().unwrap())
    }

    fn load(&self) -> Result<chat::Model> {
        let (s, path) = (&self.s, &self.path);
        let mmproj = find_beside(path, "mmproj").filter(|_| s.vision);
        let t0 = std::time::Instant::now();
        let arch = model::gguf::Gguf::open(path)?.str("general.architecture")?.to_string();
        let fallback: String = path.file_name().and_then(|n| n.to_str()).unwrap_or("model").trim_end_matches(".gguf").to_string();
        eprintln!("banana: loading {}", self.build.map_or(fallback.as_str(), |b| b.name));
        eprintln!("  file      {}", path.display());
        eprintln!("  vision    {}", mmproj.as_ref().map_or(if s.vision { "off (no mmproj found)".into() } else { "off (--vision-off)".into() }, |p| p.display().to_string()));
        let rows = match &s.ablate {
            None => None,
            Some(Some(f)) => Some(std::fs::read(f).map_err(|e| anyhow::anyhow!("--ablate {}: {e}", f.display()))?),
            Some(None) => {
                let base = base_model(path)?;
                let (_, rows) = REFUSAL.iter().find(|(b, _)| b.eq_ignore_ascii_case(&base))
                    .ok_or_else(|| anyhow::anyhow!("--ablate: no built-in refusal subspace for {base} (give a file)"))?;
                Some(rows.to_vec())
            }
        };
        if let Some(r) = &rows {
            eprintln!("  ablate    {} KiB of directions ({})", r.len() >> 10, s.ablate.as_ref().unwrap().as_ref().map_or("built-in refusal subspace".into(), |f| f.display().to_string()));
        }
        engine::set_ablation(rows);
        let spec = s.spec && s.parallel == 1;
        let (drafter, draft) = match arch.as_str() {
            "muse-glimmer" => ("DFlash-2", find_beside(path, "dflash")),
            _ => ("MTP", self.build.and_then(|b| b.draft_from())),
        };
        let draft = draft.filter(|_| spec);
        if let Some(d) = &draft {
            eprintln!("  draft     {drafter}, {}", d.display());
        }
        let m = chat::Model::load(path, mmproj.as_deref(), draft.as_deref(), s.ctx, s.parallel, &s.kv, spec)?;
        let sp = m.sampling;
        let slots = if s.parallel == 1 { "1 slot".into() } else { format!("{} slots", s.parallel) };
        eprintln!("  context   {slots} x {} tokens, {} KV, {}", m.ctx, s.kv, if m.spec { format!("{drafter} speculative decoding") } else { "plain decode".into() });
        eprintln!("  defaults  temp {}, top_k {}, top_p {}, min_p {}", sp.temp, sp.top_k, sp.top_p, sp.min_p);
        eprintln!("  loaded in {:.1} s", t0.elapsed().as_secs_f64());
        Ok(m)
    }
}

/// A `prefix`*.gguf (mmproj, dflash) in the model's folder or the one above it.
fn find_beside(model: &Path, prefix: &str) -> Option<PathBuf> {
    model.ancestors().skip(1).take(2).find_map(|d| {
        let mut v: Vec<PathBuf> = std::fs::read_dir(d).ok()?.flatten().map(|e| e.path()).collect();
        v.sort();
        v.into_iter().find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix) && n.ends_with(".gguf")))
    })
}

/// A local path may name the exact cached build that a client requests by alias. Compare all
/// GGUF parts and the optional vision encoder, not just filenames or the first shard.
fn same_model_files(path: &Path, cached: &Path, vision: bool) -> bool {
    let same = |a: &Path, b: &Path| matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b);
    if !same(path, cached) {
        return false;
    }
    let (Ok(a), Ok(b)) = (model::gguf::split_parts(path), model::gguf::split_parts(cached)) else {
        return false;
    };
    if a.is_empty() || a.len() != b.len() || !a.iter().zip(&b).all(|(x, y)| same(x, y)) {
        return false;
    }
    !vision || match (find_beside(path, "mmproj"), find_beside(cached, "mmproj")) {
        (Some(a), Some(b)) => same(&a, &b),
        (None, None) => true,
        _ => false,
    }
}

#[cfg(all(test, unix))]
#[test]
fn cached_alias_needs_every_file() -> Result<()> {
    use std::fs;
    use std::os::unix::fs::symlink;
    let root = std::env::temp_dir().join(format!("banana-alias-{}-{}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()));
    fs::create_dir(&root)?;
    let (a, b) = (root.join("a"), root.join("b"));
    fs::create_dir(&a)?;
    fs::create_dir(&b)?;
    let first = "model-00001-of-00002.gguf";
    let second = "model-00002-of-00002.gguf";
    let vision = "mmproj-test.gguf";
    for file in [first, second, vision] {
        fs::write(a.join(file), [])?;
        symlink(a.join(file), b.join(file))?;
    }
    let same = |enabled| same_model_files(&a.join(first), &b.join(first), enabled);
    assert!(same(true));
    fs::remove_file(b.join(vision))?;
    assert!(!same(true));
    fs::write(b.join(vision), [])?;
    assert!(!same(true));
    assert!(same(false));
    fs::remove_file(b.join(second))?;
    assert!(!same(false));
    fs::write(b.join(second), [])?;
    assert!(!same(false));
    fs::remove_dir_all(root)?;
    Ok(())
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
        Cmd::Serve { model, ctx_size, parallel, kv, host, port, spec_off, vision_off, ablate } => {
            let s = Settings { ctx: ctx_size, parallel, kv, spec: !spec_off, vision: !vision_off, ablate };
            serve(model, host, port, s)
        }
        Cmd::Models => {
            for b in hub::BUILDS {
                let state = b.cached(false).map_or("not downloaded".into(), |p| format!("cached  {}", p.display()));
                println!("{:<18} {}\n{:<18} {state}", b.name, b.about, "");
            }
            Ok(())
        }
    }
}

fn serve(model: Option<String>, host: String, port: u16, s: Settings) -> Result<()> {
    anyhow::ensure!([1, 2, 4].contains(&s.parallel), "--parallel must be 1, 2 or 4");
    anyhow::ensure!(s.ctx >= 4 && s.ctx % 4 == 0, "--ctx-size must be a positive multiple of 4");
    // the port first: a bad --host or a port in use fails before the load
    let server = Server::http((host.as_str(), port)).map_err(|e| anyhow::anyhow!("{host}:{port}: {e}"))?;
    // -m: serve that model alone, no swapping
    let pinned = model.is_some();
    let (path, build) = resolve_model(model, s.vision)?;
    let (parallel, vision, ctx) = (s.parallel, s.vision, s.ctx);
    // Keep the API's advertised local model name, but recognize the cached alias for routing.
    // Otherwise the first request by name unloads and reloads identical weights.
    let loaded = build.or_else(|| hub::BUILDS.iter().find(|b| {
        b.cached(vision).is_some_and(|cached| same_model_files(&path, &cached, vision))
    }));
    let mut router = Router { s, path, build: loaded, m: None };
    let first = router.model()?.name.clone();
    // the models requests can name: the loaded one first, then the other downloaded ones of `banana models`
    let first = build.map_or(first, |b| b.name.to_string());
    let others = hub::BUILDS.iter().filter(|b| !pinned && b.cached(vision).is_some() && b.name != first).map(|b| b.name.to_string());
    let ids: Vec<String> = std::iter::once(first.clone()).chain(others).collect();
    eprintln!("serving {} on http://{host}:{port}", ids.join(", "));
    let (tx, rx) = mpsc::channel::<Job>();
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
                    let data: Vec<Value> = ids.iter().map(|id| json!({"id": id, "object": "model", "created": 0, "owned_by": "banana", "meta": {"n_ctx_train": ctx}})).collect();
                    reply(req, 200, &json!({"object": "list", "data": data}));
                }
                (Method::Get, "/props") => reply(req, 200, &json!({"model_path": ids[0], "default_generation_settings": {"n_ctx": ctx}, "modalities": {"vision": vision}})),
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

    let mut id = 0;
    let mut next = None;
    loop {
        let Some(job) = next.take().or_else(|| rx.recv().ok()) else { return Ok(()) };
        id += 1;
        if !pinned
            && let Some(b) = wants(router.build, &job.body)
            && let Err(e) = router.select(b)
        {
            reject(id, job, &e);
            continue;
        }
        let loaded = router.build;
        let m = match router.model() {
            Ok(m) => m,
            Err(e) => {
                reject(id, job, &e);
                continue;
            }
        };
        if parallel > 1 {
            // until a request for another model (or the end)
            next = serve_batched(m, &rx, parallel, job, &mut id, &|body| !pinned && wants(loaded, body).is_some())?;
            if next.is_none() {
                return Ok(());
            }
        } else if let Some((mut reply, g)) = prepare_job(m, id, job) {
            let result = m.generate(&g, &mut |ev| reply.out.ev(ev));
            reply.finish(result);
        }
    }
}

/// A request's reply ends: its connection, or the stream's writer.
fn reply_to(api: Api, name: &str, req: Result<Request, Box<dyn Write + Send>>, body: &Value) -> (Option<Request>, Out) {
    match req {
        Ok(req) => (Some(req), Out::new(api, name, None, body)),
        Err(w) => (None, Out::new(api, name, Some(w), body)),
    }
}

/// Fails a request that no model could take.
fn reject(id: usize, Job { req, path, body }: Job, e: &anyhow::Error) {
    let api = if path.starts_with("/v1/messages") { Api::Anthropic } else { Api::OpenAi };
    eprintln!("#{id} {path}: error: {e}");
    let (req, out) = reply_to(api, body["model"].as_str().unwrap_or(""), req, &body);
    fail(api, req, out, &e.to_string());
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
    let (req, out) = reply_to(api, &name, req, &body);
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

/// Serves `first` and the requests after it in `parallel` slots, until one for another model (`other`; returned once
/// the slots are done) or the end (None).
fn serve_batched(m: &mut chat::Model, rx: &mpsc::Receiver<Job>, parallel: usize, first: Job, id: &mut usize, other: &dyn Fn(&Value) -> bool) -> Result<Option<Job>> {
    use rayon::prelude::*;

    let mut active: Vec<Option<(BatchReply, chat::BatchGen)>> = (0..parallel).map(|_| None).collect();
    let mut forks: Vec<Option<PromptFork>> = vec![None; parallel];
    let (mut first, mut switch) = (Some(first), None);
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
        while !closed && switch.is_none() && !free.is_empty() {
            let fresh = first.is_none();
            let job = if let Some(job) = first.take() {
                Ok(job)
            } else if free.len() == parallel {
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
            if fresh {
                if other(&job.body) {
                    switch = Some(job);
                    break;
                }
                *id += 1;
            }
            let Some((reply, generation)) = prepare_job(m, *id, job) else { continue };
            match m.admit(generation, &free) {
                Ok((slot, generation)) => {
                    eprintln!("#{} admitted to slot {}", *id, slot + 1);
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
    Ok(switch)
}
