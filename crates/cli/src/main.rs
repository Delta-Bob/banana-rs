//! `banana serve`: Qwen4 and Muse Glimmer 1.5 on one RX 9070 behind an HTTP server speaking the OpenAI chat
//! completions and Anthropic messages APIs (streaming, tools, reasoning, images).

mod api;
mod chat;
mod repeats;
mod speculate;
mod hub;

use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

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
        /// Context, in tokens. Muse: a pool that all conversations share, each up to 262144 of them; when it is full, the
        /// newest one pauses until there is room.
        #[arg(short = 'c', long, default_value_t = 262144)]
        ctx_size: usize,
        /// KV cache format.
        #[arg(long, default_value = "q4r", value_parser = ["f16", "q8", "q4r", "q2r"])]
        kv: String,
        /// The most requests to work on at once, as far as the context pool and memory allow; others wait. Muse only: Qwen4
        /// takes one after the other.
        #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..=16))]
        parallel: u32,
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
        /// Keep Qwen4's n-gram table (10.7 GiB) in RAM instead of reading it from the SSD: for a drive whose random
        /// reads stall. Needs about 32 GB of RAM.
        #[arg(long)]
        ngram_ram: bool,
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
fn base_model(g: &model::gguf::Gguf) -> Result<String> {
    let name = g.str("general.basename").or_else(|_| g.str("general.name"))?;
    Ok(name.replace(' ', "-"))
}

/// The context the models were trained for.
const MAX_CTX: usize = 262144;

/// What every model the server loads gets: the serve flags.
struct Settings {
    ctx: usize,
    kv: String,
    parallel: usize,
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
        if self.m.is_some() {
            eprintln!("banana: switching to {}", b.name);
        }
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
        let g = model::gguf::Gguf::open(path)?;
        let arch = g.str("general.architecture")?;
        let fallback: String = path.file_name().and_then(|n| n.to_str()).unwrap_or("model").trim_end_matches(".gguf").to_string();
        eprintln!("banana: loading {}", self.build.map_or(fallback.as_str(), |b| b.name));
        eprintln!("  file      {}", path.display());
        eprintln!("  vision    {}", mmproj.as_ref().map_or(if s.vision { "off (no mmproj found)".into() } else { "off (--vision-off)".into() }, |p| p.display().to_string()));
        let rows = match &s.ablate {
            None => None,
            Some(Some(f)) => Some(std::fs::read(f).map_err(|e| anyhow::anyhow!("--ablate {}: {e}", f.display()))?),
            Some(None) => {
                let base = base_model(&g)?;
                let (_, rows) = REFUSAL.iter().find(|(b, _)| b.eq_ignore_ascii_case(&base))
                    .ok_or_else(|| anyhow::anyhow!("--ablate: no built-in refusal subspace for {base} (give a file)"))?;
                Some(rows.to_vec())
            }
        };
        if let Some(r) = &rows {
            eprintln!("  ablate    {} KiB of directions ({})", r.len() >> 10, s.ablate.as_ref().unwrap().as_ref().map_or("built-in refusal subspace".into(), |f| f.display().to_string()));
        }
        engine::set_ablation(rows);
        let (drafter, draft) = match arch {
            "muse-glimmer" => ("DFlash-2", find_beside(path, "dflash")),
            _ => ("MTP", self.build.and_then(|b| b.draft_from())),
        };
        let draft = draft.filter(|_| s.spec);
        if let Some(d) = &draft {
            eprintln!("  draft     {drafter}, {}", d.display());
        }
        let m = chat::Model::load(&g, path, mmproj.as_deref(), draft.as_deref(), s.ctx.min(MAX_CTX), &s.kv, s.spec, (s.parallel, s.ctx))?;
        let sp = m.sampling;
        let ctx = if m.runs() { format!("{} tokens, up to {} per conversation and {} at once", s.ctx, m.ctx, s.parallel) } else { format!("{} tokens", m.ctx) };
        eprintln!("  context   {ctx}, {} KV, {}", s.kv, if m.spec { format!("{drafter} speculative decoding") } else { "plain decode".into() });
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

/// Streaming headers are sent before queueing so the client can wait through prefill.
enum Connection {
    Buffered(Request),
    Stream(Box<dyn Write + Send>),
}

impl Connection {
    fn reply_to(self, api: Api, name: &str, body: &Value) -> (Option<Request>, Out) {
        match self {
            Self::Buffered(req) => (Some(req), Out::new(api, name, None, body)),
            Self::Stream(w) => (None, Out::new(api, name, Some(w), body)),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Endpoint {
    Chat,
    Messages,
    CountTokens,
}

impl Endpoint {
    fn post(path: &str) -> Option<Self> {
        match path {
            "/v1/chat/completions" | "/chat/completions" => Some(Self::Chat),
            "/v1/messages" => Some(Self::Messages),
            "/v1/messages/count_tokens" => Some(Self::CountTokens),
            _ => None,
        }
    }

    fn api(self) -> Api {
        match self {
            Self::Chat => Api::OpenAi,
            Self::Messages | Self::CountTokens => Api::Anthropic,
        }
    }
}

struct Job {
    connection: Connection,
    endpoint: Endpoint,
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
    match Cli::parse().cmd {
        Cmd::Serve { model, ctx_size, kv, parallel, host, port, spec_off, vision_off, ngram_ram, ablate } => {
            engine::NGRAM_RAM.store(ngram_ram, std::sync::atomic::Ordering::Relaxed);
            let s = Settings { ctx: ctx_size, kv, parallel: parallel as usize, spec: !spec_off, vision: !vision_off, ablate };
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
    anyhow::ensure!(s.ctx >= 4 && s.ctx % 4 == 0, "--ctx-size must be a positive multiple of 4");
    // the port first: a bad --host or a port in use fails before the load
    let server = Server::http((host.as_str(), port)).map_err(|e| anyhow::anyhow!("{host}:{port}: {e}"))?;
    // -m: serve that model alone, no swapping
    let pinned = model.is_some();
    let (path, build) = resolve_model(model, s.vision)?;
    let (vision, ctx) = (s.vision, s.ctx.min(MAX_CTX));
    // Keep the API's advertised local model name, but recognize the cached alias for routing.
    // Otherwise the first request by name unloads and reloads identical weights.
    let loaded = build.or_else(|| hub::BUILDS.iter().find(|b| {
        b.cached(vision).is_some_and(|cached| same_model_files(&path, &cached, vision))
    }));
    let mut router = Router { s, path, build: loaded, m: None };
    // the models requests can name: the default first, then the other downloaded ones of `banana models`. Without -m,
    // the first request loads the one it names
    let first = match build {
        Some(b) if !pinned => b.name.to_string(),
        _ => {
            let name = router.model()?.name.clone();
            build.map_or(name, |b| b.name.to_string())
        }
    };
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
                (Method::Post, _) => {
                    let Some(endpoint) = Endpoint::post(&path) else {
                        not_found(req, &path);
                        continue;
                    };
                    let mut s = String::new();
                    let body = req.as_reader().read_to_string(&mut s).ok().and_then(|_| serde_json::from_str::<Value>(&s).ok());
                    match body {
                        Some(body) => {
                            let connection = if body["stream"] == true && endpoint != Endpoint::CountTokens {
                                let mut w = req.into_writer();
                                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
                                if w.write_all(head.as_bytes()).and_then(|_| w.flush()).is_err() {
                                    continue;
                                }
                                Connection::Stream(w)
                            } else {
                                Connection::Buffered(req)
                            };
                            let _ = tx.send(Job { connection, endpoint, path, body });
                        }
                        None => {
                            eprintln!("400 {path}: the body is not JSON");
                            reply(req, 400, &json!({"error": {"message": "the body is not JSON", "type": "invalid_request_error"}}));
                        }
                    }
                }
                _ => not_found(req, &path),
            }
        }
    });

    work(router, rx, pinned)
}

/// Jobs that wait for their turn.
struct Queue {
    rx: mpsc::Receiver<Job>,
    jobs: VecDeque<Job>,
    beat: std::time::Instant,
}

impl Queue {
    /// Takes in new jobs, and now and then gives those that wait a sign of life; the ones whose client is gone go.
    fn tend(&mut self) {
        self.jobs.extend(self.rx.try_iter());
        if self.beat.elapsed().as_secs() >= 2 {
            self.beat = std::time::Instant::now();
            self.jobs.retain_mut(|j| match &mut j.connection {
                Connection::Stream(w) => api::ping(w),
                Connection::Buffered(_) => true,
            });
        }
    }
}

/// Serves the jobs: Qwen4 one after the other, Muse as many at once as it has room for.
fn work(mut router: Router, rx: mpsc::Receiver<Job>, pinned: bool) -> Result<()> {
    let mut id = 0;
    let mut waiting = Queue { rx, jobs: VecDeque::new(), beat: std::time::Instant::now() };
    let mut active: Vec<(JobReply, chat::Run)> = Vec::new();
    // those that wait for room: paused ones, then a new one
    let mut pending: Vec<(JobReply, chat::Run)> = Vec::new();
    // time that decoding is owed for a long prompt's chunks
    let mut owed = std::time::Duration::ZERO;
    loop {
        if active.is_empty() && pending.is_empty() && waiting.jobs.is_empty() {
            match waiting.rx.recv() {
                Ok(job) => waiting.jobs.push_back(job),
                Err(_) => return Ok(()),
            }
        }
        waiting.tend();
        loop {
            if pending.is_empty() {
                let Some(job) = waiting.jobs.front() else { break };
                let other = wants(router.build, &job.body).filter(|_| !pinned);
                // another model has to wait for the sessions to end, and everything after it for that model
                if !active.is_empty() && (other.is_some() || !router.model()?.admits(active.len())?) {
                    break;
                }
                let job = waiting.jobs.pop_front().unwrap();
                id += 1;
                if let Some(b) = other
                    && let Err(e) = router.select(b)
                {
                    reject(id, job, &e);
                    continue;
                }
                let m = match router.model() {
                    Ok(m) => m,
                    Err(e) => {
                        reject(id, job, &e);
                        continue;
                    }
                };
                let Some((mut reply, g)) = prepare_job(m, id, job) else { continue };
                if !m.runs() {
                    let result = m.generate(&g, &mut |ev| {
                        waiting.tend();
                        reply.out.ev(ev)
                    });
                    reply.finish(result);
                    continue;
                }
                match m.start(&g, id) {
                    Ok(run) => pending.push((reply, run)),
                    Err(e) => {
                        reply.finish(Err(e));
                        continue;
                    }
                }
            }
            match router.model()?.seat(&mut pending[0].1, &mut runs(&mut active)) {
                Ok(true) => active.push(pending.remove(0)),
                Ok(false) => break,
                Err(e) => pending.remove(0).0.finish(Err(e)),
            }
        }
        for i in (0..pending.len()).rev() {
            let (reply, run) = &mut pending[i];
            if !run.alive(&mut |ev| reply.out.ev(ev)) {
                let (reply, run) = pending.remove(i);
                reply.finish(Ok(run.stopped()));
            }
        }
        if active.is_empty() {
            continue;
        }
        let m = router.model()?;
        while active.len() > 1 && !m.fits(&runs(&mut active))? {
            let i = (0..active.len()).max_by_key(|&i| active[i].1.id).unwrap();
            let (reply, mut run) = active.remove(i);
            m.pause(&mut run);
            eprintln!("#{} waits: the context pool is full", run.id);
            pending.insert(0, (reply, run));
        }
        let t = std::time::Instant::now();
        // prompts first, the shortest one before the others: rounds pay with many sessions. Only a long prompt shares the
        // time with those that already decode
        let prompt = (0..active.len()).filter(|&i| active[i].1.left() > 0 && !active[i].1.waits(active.iter().map(|a| &a.1))).min_by_key(|&i| active[i].1.left());
        let decoding = active.iter().any(|(_, r)| r.left() == 0);
        if let Some(i) = prompt.filter(|_| !decoding || owed.is_zero()) {
            let (reply, run) = &mut active[i];
            let long = run.left() > LONG;
            let r = m.prefill(run);
            if long && decoding {
                owed = t.elapsed();
            }
            if r.is_err() || !run.alive(&mut |ev| reply.out.ev(ev)) {
                let (reply, run) = active.remove(i);
                reply.finish(r.map(|_| run.stopped()));
            }
            continue;
        }
        let (mut at, mut outs, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        for (i, (reply, run)) in active.iter_mut().enumerate().filter(|(_, (_, r))| r.left() == 0) {
            at.push(i);
            outs.push(&mut reply.out);
            runs.push(run);
        }
        match m.round(&mut runs, &mut |i, ev| outs[i].ev(ev)) {
            Ok(done) => for (i, d) in done.into_iter().rev() {
                active.remove(at[i]).0.finish(Ok(d));
            },
            // the engine's state is unknown: none of them can go on
            Err(e) => for i in at.into_iter().rev() {
                active.remove(i).0.finish(Err(anyhow::anyhow!("{e:#}")));
            },
        }
        owed = owed.saturating_sub(t.elapsed());
        // a prompt that waits also needs signs of life
        active.iter_mut().filter(|(_, r)| r.left() > 0).for_each(|(reply, r)| { r.alive(&mut |ev| reply.out.ev(ev)); });
    }
}

fn runs(active: &mut [(JobReply, chat::Run)]) -> Vec<&mut chat::Run> {
    active.iter_mut().map(|(_, r)| r).collect()
}

/// Prompts longer than this take turns with decoding.
const LONG: usize = 8192;

fn not_found(req: Request, path: &str) {
    eprintln!("404 {} {path}", req.method());
    reply(req, 404, &json!({"error": {"message": format!("no endpoint {path}"), "type": "not_found_error"}}));
}

/// Fails a request that no model could take.
fn reject(id: usize, Job { connection, endpoint, path, body }: Job, e: &anyhow::Error) {
    let api = endpoint.api();
    eprintln!("#{id} {path}: error: {e}");
    let (req, out) = connection.reply_to(api, body["model"].as_str().unwrap_or(""), &body);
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

fn prepare_job(m: &chat::Model, id: usize, Job { connection, endpoint, path, body }: Job) -> Option<(JobReply, chat::Gen)> {
    let api = endpoint.api();
    // the model name the client asked for comes back
    let name = body["model"].as_str().map_or_else(|| m.name.clone(), String::from);
    let alias = if name == m.name { String::new() } else { format!(" as \"{name}\"") };
    let (req, out) = connection.reply_to(api, &name, &body);
    let g = match api::parse(api, &body, m) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("#{id} {path}{alias}: bad request: {e}");
            fail(api, req, out, &e.to_string());
            return None;
        }
    };
    if endpoint == Endpoint::CountTokens {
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

#[test]
fn post_routes() {
    for path in ["/v1/chat/completions", "/chat/completions"] {
        assert!(Endpoint::post(path).unwrap().api() == Api::OpenAi);
    }
    assert!(Endpoint::post("/v1/messages").unwrap().api() == Api::Anthropic);
    assert!(Endpoint::post("/v1/messages/count_tokens") == Some(Endpoint::CountTokens));
    assert!(Endpoint::post("/v1/messages/other").is_none());
}
