//! `banana serve`: Qwen4 and Muse Glimmer 1.5 on one RX 9070 behind an HTTP server speaking the OpenAI chat
//! completions and Anthropic messages APIs (streaming, tools, reasoning, images, videos).

mod api;
mod chat;
mod http;
mod log;
mod repeats;
mod video;
mod speculate;
mod hub;

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

use api::{Api, Out};
use http::Request;
use log::{Doing, Now, Row, request};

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
        /// Context, in tokens: a pool that all conversations share, the only thing that sizes the KV cache. Each one can
        /// grow to --max-len of it; when it is full, the newest one pauses until there is room. Qwen4's and NemoChonk's take turns in it instead: each can have all of it.
        #[arg(short = 'c', long, default_value_t = 262144)]
        ctx_size: usize,
        /// The most tokens one conversation can have, never more than -c. Default: the length the model was trained for
        /// (1048576, all of them). Longer prompts are rejected.
        #[arg(long)]
        max_len: Option<usize>,
        /// Allows a --max-len past the length the model was trained for, where its answers are untested.
        #[arg(long)]
        max_len_override: bool,
        /// KV cache format.
        #[arg(long, default_value = "q4r", value_parser = ["f16", "q4r", "q2r"])]
        kv: String,
        /// The most requests to work on at once. By default as many as the context pool and memory allow, up to 16; others wait.
        /// Muse works on all of them together; Qwen4 and NemoChonk give each a turn of a second or more.
        #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..=16))]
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
        /// for Qwen4, one row of 6656 f32 for Muse, or 3 rows of 3072 f32 for each of NemoChonk's 40 layers (e.g. a refusal
        /// subspace, for abliteration without editing the weights). Bare --ablate: the built-in refusal subspace of
        /// Qwen4-35B-A3B (any quant), Muse Glimmer 1.5 or NemoChonk Nano.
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
    // `B` (3 directions for each of the layers 8 to 35) of OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored's
    // abliteration_edit.safetensors, times the square root of its strength `s` (Mistral 5 ecosystem open-weight licence)
    ("NemoChonk-Nano-95B-A7B-Preview", include_bytes!("refusal-nemochonk-nano-95b-a7b.f32")),
];

/// The base model a GGUF says it is (general.basename, else general.name).
fn base_model(g: &model::gguf::Gguf) -> Result<String> {
    let name = g.str("general.basename").or_else(|_| g.str("general.name"))?;
    Ok(name.replace(' ', "-"))
}

/// The context a model was trained for, by its architecture.
fn trained_len(arch: &str) -> usize {
    match arch {
        "muse-glimmer" | "qwen4exp" | "nemochonk" => 1 << 20,
        _ => 262144,
    }
}

/// What a conversation with the model at `path` can have, as `conversation_cap` makes it (without its checks).
fn cap_of(path: &Path, s: &Settings) -> usize {
    let arch = model::gguf::Gguf::open(path).ok().and_then(|g| g.str("general.architecture").ok().map(String::from));
    s.max_len.unwrap_or(trained_len(arch.as_deref().unwrap_or(""))).min(s.ctx)
}

/// The most tokens one conversation can have: --max-len (default: the trained length), clamped to the pool.
fn conversation_cap(s: &Settings, trained: usize, name: &str) -> Result<usize> {
    let want = s.max_len.unwrap_or(trained);
    anyhow::ensure!(want <= trained || s.max_len_override,
        "--max-len {want} is past the {trained} tokens {name} was trained for (--max-len-override allows it)");
    if want > s.ctx {
        let what = if s.max_len.is_some() { format!("--max-len {want}") } else { format!("{name}'s trained length, {want}") };
        eprintln!("  note      {what} is more than the -c pool: a conversation can have up to {} tokens", s.ctx);
    }
    Ok(want.min(s.ctx))
}

/// What every model the server loads gets: the serve flags.
struct Settings {
    /// the context pool
    ctx: usize,
    max_len: Option<usize>,
    max_len_override: bool,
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
            log::line(&format!("switching to {}", b.name));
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
        let t0 = Instant::now();
        let g = model::gguf::Gguf::open(path)?;
        let arch = g.str("general.architecture")?;
        let fallback: String = path.file_name().and_then(|n| n.to_str()).unwrap_or("model").trim_end_matches(".gguf").to_string();
        log::clear();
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
            "nemochonk" => ("MTP", find_beside(path, "mtp")),
            _ => ("MTP", self.build.and_then(|b| b.draft_from())),
        };
        let draft = draft.filter(|_| s.spec);
        if let Some(d) = &draft {
            eprintln!("  draft     {drafter}, {}", d.display());
        }
        let cap = conversation_cap(s, trained_len(arch), self.build.map_or(fallback.as_str(), |b| b.name))?;
        let mut m = chat::Model::load(&g, path, mmproj.as_deref(), draft.as_deref(), cap, &s.kv, s.spec, (s.parallel, s.ctx))?;
        let sp = m.sampling;
        let ctx = if m.together() {
            let (seats, full) = (m.seats(), s.ctx / m.ctx);
            let fit = if full < seats { format!("{full} at the full {}, or up to {seats} shorter ones", m.ctx) } else { format!("{seats}, each up to the full {}", m.ctx) };
            format!("{} tokens, conversations at once: {fit}", s.ctx)
        } else {
            let seats = m.seats();
            format!("{} tokens, up to {seats} conversations taking turns", m.ctx)
        };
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

fn reply(req: Request, status: u16, body: &Value) {
    req.respond(status, "", Some(&body.to_string()));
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
    /// When it came.
    at: Instant,
    connection: Connection,
    endpoint: Endpoint,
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
        Cmd::Serve { model, ctx_size, max_len, max_len_override, kv, parallel, host, port, spec_off, vision_off, ngram_ram, ablate } => {
            engine::NGRAM_RAM.store(ngram_ram, std::sync::atomic::Ordering::Relaxed);
            let s = Settings { ctx: ctx_size, max_len, max_len_override, kv, parallel: parallel as usize, spec: !spec_off, vision: !vision_off, ablate };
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
    anyhow::ensure!(s.max_len.is_none_or(|n| n >= 4 && n % 4 == 0), "--max-len must be a positive multiple of 4");
    // the port first: a bad --host or a port in use fails before the load
    let listener = std::net::TcpListener::bind((host.as_str(), port)).with_context(|| format!("{host}:{port}"))?;
    // -m: serve that model alone, no swapping
    let pinned = model.is_some();
    let (path, build) = resolve_model(model, s.vision)?;
    let vision = s.vision;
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
    let others = hub::BUILDS.iter().filter(|b| !pinned && b.name != first).filter_map(|b| Some((b.name.to_string(), b.cached(vision)?)));
    // each with what a conversation can have
    let ids: Vec<(String, usize)> = std::iter::once((first.clone(), router.path.clone())).chain(others)
        .map(|(id, p)| { let cap = cap_of(&p, &router.s); (id, cap) }).collect();
    eprintln!("serving {} on http://{host}:{port}", ids.iter().map(|i| i.0.as_str()).collect::<Vec<_>>().join(", "));
    log::begin();
    let (tx, rx) = mpsc::channel::<Job>();
    std::thread::spawn(move || http::serve(listener, move |req| match (req.method.as_str(), req.path.as_str()) {
        ("OPTIONS", _) => req.respond(204, "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\n", None),
        ("GET", "/health" | "/v1/health") => reply(req, 200, &json!({"status": "ok"})),
        ("GET", "/v1/models" | "/models") => {
            let data: Vec<Value> = ids.iter().map(|(id, cap)| json!({"id": id, "object": "model", "created": 0, "owned_by": "banana", "meta": {"n_ctx_train": cap}})).collect();
            reply(req, 200, &json!({"object": "list", "data": data}));
        }
        ("GET", "/metrics") => req.respond(200, "", Some(&log::metrics())),
        ("GET", "/props") => reply(req, 200, &json!({"model_path": ids[0].0, "default_generation_settings": {"n_ctx": ids[0].1}, "modalities": {"vision": vision}})),
        ("POST", path) => {
            let Some(endpoint) = Endpoint::post(path) else { return not_found(req) };
            let Ok(body) = serde_json::from_slice::<Value>(&req.body) else {
                log::line(&format!("{} {}: the body is not JSON", log::red("400"), req.path));
                return reply(req, 400, &json!({"error": {"message": "the body is not JSON", "type": "invalid_request_error"}}));
            };
            let connection = if body["stream"] == true && endpoint != Endpoint::CountTokens {
                let Ok(w) = req.stream() else { return };
                Connection::Stream(w)
            } else {
                Connection::Buffered(req)
            };
            api::decode_videos(&body);
            let _ = tx.send(Job { at: Instant::now(), connection, endpoint, body });
        }
        _ => not_found(req),
    }));

    work(router, rx, pinned)
}

/// Jobs that wait for their turn.
struct Queue {
    rx: mpsc::Receiver<Job>,
    jobs: VecDeque<Job>,
    beat: Instant,
}

impl Queue {
    /// Takes in new jobs, and now and then gives those that wait a sign of life; the ones whose client is gone go.
    fn tend(&mut self) {
        self.jobs.extend(self.rx.try_iter());
        if self.beat.elapsed().as_secs() >= 2 {
            self.beat = Instant::now();
            self.jobs.retain_mut(|j| match &mut j.connection {
                Connection::Stream(w) => api::ping(w),
                Connection::Buffered(_) => true,
            });
        }
    }
}

/// The requests that are being answered, by id.
type Jobs = HashMap<usize, JobReply>;

/// What a round sees of the clients.
struct Live<'a> {
    jobs: &'a mut Jobs,
    queue: &'a mut Queue,
    /// What the status says, which a long step keeps up to date, and the run of each row.
    rows: Vec<(chat::Id, Row)>,
    model: log::Model,
    beat: &'a mut Instant,
}

impl chat::Clients for Live<'_> {
    fn event(&mut self, id: chat::Id, ev: chat::Ev) -> bool {
        let Some(job) = self.jobs.get_mut(&id.0) else { return false };
        let chat::Ev::Progress(doing, n) = ev else { return job.out.ev(id.1, ev) };
        self.queue.tend();
        if let Doing::Reading { at, .. } | Doing::Writing { context: at, .. } = doing {
            self.model.context.0 = at;
        }
        if let Some((_, row)) = self.rows.iter_mut().find(|r| r.0 == id) {
            (row.doing, row.n) = (doing, n);
        }
        log::status(false, || Now { rows: self.rows.iter().map(|r| r.1.clone()).collect(), queued: self.queue.jobs.len(), model: Some(self.model.clone()) });
        if self.beat.elapsed().as_secs() < 2 {
            return true;
        }
        *self.beat = Instant::now();
        // (that another one's client has gone shows in its own events)
        let mut alive = true;
        for (&i, job) in self.jobs.iter_mut() {
            alive &= job.out.ping() || i != id.0;
        }
        alive
    }

    fn waiting(&mut self) -> bool {
        self.queue.tend();
        !self.queue.jobs.is_empty()
    }
}

/// Ends a run, and its request if that was its last one or failed.
fn end(jobs: &mut Jobs, id: chat::Id, result: Result<chat::Done>) {
    let Some(job) = jobs.get_mut(&id.0) else { return };
    let all = match result {
        Ok(d) => match job.out.end(id.1, d) {
            Some(d) => Ok(d),
            None => return,
        },
        Err(e) => Err(e),
    };
    jobs.remove(&id.0).unwrap().finish(all);
}

/// Serves the jobs, as many at once as the model has room for.
fn work(mut router: Router, rx: mpsc::Receiver<Job>, pinned: bool) -> Result<()> {
    let mut id = 0;
    let mut waiting = Queue { rx, jobs: VecDeque::new(), beat: Instant::now() };
    let mut jobs = Jobs::new();
    let mut active: Vec<chat::Run> = Vec::new();
    // those that wait for room: paused ones, then those of a new request
    let mut pending: Vec<chat::Run> = Vec::new();
    // time that decoding is owed for a long prompt's chunks
    let mut owed = Duration::ZERO;
    let mut turn = 0usize;
    let mut beat = Instant::now();
    loop {
        // (a request fails as a whole)
        active.retain(|r| jobs.contains_key(&r.id.0));
        pending.retain(|r| jobs.contains_key(&r.id.0));
        let idle = active.is_empty() && pending.is_empty() && waiting.jobs.is_empty();
        let build = router.build;
        let model = |m: &mut chat::Model| log::Model { name: build.map_or(m.name.clone(), |b| b.name.into()), max_len: m.ctx, context: m.context() };
        let rows = |active: &[chat::Run], pending: &[chat::Run], jobs: &Jobs| -> Vec<(chat::Id, Row)> {
            let row = |r: &chat::Run, doing| (r.id, Row { id: r.id.0, at: jobs[&r.id.0].at, doing, n: r.counts() });
            active.iter().map(|r| row(r, r.doing(active.iter()))).chain(pending.iter().map(|r| row(r, Doing::Waiting("for room in the context pool")))).collect()
        };
        log::status(idle, || Now {
            rows: rows(&active, &pending, &jobs).into_iter().map(|r| r.1).collect(),
            queued: waiting.jobs.len(),
            model: router.m.as_mut().map(model),
        });
        if idle {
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
                let Some((reply, g)) = prepare_job(m, id, job) else { continue };
                match (0..g.n).map(|i| m.start(&g, (id, i))).collect::<Result<Vec<_>>>() {
                    Ok(runs) => {
                        pending = runs;
                        jobs.insert(id, reply);
                    }
                    Err(e) => {
                        reply.finish(Err(e));
                        continue;
                    }
                }
            }
            match router.model()?.seat(&mut pending[0], &mut active.iter_mut().collect::<Vec<_>>()) {
                Ok(true) => active.push(pending.remove(0)),
                Ok(false) => break,
                Err(e) => {
                    let id = pending.remove(0).id;
                    end(&mut jobs, id, Err(e));
                    pending.retain(|r| r.id.0 != id.0);
                }
            }
        }
        gone(&mut pending, &mut jobs);
        if active.is_empty() {
            continue;
        }
        let m = router.model()?;
        while active.len() > 1 && !m.fits(&active.iter_mut().collect::<Vec<_>>())? {
            let i = (0..active.len()).max_by_key(|&i| active[i].id).unwrap();
            let mut run = active.remove(i);
            m.pause(&mut run);
            log::line(&request(run.id.0, &log::yellow("paused"), "the context pool is full"));
            pending.insert(0, run);
        }
        let t = Instant::now();
        let mut live = Live { rows: rows(&active, &pending, &jobs), model: model(m), jobs: &mut jobs, queue: &mut waiting, beat: &mut beat };
        // prompts first: rounds pay with many sessions. Only a long prompt shares the time with those that already decode, beyond
        // what they get in its steps
        let (count, decoding) = (active.len(), active.iter().any(|r| r.left() == 0));
        let waits: Vec<bool> = active.iter().map(|r| r.waits(active.iter())).collect();
        let (mut runs, mut prompts) = (Vec::new(), Vec::new());
        for (run, waits) in active.iter_mut().zip(waits) {
            if run.left() == 0 {
                runs.push(run);
            } else if !waits && (!decoding || owed.is_zero() || !m.together()) {
                prompts.push((live.jobs[&run.id.0].at, run));
            }
        }
        // the shortest first; but every third step is for the one that came first, or a long one might never get through
        prompts.sort_by_key(|(at, r)| *at + 8 * r.reads());
        if !prompts.is_empty() {
            turn += 1;
            if turn % 3 == 0 {
                let first = (0..prompts.len()).min_by_key(|&i| prompts[i].0).unwrap();
                prompts[..=first].rotate_right(1);
            }
        }
        let mut prompts: Vec<_> = prompts.into_iter().map(|p| p.1).collect();
        let long = decoding && prompts.first().is_some_and(|r| r.left() > LONG);
        match m.round(&mut prompts, &mut runs, count, &mut live) {
            Ok(done) => for (id, d) in done {
                active.retain(|r| r.id != id);
                end(&mut jobs, id, d);
            },
            // the engine's state is unknown: none of them can go on
            Err(e) => for run in active.drain(..) {
                end(&mut jobs, run.id, Err(anyhow::anyhow!("{e:#}")));
            },
        }
        owed = if long { t.elapsed() } else { owed.saturating_sub(t.elapsed()) };
        // prompts also need signs of life, and those that wait for their turn
        active.retain(|r| jobs.contains_key(&r.id.0));
        gone(&mut active, &mut jobs);
    }
}

/// Ends the `runs` whose clients are gone.
fn gone(runs: &mut Vec<chat::Run>, jobs: &mut Jobs) {
    runs.retain_mut(|run| {
        let Some(job) = jobs.get_mut(&run.id.0) else { return false };
        let answer = run.id.1;
        let alive = run.alive(&mut |ev| job.out.ev(answer, ev));
        if !alive {
            end(jobs, run.id, Ok(run.stopped()));
        }
        alive
    });
}

/// Prompts longer than this take turns with decoding.
const LONG: usize = 8192;

fn not_found(req: Request) {
    log::line(&format!("{} {} {}", log::red("404"), req.method, req.path));
    let message = format!("no endpoint {}", req.path);
    reply(req, 404, &json!({"error": {"message": message, "type": "not_found_error"}}));
}

/// Fails a request that no model could take.
fn reject(id: usize, Job { at, connection, endpoint, body }: Job, e: &anyhow::Error) {
    let api = endpoint.api();
    log::failed(id, at, &e.to_string());
    let (req, out) = connection.reply_to(api, body["model"].as_str().unwrap_or(""), &body);
    fail(api, req, out, &e.to_string());
}

fn outcome(f: &chat::Finish) -> String {
    match f {
        chat::Finish::Length | chat::Finish::Gone => log::yellow(log::ended(f)),
        _ => log::ended(f).into(),
    }
}

struct JobReply {
    api: Api,
    id: usize,
    /// When it came, and what the log says about what it asks for.
    at: Instant,
    about: String,
    req: Option<Request>,
    out: Out,
}

impl JobReply {
    /// What all its answers took, or an error.
    fn finish(self, result: Result<chat::Done>) {
        let Self { api, id, at, about, req, out } = self;
        match result {
            Ok(d) => {
                log::finished(id, at, &d);
                log::line(&request(id, &outcome(&d.finish), &log::done(&d, at.elapsed().as_secs_f64())));
                if let (Some(b), Some(req)) = (out.finish(&d), req) {
                    reply(req, 200, &b);
                }
            }
            Err(e) => {
                log::failed(id, at, &format!("{e}  {}", log::dim(&about)));
                fail(api, req, out, &e.to_string());
            }
        }
    }
}

fn prepare_job(m: &chat::Model, id: usize, Job { at, connection, endpoint, body }: Job) -> Option<(JobReply, chat::Gen)> {
    let api = endpoint.api();
    // the model name the client asked for comes back
    let name = body["model"].as_str().map_or_else(|| m.name.clone(), String::from);
    let (req, out) = connection.reply_to(api, &name, &body);
    let g = match api::parse(api, &body, m) {
        Ok(g) => g,
        Err(e) => {
            log::failed(id, at, &format!("bad request: {e}"));
            fail(api, req, out, &e.to_string());
            return None;
        }
    };
    if endpoint == Endpoint::CountTokens {
        match (m.count(&g), req) {
            (Ok(n), Some(req)) => reply(req, 200, &json!({"input_tokens": n})),
            (Err(e), req) => {
                log::failed(id, at, &e.to_string());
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
    let videos = g.media.iter().filter(|m| matches!(m, chat::Media::Video(_))).count();
    for (n, w) in [(g.media.len() - videos, "image"), (videos, "video")] {
        if n > 0 {
            what.push(plural(n, w));
        }
    }
    what.push(format!("reasoning {}", g.effort.as_deref().unwrap_or("default")));
    if let Some(k) = g.max_tokens {
        what.push(format!("max {k}"));
    }
    Some((JobReply { api, id, at, about: what.join(", "), req, out }, g))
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

#[test]
fn conversation_caps() {
    let s = |ctx, max_len, max_len_override| Settings { ctx, max_len, max_len_override, kv: "q4r".into(), parallel: 16, spec: true, vision: true, ablate: None };
    let (muse, qwen4) = (trained_len("muse-glimmer"), trained_len("qwen4exp"));
    assert_eq!((muse, qwen4), (1 << 20, 1 << 20));
    // the trained length, clamped to the pool
    assert_eq!(conversation_cap(&s(262144, None, false), muse, "muse").unwrap(), 262144);
    assert_eq!(conversation_cap(&s(524288, None, false), muse, "muse").unwrap(), 524288);
    assert_eq!(conversation_cap(&s(2 << 20, None, false), muse, "muse").unwrap(), 1 << 20);
    // --max-len below it, and past it only with the override
    assert_eq!(conversation_cap(&s(1 << 20, Some(131072), false), muse, "muse").unwrap(), 131072);
    assert!(conversation_cap(&s(2 << 20, Some(2 << 20), false), qwen4, "qwen4").is_err());
    assert_eq!(conversation_cap(&s(2 << 20, Some(2 << 20), true), qwen4, "qwen4").unwrap(), 2 << 20);
}
