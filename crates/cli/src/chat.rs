//! One model behind the server: prompt building (chat template, images), the prompt cache, sampling with MTP
//! drafts, and parsing the output into reasoning, text and tool calls.

use std::io::IsTerminal;
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use serde_json::Value;

use engine::muse::draft::BLOCK;
use crate::repeats::Repeats;
use crate::speculate::Lookahead;

mod parser;
mod prompt;
mod sampling;

use parser::Parser;
pub use sampling::Sampling;
use sampling::{Distribution, initial_seed, sample, sample_capped, uniform};

/// Muse Glimmer special tokens used by its output parser.
#[derive(Clone, Copy)]
struct MuseTokens {
    eom: u32,
    eot: u32,
    start: u32,
    message: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Arch {
    Qwen4,
    Muse,
}

/// A generation request, API-independent.
pub struct Gen {
    /// messages in the chat template's form; image parts are {"type": "image"}, their files in `images` in order
    pub messages: Vec<Value>,
    /// OpenAI-style tools ({"type": "function", "function": {name, description, parameters}})
    pub tools: Vec<Value>,
    pub images: Vec<Vec<u8>>,
    /// the template's reasoning_effort (off, low, high, xhigh); None: the template's default
    pub effort: Option<String>,
    pub max_tokens: Option<usize>,
    pub sampling: Sampling,
    pub stop: Vec<String>,
}

/// How the error for a prompt over the context starts: harnesses know these words (and llama.cpp's after them), and compact.
pub const TOO_LONG: &str = "prompt is too long";

pub enum Ev {
    /// still working, with nothing to show yet (now and then)
    Wait,
    /// the prompt is in: its token count, of which `cached` came from the prompt cache
    Start { prompt: usize, cached: usize },
    Think(String),
    Text(String),
    Tool { name: String, args: Value },
}

#[derive(Debug, PartialEq)]
pub enum Finish {
    Stop,
    Length,
    Tools,
    StopSeq(String),
}

pub struct Done {
    pub finish: Finish,
    pub prompt: usize,
    pub cached: usize,
    pub generated: usize,
    pub prompt_ms: f64,
    pub gen_ms: f64,
}

enum Engine {
    Qwen4(engine::qwen4::Engine, Option<engine::qwen4::vision::Vision>),
    Muse(engine::muse::Engine, Option<engine::muse::vision::Vision>),
}

impl Engine {
    fn arch(&self) -> Arch {
        match self { Self::Qwen4(..) => Arch::Qwen4, Self::Muse(..) => Arch::Muse }
    }
    fn has_vision(&self) -> bool {
        matches!(self, Self::Qwen4(_, Some(_)) | Self::Muse(_, Some(_)))
    }
    fn resume(&mut self, ids: &[u32], images: &[(usize, u64)]) -> Result<usize> {
        match self { Engine::Qwen4(e, _) => e.resume(ids, images), Engine::Muse(e, _) => e.resume(ids, images) }
    }
    fn save(&mut self) -> Result<()> {
        match self { Engine::Qwen4(e, _) => e.save(), Engine::Muse(e, _) => e.save() }
    }
    fn room(&self) -> usize {
        match self { Engine::Qwen4(e, _) => e.room(), Engine::Muse(e, _) => e.room() }
    }
    fn can_draft(&self) -> bool {
        match self { Engine::Qwen4(e, _) => e.has_mtp(), Engine::Muse(e, _) => e.has_drafter() }
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        match self { Engine::Qwen4(e, _) => e.prefill(tokens), Engine::Muse(e, _) => e.prefill(tokens) }
    }
    /// `progress` returns false to stop (Muse only).
    fn prefill_with(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize) -> bool) -> Result<Vec<f32>> {
        match self { Engine::Qwen4(e, _) => e.prefill_with(tokens, &mut |n| { progress(n); }), Engine::Muse(e, _) => e.prefill_with(tokens, progress) }
    }
    fn verify_view(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        match self { Engine::Qwen4(e, _) => e.verify_view(tokens), Engine::Muse(e, _) => e.verify_view(tokens) }
    }
}

pub struct Model {
    pub name: String,
    pub ctx: usize,
    e: Engine,
    tok: text::Tokenizer,
    tpl: text::ChatTemplate,
    muse: Option<MuseTokens>,
    eos: Vec<u32>,
    pad: u32,
    image_bounds: Option<(u32, u32)>,
    bos: String,
    pub sampling: Sampling,
    pub spec: bool,
    /// The days conversations started on, the latest last: Muse's prompt begins with the date, and a conversation that
    /// runs past midnight must keep its own to stay cached.
    dates: Vec<String>,
}

impl Model {
    /// `draft`: Qwen4: a GGUF whose MTP block drafts instead of the model's own (see `Engine::load_drafting`);
    /// Muse: its DFlash-2 drafter
    pub fn load(
        g: &model::gguf::Gguf, path: &Path, mmproj: Option<&Path>, draft: Option<&Path>,
        ctx: usize, kv: &str, spec: bool,
    ) -> Result<Self> {
        let arch = match g.str("general.architecture")? {
            "muse-glimmer" => Arch::Muse,
            "qwen4exp" => Arch::Qwen4,
            other => bail!("unsupported model architecture {other}"),
        };
        let tok = text::Tokenizer::from_gguf(g)?;
        let tpl = text::ChatTemplate::from_source(g.str("tokenizer.chat_template")?)?;
        let eos = match arch {
            Arch::Muse => ["<|end_of_text|>", "<|eot|>"],
            Arch::Qwen4 => ["<|im_end|>", "<|endoftext|>"],
        }.iter().filter_map(|s| tok.special(s)).collect();
        let f = |k: &str, d: f32| g.f32(&format!("general.sampling.{k}")).unwrap_or(d);
        let (dt, dk, dp) = match arch {
            Arch::Muse => (1.0, 64, 0.95),
            Arch::Qwen4 => (0.8, 40, 0.95),
        };
        let sampling = Sampling {
            temp: f("temp", dt),
            top_k: g.u64("general.sampling.top_k").unwrap_or(dk) as usize,
            top_p: f("top_p", dp),
            min_p: f("min_p", 0.0),
            seed: None,
        };
        let bos = g.u64("tokenizer.ggml.bos_token_id").ok()
            .map(|id| String::from_utf8_lossy(&tok.token_bytes(id as u32)).into_owned())
            .unwrap_or_default();
        let (pad, image_bounds, muse_ids) = match arch {
            Arch::Muse => {
                let sp = |s: &str| tok.special(s).ok_or_else(|| anyhow!("Muse tokenizer has no {s} token"));
                let patch = sp("<|patch|>")?;
                let bounds = (sp("<|image_start|>")?, sp("<|image_end|>")?);
                let ids = MuseTokens { eom: sp("<|eom|>")?, eot: sp("<|eot|>")?, start: sp("<|start|>")?, message: sp("<|message|>")? };
                (patch, Some(bounds), Some(ids))
            }
            Arch::Qwen4 => {
                let pad = g.u64("qwen4exp.ple.image_token_id").unwrap_or(248056) as u32;
                (pad, None, None)
            }
        };
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("model").trim_end_matches(".gguf");
        let name = name.split("-00001-of-").next().unwrap_or(name).to_string();
        let e = match arch {
            Arch::Muse => {
                let vision = mmproj.map(engine::muse::vision::Vision::load).transpose()?;
                Engine::Muse(engine::muse::Engine::load_with(path, ctx, draft.filter(|_| spec), kv)?, vision)
            }
            Arch::Qwen4 => {
                let vision = mmproj.map(engine::qwen4::vision::Vision::load).transpose()?;
                let load = || match draft {
                    Some(d) if spec => engine::qwen4::Engine::load_drafting(path, d, ctx, kv),
                    _ => engine::qwen4::Engine::load_with(path, ctx, spec, kv),
                };
                let e = match load() {
                    Err(e) if spec && e.is::<engine::qwen4::NoFit>() => {
                        let fit = e.downcast_ref::<engine::qwen4::NoFit>().map_or(0, |n| n.fit);
                        eprintln!("  note      MTP speculative decoding off: VRAM is short at {ctx} tokens (with it, -c {fit} fits)");
                        engine::qwen4::Engine::load_with(path, ctx, false, kv)?
                    }
                    r => r?,
                };
                Engine::Qwen4(e, vision)
            }
        };
        let spec = spec && e.can_draft();
        Ok(Self { name, ctx, e, tok, tpl, muse: muse_ids, eos, pad, image_bounds, bos, sampling, spec, dates: Vec::new() })
    }

    /// Runs a request; `out` gets the events and returns false to stop (the client is gone).
    pub fn generate(&mut self, g: &Gen, out: &mut dyn FnMut(Ev) -> bool) -> Result<Done> {
        let t0 = Instant::now();
        let arch = self.e.arch();
        let (ids, thinking, from) = self.prepare_prompt(g)?;
        let n = ids.len();
        if from < n - 1 {
            // progress on one line that rewrites itself, on a terminal only
            let (t, total, tty) = (Instant::now(), n - from, std::io::stderr().is_terminal());
            // Muse: a snapshot after the system prompt and its tools, which other conversations share
            let shared = self.muse.and_then(|m| ids.iter().position(|&t| t == m.eot)).map(|i| i + 1).filter(|&i| i >= from + 1024 && i < n - 1);
            let mut start = from;
            for end in shared.into_iter().chain([n - 1]) {
                let mut alive = true;
                self.e.prefill_with(&ids[start..end], &mut |done| {
                    let (s, done) = (t.elapsed().as_secs_f64(), start - from + done);
                    if tty {
                        eprint!("\r\x1b[K    prefill {}/{total} tokens, {s:.1} s, {:.0} tok/s", done + 1, done as f64 / s.max(1e-9));
                    }
                    alive = out(Ev::Wait);
                    alive
                })?;
                if !alive && arch == Arch::Muse {
                    return Ok(Done { finish: Finish::Stop, prompt: n, cached: from, generated: 0, prompt_ms: t0.elapsed().as_secs_f64() * 1e3, gen_ms: 0.0 });
                }
                if end < n - 1 {
                    self.e.save()?;
                }
                start = end;
            }
            if tty {
                eprint!("\r\x1b[K");
            }
        }
        self.e.save()?;
        if self.spec && let Engine::Qwen4(e, _) = &mut self.e {
            // step does not write the MTP row of the token it runs: the draft block's row for the last prompt
            // token (it would read stale memory there, which can hang the GPU)
            e.draft_history(&ids[n - 1..])?;
        }
        let logits = self.e.prefill(&ids[n - 1..])?;
        let mut lookahead = (self.spec && arch == Arch::Qwen4 && g.sampling.temp <= 0.0).then(|| Lookahead::new(&ids));
        let mut repeats = (self.spec && arch == Arch::Muse).then(|| Repeats::new(&ids));
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        if !out(Ev::Start { prompt: n, cached: from }) {
            return Ok(Done { finish: Finish::Stop, prompt: n, cached: from, generated: 0, prompt_ms, gen_ms: 0.0 });
        }

        let t1 = Instant::now();
        let s = g.sampling;
        let mut rng = initial_seed(s);
        let vocab = logits.len();
        let mut p = Parser::new(thinking, &g.stop, &g.tools, self.muse);
        let max = g.max_tokens.unwrap_or(usize::MAX);
        let mut generated = 0;
        let mut next = vec![sample(&logits, &s, &mut rng)];
        let profile_decode = std::env::var_os("BANANA_PROFILE").is_some();
        let mut proposals = 0;
        let mut accepted = 0;
        let mut draft_time = std::time::Duration::ZERO;
        let mut verify_time = std::time::Duration::ZERO;
        let mut beat = Instant::now();
        let finish = 'run: loop {
            // a tool call is only sent once complete
            if beat.elapsed().as_secs() >= 2 {
                if !out(Ev::Wait) {
                    break Finish::Stop;
                }
                beat = Instant::now();
            }
            for &t in &next {
                generated += 1;
                if self.eos.contains(&t) {
                    break 'run p.end(out).unwrap_or(Finish::Stop);
                }
                match p.push(&self.tok, t, out) {
                    Some(f) => break 'run f,
                    None if !p.alive() => break 'run Finish::Stop,
                    None => {}
                }
                if generated >= max || self.e.room() == 0 {
                    p.end(out);
                    break 'run Finish::Length;
                }
            }
            let x = *next.last().unwrap();
            next = match (&mut self.e, &mut lookahead) {
                (Engine::Qwen4(e, _), Some(lookup)) => lookup.step(e, &next, max - generated + 1)?,
                (engine, _) if !self.spec || engine.room() < 2 => {
                    vec![sample(engine.verify_view(&[x])?, &s, &mut rng)]
                }
                (Engine::Muse(e, _), _) => {
                    let seen = repeats.as_mut().expect("drafting");
                    seen.extend(&next);
                    let (next, offered) = block_step(e, seen, x, max - generated, &s, &self.eos, &mut rng)?;
                    proposals += offered;
                    accepted += next.len() - 1;
                    next
                }
                (Engine::Qwen4(e, _), _) => {
                    let start_draft = profile_decode.then(Instant::now);
                    e.draft(&next)?;
                    let proposal = Distribution::from_draft(e.draft_scores(), e.vocab, &s);
                    let d = proposal.draw(&mut rng);
                    if let Some(start) = start_draft { draft_time += start.elapsed(); }
                    let start_verify = profile_decode.then(Instant::now);
                    let logits = e.verify_view(&[x, d])?;
                    if let Some(start) = start_verify { verify_time += start.elapsed(); }
                    let target = Distribution::new(&logits[..vocab], &s);
                    proposals += 1;
                    let offered = proposal.probability(d);
                    let wanted = target.probability(d);
                    let draw = uniform(&mut rng);
                    if wanted >= offered || draw * offered < wanted {
                        accepted += 1;
                        vec![d, Distribution::new(&logits[vocab..], &s).draw(&mut rng)]
                    } else {
                        e.rewind(1);
                        vec![target.residual(&proposal).draw(&mut rng)]
                    }
                }
            };
        };
        if profile_decode {
            let (kernels, hits) = match &self.e {
                Engine::Qwen4(e, _) => (e.profile(false)?, e.cache_hit_rate()),
                Engine::Muse(..) => (Vec::new(), 0.0), // preserve the profile log format
            };
            eprintln!("  decode profile: {accepted}/{proposals} sampled drafts accepted, expert cache {:.1}% hits, draft {:.2} ms and verify {:.2} ms per round, final verify GPU ms {:?}",
                100.0 * hits, draft_time.as_secs_f64() * 1000.0 / proposals.max(1) as f64,
                verify_time.as_secs_f64() * 1000.0 / proposals.max(1) as f64, &kernels);
        }
        Ok(Done { finish, prompt: n, cached: from, generated, prompt_ms, gen_ms: t1.elapsed().as_secs_f64() * 1e3 })
    }
}

/// A round of Muse's draft tree: runs `x`, the end of `seen`, and up to 15 drafts (31 in a long copy), and returns the
/// accepted ones with the token after them, at most `limit` tokens in all, and how many drafts were offered. Every token
/// is sampled from the model's own distribution; the tree only decides how far a round gets.
fn block_step(e: &mut engine::muse::Engine, seen: &Repeats, x: u32, limit: usize, s: &Sampling, eos: &[u32], rng: &mut u64) -> Result<(Vec<u32>, usize)> {
    let n = engine::muse::NT.min(e.room()).min(limit);
    let copy = seen.copy(n - 1);
    let (toks, parents) = if copy.len() >= BLOCK - 1 {
        // sure enough to save the drafter's time
        let toks = [&[x], &copy[..]].concat();
        e.verify(&toks)?;
        let parents = (0..toks.len()).map(|i| i.saturating_sub(1)).collect();
        (toks, parents)
    } else {
        e.draft(x)?;
        let (toks, parents) = draft_tree(e, seen, x, n.min(BLOCK));
        e.verify_tree(&toks, &parents)?;
        (toks, parents)
    };
    let (mut node, mut next) = (0, Vec::new());
    loop {
        let t = sample_capped(e.raw_row(node), |v| e.cap(v), s, rng);
        next.push(t);
        match (node + 1..toks.len()).find(|&c| parents[c] == node && toks[c] == t) {
            Some(c) if !eos.contains(&t) => node = c,
            _ => break,
        }
    }
    e.accept(node)?;
    Ok((next, toks.len() - 1))
}

/// Flattens the drafter's scores, which are overconfident: 0.6 to 0.7 gives the most tokens per round.
const DRAFT_BETA: f32 = 0.7;

/// The `n` likeliest nodes of the tree after `x` that the drafter and `seen`, which ends in `x`, propose, best first:
/// tokens and parents, parents before children.
fn draft_tree(e: &engine::muse::Engine, seen: &Repeats, x: u32, n: usize) -> (Vec<u32>, Vec<usize>) {
    let (mut toks, mut parents, mut paths) = (vec![x], vec![0], vec![Vec::new()]);
    let mut open: Vec<(f32, usize, u32)> = Vec::new();
    let mut p = 1.0;
    while toks.len() < n {
        let node = toks.len() - 1;
        let path: &Vec<u32> = &paths[node];
        if path.len() < BLOCK - 1 {
            let (ids, scores) = e.draft_scores(path.len(), toks[node]);
            let m = scores.iter().cloned().fold(f32::MIN, f32::max);
            let mut next = scores.map(|s| ((s - m) * DRAFT_BETA).exp());
            let copy = seen.after(path);
            let z = p * (1.0 - copy.map_or(0.0, |c| c.1)) / next.iter().sum::<f32>();
            next.iter_mut().for_each(|q| *q *= z);
            if let Some((t, q)) = copy {
                match ids.iter().position(|&id| id == t) {
                    Some(i) => next[i] += p * q,
                    None => open.push((p * q, node, t)),
                }
            }
            open.extend(ids.iter().zip(next).map(|(&id, q)| (q, node, id)));
        }
        let Some(best) = (0..open.len()).max_by(|&a, &b| open[a].0.total_cmp(&open[b].0)) else { break };
        let (q, parent, id) = open.swap_remove(best);
        p = q;
        paths.push([&paths[parent][..], &[id]].concat());
        toks.push(id);
        parents.push(parent);
    }
    (toks, parents)
}
