//! One model behind the server: prompt building (chat template, images), the prompt cache, sampling with MTP
//! drafts, and parsing the output into reasoning, text and tool calls.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use serde_json::Value;

use crate::log::Doing;
use crate::repeats::Repeats;
use crate::speculate::Lookahead;
use crate::video::Video;

mod parser;
mod prompt;
mod runs;
mod sampling;

use parser::Parser;
pub use prompt::content_key;
pub use runs::Run;
pub use sampling::Sampling;
use sampling::{Distribution, initial_seed, sample, uniform};

/// Muse Glimmer special tokens used by its output parser.
#[derive(Clone, Copy)]
struct MuseTokens {
    eom: u32,
    eot: u32,
    start: u32,
    message: u32,
}

/// How a model marks reasoning and tool calls.
#[derive(Clone, Copy)]
enum Markup {
    Qwen4,
    Muse(MuseTokens),
    NemoChonk,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Arch {
    Qwen4,
    Muse,
    NemoChonk,
}

pub enum Media {
    /// The file.
    Image(Vec<u8>),
    Video(Arc<Video>),
}

/// A generation request, API-independent.
pub struct Gen {
    /// messages in the chat template's form; image and video parts are {"type": "image"} and {"type": "video"}, what they are in `media` in order
    pub messages: Vec<Value>,
    /// OpenAI-style tools ({"type": "function", "function": {name, description, parameters}})
    pub tools: Vec<Value>,
    pub media: Vec<Media>,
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
    /// the same, and what it is at (Qwen4 only: Muse's `Run`s are asked)
    Progress(Doing, Counts),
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
    /// The client is.
    Gone,
}

pub struct Done {
    pub finish: Finish,
    pub n: Counts,
}

/// What a request has had so far.
#[derive(Clone, Copy, Default)]
pub struct Counts {
    pub prompt: usize,
    /// Prompt tokens that came from the prompt cache, and those the model read: again, if it was paused.
    pub cached: usize,
    pub read: usize,
    pub generated: usize,
    /// Draft tokens, and how many of them the model agreed with.
    pub drafted: usize,
    pub accepted: usize,
    pub prompt_ms: f64,
    pub gen_ms: f64,
    /// When it had its first token.
    pub first: Option<Instant>,
}

enum Engine {
    Qwen4(engine::qwen4::Engine, Option<engine::qwen4::vision::Vision>),
    Muse(engine::muse::Engine, Option<engine::muse::vision::Vision>),
    NemoChonk(engine::nemochonk::Engine, Option<engine::nemochonk::vision::Vision>),
}

impl Engine {
    fn arch(&self) -> Arch {
        match self { Self::Qwen4(..) => Arch::Qwen4, Self::Muse(..) => Arch::Muse, Self::NemoChonk(..) => Arch::NemoChonk }
    }
    fn has_vision(&self) -> bool {
        matches!(self, Self::Qwen4(_, Some(_)) | Self::Muse(_, Some(_)) | Self::NemoChonk(_, Some(_)))
    }
    /// `busy`: the sessions it must leave alone (Muse only).
    fn resume(&mut self, ids: &[u32], images: &[(usize, u64)], busy: u32) -> Result<usize> {
        match self { Engine::Qwen4(e, _) => e.resume(ids, images), Engine::Muse(e, _) => e.resume(ids, images, busy), Engine::NemoChonk(e, _) => e.resume(ids, images) }
    }
    fn save(&mut self) -> Result<()> {
        match self { Engine::Qwen4(e, _) => e.save(), Engine::Muse(e, _) => e.save(), Engine::NemoChonk(e, _) => e.save() }
    }
    fn room(&self) -> usize {
        match self { Engine::Qwen4(e, _) => e.room(), Engine::Muse(e, _) => e.room(), Engine::NemoChonk(e, _) => e.max_ctx - e.tokens.len() }
    }
    /// The MTP block's scores for the token after `next`.
    fn draft(&mut self, next: &[u32]) -> Result<(Vec<f32>, Option<&[u32]>)> {
        match self {
            Engine::Qwen4(e, _) => { e.draft(next)?; Ok(e.draft_scores()) }
            Engine::NemoChonk(e, _) => { let (scores, ids) = e.draft(next)?; Ok((scores.to_vec(), Some(ids))) }
            Engine::Muse(..) => unreachable!("Muse generates in `Run`s"),
        }
    }
    /// The scores for the token after `token`, drafted after `rows` tokens, if that is likely enough to pay: it is `sure` of `token`.
    fn draft_next(&mut self, token: u32, rows: usize, sure: f32) -> Result<Option<(Vec<f32>, Option<&[u32]>)>> {
        match self {
            Engine::NemoChonk(e, _) if sure >= engine::nemochonk::SECOND[0] && e.max_ctx - e.tokens.len() > 2 => {
                let (scores, ids) = e.draft_next(token, rows)?;
                Ok(Some((scores.to_vec(), Some(ids))))
            }
            _ => Ok(None),
        }
    }
    /// Takes back the last `n` tokens, drafts.
    fn rewind(&mut self, n: usize) {
        match self { Engine::Qwen4(e, _) => e.rewind(n), Engine::NemoChonk(e, _) => e.rewind(n), Engine::Muse(..) => unreachable!("Muse generates in `Run`s") }
    }
    fn can_draft(&self) -> bool {
        match self { Engine::Qwen4(e, _) => e.has_mtp(), Engine::Muse(e, _) => e.has_drafter(), Engine::NemoChonk(e, _) => e.has_mtp() }
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        match self { Engine::Qwen4(e, _) => e.prefill(tokens), Engine::Muse(e, _) => e.prefill(tokens), Engine::NemoChonk(e, _) => e.prefill(tokens) }
    }
    fn prefill_with(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize) -> bool) -> Result<Vec<f32>> {
        match self { Engine::Qwen4(e, _) => e.prefill_with(tokens, progress), Engine::Muse(e, _) => e.prefill_with(tokens, progress), Engine::NemoChonk(e, _) => e.prefill_with(tokens, progress) }
    }
    fn verify_view(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        match self { Engine::Qwen4(e, _) => e.verify_view(tokens), Engine::Muse(e, _) => e.verify_view(tokens), Engine::NemoChonk(e, _) => e.verify_view(tokens) }
    }
}

pub struct Model {
    pub name: String,
    pub ctx: usize,
    e: Engine,
    tok: text::Tokenizer,
    tpl: text::ChatTemplate,
    markup: Markup,
    eos: Vec<u32>,
    pad: u32,
    image_bounds: [Option<u32>; 2],
    video: Option<prompt::VideoTokens>,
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
        ctx: usize, kv: &str, spec: bool, (sessions, pool): (usize, usize),
    ) -> Result<Self> {
        let arch = match g.str("general.architecture")? {
            "muse-glimmer" => Arch::Muse,
            "qwen4exp" => Arch::Qwen4,
            "nemochonk" => Arch::NemoChonk,
            other => bail!("unsupported model architecture {other}"),
        };
        let tok = text::Tokenizer::from_gguf(g)?;
        let tpl = text::ChatTemplate::from_source(g.str("tokenizer.chat_template")?)?;
        let eos = match arch {
            Arch::Muse => &["<|end_of_text|>", "<|eot|>"][..],
            Arch::Qwen4 => &["<|im_end|>", "<|endoftext|>"],
            Arch::NemoChonk => &["</s>"],
        }.iter().filter_map(|s| tok.special(s)).collect();
        let f = |k: &str, d: f32| g.f32(&format!("general.sampling.{k}")).unwrap_or(d);
        let (dt, dk, dp) = match arch {
            Arch::Muse => (1.0, 64, 0.95),
            Arch::Qwen4 => (0.8, 40, 0.95),
            Arch::NemoChonk => (1.0, 0, 1.0),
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
        let (pad, image_bounds, video, markup) = match arch {
            Arch::Muse => {
                let sp = |s: &str| tok.special(s).ok_or_else(|| anyhow!("Muse tokenizer has no {s} token"));
                let patch = sp("<|patch|>")?;
                let bounds = [Some(sp("<|image_start|>")?), Some(sp("<|image_end|>")?)];
                let ids = MuseTokens { eom: sp("<|eom|>")?, eot: sp("<|eot|>")?, start: sp("<|start|>")?, message: sp("<|message|>")? };
                let video = prompt::VideoTokens { pad: sp("<|video|>")?, start: sp("<|vid_start|>")?, separator: sp("<|vid_frame_separator|>")?, end: sp("<|vid_end|>")? };
                (patch, bounds, Some(video), Markup::Muse(ids))
            }
            Arch::Qwen4 => {
                let pad = g.u64("qwen4exp.ple.image_token_id").unwrap_or(248056) as u32;
                (pad, [None; 2], None, Markup::Qwen4)
            }
            Arch::NemoChonk => {
                let sp = |s: &str| tok.special(s).ok_or_else(|| anyhow!("NemoChonk tokenizer has no {s} token"));
                (sp(prompt::IMG)?, [None, Some(sp("[IMG_END]")?)], None, Markup::NemoChonk)
            }
        };
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("model").trim_end_matches(".gguf");
        let name = name.split("-00001-of-").next().unwrap_or(name).to_string();
        let e = match arch {
            Arch::Muse => {
                let vision = mmproj.map(engine::muse::vision::Vision::load).transpose()?;
                Engine::Muse(engine::muse::Engine::load_sessions(path, ctx, draft.filter(|_| spec), kv, sessions, pool)?, vision)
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
            Arch::NemoChonk => {
                let vision = mmproj.map(engine::nemochonk::vision::Vision::load).transpose()?;
                Engine::NemoChonk(engine::nemochonk::Engine::load_with(path, ctx, kv, draft.filter(|_| spec))?, vision)
            }
        };
        let spec = spec && e.can_draft();
        Ok(Self { name, ctx, e, tok, tpl, markup, eos, pad, image_bounds, video, bos, sampling, spec, dates: Vec::new() })
    }

    /// Runs a request on Qwen4 (Muse: `start`); `out` gets the events and returns false to stop (the client is gone).
    pub fn generate(&mut self, g: &Gen, out: &mut dyn FnMut(Ev) -> bool) -> Result<Done> {
        let t0 = Instant::now();
        let p = self.read_prompt(g)?;
        let from = self.place_prompt(&p)?;
        let prompt::Prompt { ids, thinking, .. } = p;
        let n = ids.len();
        let mut c = Counts { prompt: n, cached: from, ..Counts::default() };
        if from < n - 1 {
            let mut alive = true;
            let mut reading = |read| {
                let time = t0.elapsed();
                (c.read, c.prompt_ms) = (read, time.as_secs_f64() * 1e3);
                alive = out(Ev::Progress(Doing::Reading { from, at: from + read, of: n, time }, c));
                alive
            };
            if reading(0) {
                self.e.prefill_with(&ids[from..n - 1], &mut reading)?;
            }
            if !alive {
                return Ok(Done { finish: Finish::Gone, n: c });
            }
        }
        self.e.save()?;
        if self.spec && let Engine::Qwen4(e, _) = &mut self.e {
            // step does not write the MTP row of the token it runs: the draft block's row for the last prompt
            // token (it would read stale memory there, which can hang the GPU)
            e.draft_history(&ids[n - 1..])?;
        }
        let logits = self.e.prefill(&ids[n - 1..])?;
        let mut lookahead = (self.spec && g.sampling.temp <= 0.0 && matches!(self.e, Engine::Qwen4(..))).then(|| Lookahead::new(&ids));
        let mut seen = (self.spec && matches!(self.e, Engine::NemoChonk(..))).then(|| Repeats::new(&ids));
        (c.read, c.prompt_ms) = (n - from, t0.elapsed().as_secs_f64() * 1e3);
        if !out(Ev::Start { prompt: n, cached: from }) {
            return Ok(Done { finish: Finish::Gone, n: c });
        }

        let t1 = Instant::now();
        c.first = Some(t1);
        let s = g.sampling;
        let mut rng = initial_seed(s);
        let vocab = logits.len();
        let mut p = Parser::new(thinking, &g.stop, &g.tools, self.markup);
        let max = g.max_tokens.unwrap_or(usize::MAX);
        let mut next = vec![sample(&logits, &s, &mut rng)];
        let profile_decode = std::env::var_os("BANANA_PROFILE").is_some();
        let mut draft_time = std::time::Duration::ZERO;
        let mut verify_time = std::time::Duration::ZERO;
        let mut beat = Instant::now();
        let mut sent = 0; // of `next`
        let finish = 'run: loop {
            // a tool call is only sent once complete
            if beat.elapsed().as_millis() >= 250 {
                let time = t1.elapsed();
                c.gen_ms = time.as_secs_f64() * 1e3;
                if !out(Ev::Progress(Doing::Writing { context: n + c.generated, tokens: c.generated, time }, c)) {
                    break Finish::Gone;
                }
                beat = Instant::now();
            }
            for (i, &t) in next.iter().enumerate() {
                sent = i + 1;
                c.generated += 1;
                if self.eos.contains(&t) {
                    break 'run p.end(out).unwrap_or(Finish::Stop);
                }
                match p.push(&self.tok, t, out) {
                    Some(f) => break 'run f,
                    None if !p.alive() => break 'run Finish::Gone,
                    None => {}
                }
                if c.generated >= max || self.e.room() == 0 {
                    p.end(out);
                    break 'run Finish::Length;
                }
            }
            let x = *next.last().unwrap();
            if let Some(seen) = &mut seen {
                seen.extend(&next);
            }
            next = match (&mut self.e, &mut lookahead) {
                (engine, _) if !self.spec || engine.room() < 2 => {
                    vec![sample(engine.verify_view(&[x])?, &s, &mut rng)]
                }
                (Engine::Muse(..), _) => unreachable!("Muse generates in `Run`s"),
                (Engine::Qwen4(e, _), Some(lookup)) => {
                    let (next, drafted) = lookup.step(e, &next, max - c.generated + 1)?;
                    c.drafted += drafted;
                    c.accepted += next.len() - 1;
                    next
                }
                (e, _) => {
                    let start_draft = profile_decode.then(Instant::now);
                    let mut drafts: Vec<(u32, Distribution)> = Vec::new();
                    // (how sure it is of its token, whatever the sampling)
                    let guess = |scores: (Vec<f32>, Option<&[u32]>), rng: &mut u64| {
                        let all = scores.1.map(|ids| (scores.0.clone(), ids));
                        let proposal = Distribution::from_draft(scores, vocab, &s);
                        let d = proposal.draw(rng);
                        let at = all.and_then(|(l, ids)| Some((ids.iter().position(|&t| t == d)?, l)));
                        (d, proposal, at.map_or(0.0, |(i, l)| engine::nemochonk::sure(&l, i)))
                    };
                    const COPY: usize = engine::nemochonk::NT - 1;
                    let copy = seen.as_ref().map_or(Vec::new(), |s| s.copy(COPY));
                    if let Engine::NemoChonk(e, _) = e && copy.len() == COPY && e.max_ctx - e.tokens.len() > COPY {
                        // (in the middle of a long copy: surer than the drafter, and sooner)
                        e.skip_draft(&next)?;
                        drafts.extend(copy.into_iter().map(|d| (d, Distribution::only(d))));
                    } else {
                        let (d, proposal, sure) = guess(e.draft(&next)?, &mut rng);
                        drafts.push((d, proposal));
                        if let Some(scores) = e.draft_next(d, next.len(), sure)? {
                            let (d, proposal, then) = guess(scores, &mut rng);
                            if sure * then >= engine::nemochonk::SECOND[1] {
                                drafts.push((d, proposal));
                            }
                        }
                    }
                    if let Some(start) = start_draft { draft_time += start.elapsed(); }
                    let start_verify = profile_decode.then(Instant::now);
                    let tokens: Vec<u32> = [x].into_iter().chain(drafts.iter().map(|d| d.0)).collect();
                    let logits = e.verify_view(&tokens)?;
                    if let Some(start) = start_verify { verify_time += start.elapsed(); }
                    c.drafted += drafts.len();
                    let (mut new, mut taken) = (Vec::new(), 0);
                    for ((d, proposal), logits) in drafts.iter().zip(logits.chunks(vocab)) {
                        let target = Distribution::new(logits, &s);
                        let offered = proposal.probability(*d);
                        let wanted = target.probability(*d);
                        let draw = uniform(&mut rng);
                        if wanted >= offered || draw * offered < wanted {
                            new.push(*d);
                            taken += 1;
                        } else {
                            new.push(target.residual(proposal).draw(&mut rng));
                            break;
                        }
                    }
                    c.accepted += taken;
                    if taken == drafts.len() {
                        new.push(Distribution::new(&logits[taken * vocab..], &s).draw(&mut rng));
                    } else {
                        e.rewind(drafts.len() - taken);
                    }
                    new
                }
            };
        };
        // (the engine keeps only what was sent, so that the next turn finds it: all but the last of `next` have run)
        if let Engine::NemoChonk(e, _) = &mut self.e && sent + 1 < next.len() {
            e.rewind(next.len() - 1 - sent);
        }
        if profile_decode {
            let (kernels, hits) = match &self.e {
                Engine::Qwen4(e, _) => (e.profile(false)?, e.cache_hit_rate()),
                Engine::NemoChonk(e, _) => (e.profile()?, e.cache_hit_rate()),
                Engine::Muse(..) => (Vec::new(), 0.0), // preserve the profile log format
            };
            eprintln!("  decode profile: {}/{} drafts accepted, expert cache {:.1}% hits, draft {:.2} ms and verify {:.2} ms per round, final verify GPU ms {:?}",
                c.accepted, c.drafted, 100.0 * hits, draft_time.as_secs_f64() * 1000.0 / c.drafted.max(1) as f64,
                verify_time.as_secs_f64() * 1000.0 / c.drafted.max(1) as f64, &kernels);
        }
        c.gen_ms = t1.elapsed().as_secs_f64() * 1e3;
        Ok(Done { finish, n: c })
    }
}
