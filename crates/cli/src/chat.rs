//! One model behind the server: prompt building (chat template, images), the prompt cache, sampling with MTP
//! drafts, and parsing the output into reasoning, text and tool calls.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use serde_json::Value;

use crate::log::Doing;
use crate::video::{self, Video};

mod choose;
mod grammar;
mod mistral;
mod parser;
mod prompt;
mod runs;
mod sampling;
mod turns;

pub use choose::{Penalty, Prob};
pub use grammar::Calls;
pub use prompt::content_key;
pub use runs::Run;
pub use sampling::Sampling;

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
    pub penalty: Penalty,
    pub stop: Vec<String>,
    /// The JSON schema that the answer has to follow.
    pub format: Option<Value>,
    /// The tools that it has to call, and whether it may call several.
    pub calls: Calls,
    pub parallel: bool,
    /// Its text goes with the probabilities of its tokens, and of so many others for each.
    pub logprobs: Option<usize>,
    /// How many answers.
    pub n: usize,
}

impl Default for Gen {
    fn default() -> Self {
        Self {
            messages: Vec::new(), tools: Vec::new(), media: Vec::new(), effort: None, max_tokens: None, sampling: Sampling::default(), penalty: Penalty::default(),
            stop: Vec::new(), format: None, calls: Calls::Free, parallel: true, logprobs: None, n: 1,
        }
    }
}

/// How the error for a prompt over the context starts: harnesses know these words (and llama.cpp's after them), and compact.
pub const TOO_LONG: &str = "prompt is too long";

pub enum Ev {
    /// still working, with nothing to show yet (now and then)
    Wait,
    /// the same, and what it is at, in the middle of a long step
    Progress(Doing, Counts),
    /// the prompt is in: its token count, of which `cached` came from the prompt cache
    Start { prompt: usize, cached: usize },
    Think(String),
    Text(String, Vec<Prob>),
    Tool { name: String, args: Value },
}

/// A run: the request it is of, and which of its answers.
pub type Id = (usize, usize);

/// Who the runs of a round work for.
pub trait Clients {
    /// An event of the run with this id; false: its client is gone.
    fn event(&mut self, run: Id, ev: Ev) -> bool;
    /// Whether a request waits that the round does not know of.
    fn waiting(&mut self) -> bool;
}

#[derive(Debug, Clone, PartialEq)]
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
    /// `busy`: the sessions it must leave alone (Muse), `keep`: that it must leave any conversation whole (the others).
    fn resume(&mut self, ids: &[u32], images: &[(usize, u64)], busy: u32, keep: bool) -> Result<usize> {
        match self { Engine::Qwen4(e, _) => e.resume(ids, images, keep), Engine::Muse(e, _) => e.resume(ids, images, busy), Engine::NemoChonk(e, _) => e.resume(ids, images, keep) }
    }
    /// Whether conversations of these lengths can be kept in host memory (Muse has its pool instead).
    fn parks(&self, lens: impl Iterator<Item = usize>) -> bool {
        match self {
            Engine::Qwen4(e, _) => e.parks(lens),
            Engine::NemoChonk(e, _) => e.parks(lens),
            Engine::Muse(..) => true,
        }
    }
    fn vocab(&self) -> usize {
        match self { Engine::Qwen4(e, _) => e.vocab, Engine::NemoChonk(e, _) => e.vocab, Engine::Muse(..) => unreachable!("Muse's steps are its own") }
    }
    /// The most tokens of a copy that a step verifies.
    fn copies(&self) -> usize {
        match self { Engine::Qwen4(..) => engine::qwen4::NT - 1, Engine::NemoChonk(..) => engine::nemochonk::NT - 1, Engine::Muse(..) => 0 }
    }
    /// Instead of `draft`, when the drafts come from elsewhere.
    fn skip_draft(&mut self, next: &[u32]) -> Result<()> {
        match self { Engine::Qwen4(e, _) => e.draft_history(next), Engine::NemoChonk(e, _) => e.skip_draft(next), Engine::Muse(..) => Ok(()) }
    }
    /// Whether the conversation has the embeddings of the image at `start`.
    fn has_image(&self, start: usize) -> bool {
        match self { Engine::Qwen4(e, _) => e.has_image(start), Engine::Muse(e, _) => e.has_image(start), Engine::NemoChonk(e, _) => e.has_image(start) }
    }
    /// An image's embeddings, in the order of its slots.
    fn encode_image(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<f32>> {
        match self {
            Engine::Qwen4(e, Some(v)) => Ok(e.encode_image(v, rgb, w, h)?.2),
            Engine::Muse(e, Some(v)) => Ok(e.encode_image(v, rgb, w, h)?.2),
            Engine::NemoChonk(e, Some(v)) => e.encode_image(v, rgb, w, h),
            _ => bail!("no vision encoder (mmproj) loaded"),
        }
    }
    /// Those of some pairs of a video's frames, one after the other: up to `pairs_at_once`.
    fn encode_pairs(&mut self, pairs: &[[&[u8]; 2]], w: usize, h: usize) -> Result<Vec<f32>> {
        match self {
            Engine::Qwen4(e, Some(v)) => e.encode_pairs(v, pairs, w, h),
            Engine::Muse(e, Some(v)) => e.encode_pairs(v, pairs, w, h),
            _ => bail!("no vision encoder for videos loaded"),
        }
    }
    fn pairs_at_once(&self, w: usize, h: usize) -> usize {
        match self { Engine::Qwen4(..) => engine::qwen4::vision::Vision::pairs_at_once(w, h), Engine::Muse(..) => engine::muse::vision::Vision::pairs_at_once(w, h), Engine::NemoChonk(..) => 1 }
    }
    /// Puts an image, or a pair of frames, at its first slot of the conversation.
    fn add_image(&mut self, (start, key): (usize, u64), (nx, ny): (usize, usize), emb: Vec<f32>) -> Result<()> {
        match self {
            Engine::Qwen4(e, _) => e.add_image(key, start, nx, ny, emb),
            Engine::Muse(e, _) => e.add_image(key, start, nx, ny, emb),
            Engine::NemoChonk(e, _) => e.add_image(key, start, nx * ny, emb),
        }
    }
    fn save(&mut self) -> Result<()> {
        match self { Engine::Qwen4(e, _) => e.save(), Engine::Muse(e, _) => e.save(), Engine::NemoChonk(e, _) => e.save() }
    }
    /// `save`, in the middle of a prompt.
    fn mark(&mut self) -> Result<()> {
        match self { Engine::Qwen4(e, _) => e.mark(), e => e.save() }
    }
    fn room(&self) -> usize {
        match self { Engine::Qwen4(e, _) => e.room(), Engine::Muse(e, _) => e.room(), Engine::NemoChonk(e, _) => e.max_ctx - e.tokens.len() }
    }
    /// The MTP block's scores for the token after `next`.
    fn draft(&mut self, next: &[u32]) -> Result<(Vec<f32>, Option<&[u32]>)> {
        match self {
            Engine::Qwen4(e, _) => { e.draft(next)?; Ok(e.draft_scores()) }
            Engine::NemoChonk(e, _) => { let (scores, ids) = e.draft(next)?; Ok((scores.to_vec(), Some(ids))) }
            Engine::Muse(..) => unreachable!("Muse's steps are its own"),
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
        match self { Engine::Qwen4(e, _) => e.rewind(n), Engine::NemoChonk(e, _) => e.rewind(n), Engine::Muse(..) => unreachable!("Muse's steps are its own") }
    }
    fn can_draft(&self) -> bool {
        match self { Engine::Qwen4(e, _) => e.has_mtp(), Engine::Muse(e, _) => e.has_drafter(), Engine::NemoChonk(e, _) => e.has_mtp() }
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
    /// What ends the system prompt, which conversations often share, and what then follows if there is more of it.
    system_end: (Option<u32>, Vec<u32>),
    pad: u32,
    image_bounds: [Option<u32>; 2],
    video: Option<prompt::VideoTokens>,
    bos: String,
    pub sampling: Sampling,
    pub spec: bool,
    /// The days conversations started on, the latest last: Muse's prompt begins with the date, and a conversation that
    /// runs past midnight must keep its own to stay cached.
    dates: Vec<String>,
    grammars: grammar::Grammars,
    /// How many runs there can be at once, and whose turn it is, where they take turns.
    seats: usize,
    turn: turns::Turn,
}

impl Model {
    /// `draft`: the drafter of Muse (DFlash-2) or NemoChonk (MTP); Qwen4 has its own inside.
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
        // (Qwen4's template has the tools and the reasoning effort in one of their own)
        let (end, more) = match arch { Arch::Muse => ("<|eot|>", ""), Arch::Qwen4 => ("<|im_end|>", "\n<|im_start|>system"), Arch::NemoChonk => ("[/SYSTEM_PROMPT]", "") };
        let system_end = (tok.special(end), tok.encode(more, true));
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
                let video = prompt::VideoTokens { pad: sp("<|video|>")?, around: prompt::Around::Video { start: sp("<|vid_start|>")?, separator: sp("<|vid_frame_separator|>")?, end: sp("<|vid_end|>")? } };
                (patch, bounds, Some(video), Markup::Muse(ids))
            }
            Arch::Qwen4 => {
                let pad = g.u64("qwen4exp.ple.image_token_id").unwrap_or(248056) as u32;
                let sp = |s: &str| tok.special(s).ok_or_else(|| anyhow!("Qwen4 tokenizer has no {s} token"));
                let around = prompt::Around::Pair { start: sp("<|vision_start|>")?, end: sp("<|vision_end|>")? };
                (pad, [None; 2], Some(prompt::VideoTokens { pad: sp("<|video_pad|>")?, around }), Markup::Qwen4)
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
                let e = match engine::qwen4::Engine::load_with(path, ctx, spec, kv) {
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
        video::expect(match arch { Arch::Muse => Some(video::Kind::Muse), Arch::Qwen4 => Some(video::Kind::Qwen4), Arch::NemoChonk => None });
        Ok(Self { name, ctx, e, tok, tpl, markup, eos, system_end, pad, image_bounds, video, bos, sampling, spec, dates: Vec::new(), grammars: Default::default(), seats: sessions, turn: Default::default() })
    }
}
