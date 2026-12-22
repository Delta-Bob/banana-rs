//! One model behind the server: prompt building (chat template, images), the prompt cache, sampling with MTP
//! drafts, and parsing the output into reasoning, text and tool calls.

use std::io::IsTerminal;
use std::time::Instant;

use anyhow::{Result, anyhow, bail, ensure};
use serde_json::{Value, json};

use crate::speculate::Lookahead;

const THINK: u32 = 248068;
const THINK_END: u32 = 248069;
const TOOL: u32 = 248058;
const TOOL_END: u32 = 248059;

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
/// candidates kept for sampling when top_k is 0 (llama.cpp keeps all; the rest have no mass that matters)
const MAX_CANDIDATES: usize = 1000;

#[derive(Clone, Copy)]
pub struct Sampling {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: Option<u64>,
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

enum Vision {
    Qwen4(engine::qwen4::vision::Vision),
    Muse(engine::muse::vision::Vision),
}

impl Vision {
    fn load(arch: Arch, path: &std::path::Path) -> Result<Self> {
        Ok(match arch {
            Arch::Qwen4 => Vision::Qwen4(engine::qwen4::vision::Vision::load(path)?),
            Arch::Muse => Vision::Muse(engine::muse::vision::Vision::load(path)?),
        })
    }
}

enum Engine {
    Qwen4(engine::qwen4::Engine),
    Muse(engine::muse::Engine),
}

impl Engine {
    fn qwen4_mut(&mut self) -> &mut engine::qwen4::Engine {
        match self {
            Engine::Qwen4(e) => e,
            Engine::Muse(_) => unreachable!("Qwen4-only engine path"),
        }
    }
    fn tokens(&self) -> &[u32] {
        match self { Engine::Qwen4(e) => e.tokens(), Engine::Muse(e) => e.tokens() }
    }
    fn reset(&mut self) -> Result<()> {
        match self { Engine::Qwen4(e) => e.reset(), Engine::Muse(e) => e.reset() }
    }
    fn save(&mut self) -> Result<()> {
        match self { Engine::Qwen4(e) => e.save(), Engine::Muse(e) => e.save() }
    }
    fn saved(&self) -> Option<usize> {
        match self { Engine::Qwen4(e) => e.saved(), Engine::Muse(e) => e.saved() }
    }
    fn restore(&mut self) -> Result<()> {
        match self { Engine::Qwen4(e) => e.restore(), Engine::Muse(e) => e.restore() }
    }
    fn room(&self) -> usize {
        match self { Engine::Qwen4(e) => e.room(), Engine::Muse(e) => e.room() }
    }
    fn rewind(&mut self, n: usize) {
        match self { Engine::Qwen4(e) => e.rewind(n), Engine::Muse(e) => e.rewind(n) }
    }
    fn can_draft(&self) -> bool {
        match self { Engine::Qwen4(e) => e.has_mtp(), Engine::Muse(e) => e.has_drafter() }
    }
    fn profile(&self, prefill: bool) -> Result<Vec<(String, f64, usize)>> {
        match self { Engine::Qwen4(e) => e.profile(prefill), Engine::Muse(e) => e.profile(prefill) }
    }
    fn cache_hit_rate(&self) -> f64 {
        match self { Engine::Qwen4(e) => e.cache_hit_rate(), Engine::Muse(e) => e.cache_hit_rate() }
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        match self { Engine::Qwen4(e) => e.prefill(tokens), Engine::Muse(e) => e.prefill(tokens) }
    }
    /// `progress` returns false to stop (Muse only).
    fn prefill_with(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize) -> bool) -> Result<Vec<f32>> {
        match self { Engine::Qwen4(e) => e.prefill_with(tokens, &mut |n| { progress(n); }), Engine::Muse(e) => e.prefill_with(tokens, progress) }
    }
    fn verify_view(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        match self { Engine::Qwen4(e) => e.verify_view(tokens), Engine::Muse(e) => e.verify_view(tokens) }
    }
    fn draft(&mut self, tokens: &[u32]) -> Result<u32> {
        self.qwen4_mut().draft(tokens)
    }
    fn draft_history(&mut self, tokens: &[u32]) -> Result<()> {
        self.qwen4_mut().draft_history(tokens)
    }
    fn add_image(&mut self, key: u64, start: usize, nx: usize, ny: usize, emb: Vec<f32>) -> Result<()> {
        match self { Engine::Qwen4(e) => e.add_image(start, nx, ny, emb), Engine::Muse(e) => e.add_image(key, start, nx, ny, emb) }
    }
    fn encode_image(&mut self, v: &Vision, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize, Vec<f32>)> {
        match (self, v) {
            (Engine::Qwen4(e), Vision::Qwen4(v)) => e.encode_image(v, rgb, w, h),
            (Engine::Muse(e), Vision::Muse(v)) => e.encode_image(v, rgb, w, h),
            _ => bail!("vision encoder does not match the text model"),
        }
    }
    fn chunk(&self) -> usize {
        match self { Engine::Qwen4(e) => e.chunk, Engine::Muse(e) => e.chunk }
    }
    fn reset_sequence(&mut self, sequence: usize) -> Result<()> {
        match self { Engine::Qwen4(e) => e.reset_sequence(sequence), Engine::Muse(e) => e.reset_sequence(sequence) }
    }
    fn sequence_history(&self, sequence: usize) -> &[u32] {
        match self { Engine::Qwen4(e) => e.sequence_history(sequence), Engine::Muse(e) => e.sequence_history(sequence) }
    }
    fn saved_sequence(&self, sequence: usize) -> Option<usize> {
        match self { Engine::Qwen4(e) => e.saved_sequence(sequence), Engine::Muse(e) => e.saved_sequence(sequence) }
    }
    fn restore_sequence(&mut self, sequence: usize) -> Result<usize> {
        match self { Engine::Qwen4(e) => e.restore_sequence(sequence), Engine::Muse(e) => e.restore_sequence(sequence) }
    }
    fn save_sequence(&mut self, sequence: usize) -> Result<()> {
        match self { Engine::Qwen4(e) => e.save_sequence(sequence), Engine::Muse(e) => e.save_sequence(sequence) }
    }
    fn fork_sequence(&mut self, source: usize, target: usize) -> Result<usize> {
        match self { Engine::Qwen4(e) => e.fork_sequence(source, target), Engine::Muse(e) => e.fork_sequence(source, target) }
    }
    fn add_sequence_image(&mut self, sequence: usize, start: usize, nx: usize, ny: usize, emb: Vec<f32>) -> Result<()> {
        match self { Engine::Qwen4(e) => e.add_sequence_image(sequence, start, nx, ny, emb), Engine::Muse(e) => e.add_sequence_image(sequence, start, nx, ny, emb) }
    }
    fn release_serving_scratch(&mut self) -> Result<()> {
        match self { Engine::Qwen4(e) => e.release_serving_scratch(), Engine::Muse(e) => e.release_serving_scratch() }
    }
    fn prefill_serving(&mut self, sequence: usize, tokens: &[u32], next: &[u32]) -> Result<()> {
        match self { Engine::Qwen4(e) => e.prefill_serving(sequence, tokens, next), Engine::Muse(e) => e.prefill_serving(sequence, tokens, next) }
    }
    fn step_active(&mut self, tokens: &[(usize, u32)]) -> Result<Vec<Vec<f32>>> {
        match self { Engine::Qwen4(e) => e.step_active(tokens), Engine::Muse(e) => e.step_active(tokens) }
    }
}

pub struct Model {
    pub name: String,
    pub ctx: usize,
    e: Engine,
    vision: Option<Vision>,
    tok: text::Tokenizer,
    tpl: text::ChatTemplate,
    arch: Arch,
    muse: Option<MuseTokens>,
    eos: Vec<u32>,
    pad: u32,
    image_start: Option<u32>,
    image_end: Option<u32>,
    bos: String,
    pub sampling: Sampling,
    pub spec: bool,
    /// The days conversations started on, the latest last: Muse's prompt begins with the date, and a conversation that
    /// runs past midnight must keep its own to stay cached.
    dates: Vec<String>,
    /// (first slot, content hash) of the images in the engine (Qwen4; Muse's engine keeps them)
    imgs: Vec<(usize, u64)>,
    batch_images: Vec<Vec<(usize, u64)>>,
}

/// An image ready for the encoder: RGB at its target size.
struct Img {
    key: u64,
    rgb: Vec<u8>,
    w: usize,
    h: usize,
}

fn image_key(bytes: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hs = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hs);
    hs.finish()
}

fn load_img(b: &[u8], arch: Arch) -> Result<Img> {
    let img = image::load_from_memory(b)?.to_rgb8();
    let (w, h) = arch.target_size(img.width() as usize, img.height() as usize);
    let img = if (img.width() as usize, img.height() as usize) == (w, h) {
        img
    } else {
        let filter = match arch {
            Arch::Qwen4 => image::imageops::FilterType::CatmullRom,
            Arch::Muse => image::imageops::FilterType::Lanczos3,
        };
        image::imageops::resize(&img, w as u32, h as u32, filter)
    };
    Ok(Img { key: image_key(b), rgb: img.into_raw(), w, h })
}

impl Arch {
    fn target_size(self, w: usize, h: usize) -> (usize, usize) {
        match self {
            Arch::Qwen4 => engine::qwen4::vision::target_size(w, h),
            Arch::Muse => engine::muse::vision::target_size(w, h),
        }
    }
    /// Pixels per merged visual token side.
    fn cell(self) -> usize {
        match self {
            Arch::Qwen4 => 32,
            Arch::Muse => engine::muse::vision::CELL,
        }
    }
}

/// Maps API reasoning-effort names to the value the model's chat template accepts.
fn effort_name(arch: Arch, e: &str) -> Option<String> {
    let e = match e {
        "none" | "off" | "disabled" => "off",
        "minimal" | "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" | "max" => "xhigh",
        _ => return None,
    };
    // Qwen4's template only accepts off / low / high / xhigh; Muse also accepts medium.
    Some(if e == "medium" && arch == Arch::Qwen4 { "high" } else { e }.into())
}

impl Model {
    /// `draft`: Qwen4: a GGUF whose MTP block drafts instead of the model's own (see `Engine::load_drafting`);
    /// Muse: its DFlash-2 drafter
    pub fn load(path: &std::path::Path, mmproj: Option<&std::path::Path>, draft: Option<&std::path::Path>, ctx: usize, parallel: usize, kv: &str, spec: bool) -> Result<Self> {
        let g = model::gguf::Gguf::open(path)?;
        let arch = match g.str("general.architecture")? {
            "muse-glimmer" => Arch::Muse,
            "qwen4exp" => Arch::Qwen4,
            other => bail!("unsupported model architecture {other}"),
        };
        ensure!(arch != Arch::Muse || parallel == 1, "Muse Glimmer currently supports only one slot (--parallel 1)");
        let tok = text::Tokenizer::from_gguf(&g)?;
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
        let (pad, image_start, image_end, muse_ids) = match arch {
            Arch::Muse => {
                let patch = tok.special("<|patch|>").ok_or_else(|| anyhow!("Muse tokenizer has no <|patch|> token"))?;
                let image_start = tok.special("<|image_start|>").ok_or_else(|| anyhow!("Muse tokenizer has no <|image_start|> token"))?;
                let image_end = tok.special("<|image_end|>").ok_or_else(|| anyhow!("Muse tokenizer has no <|image_end|> token"))?;
                let sp = |s: &str| tok.special(s).ok_or_else(|| anyhow!("Muse tokenizer has no {s} token"));
                let ids = MuseTokens { eom: sp("<|eom|>")?, eot: sp("<|eot|>")?, start: sp("<|start|>")?, message: sp("<|message|>")? };
                (patch, Some(image_start), Some(image_end), Some(ids))
            }
            Arch::Qwen4 => {
                let pad = g.u64("qwen4exp.ple.image_token_id").unwrap_or(248056) as u32;
                (pad, None, None, None)
            }
        };
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("model").trim_end_matches(".gguf");
        let name = name.split("-00001-of-").next().unwrap_or(name).to_string();
        let vision = mmproj.map(|p| Vision::load(arch, p)).transpose()?;
        let e = match arch {
            Arch::Muse => Engine::Muse(engine::muse::Engine::load_with(path, ctx, draft.filter(|_| spec), kv)?),
            Arch::Qwen4 if parallel == 1 => {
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
                Engine::Qwen4(e)
            }
            Arch::Qwen4 => Engine::Qwen4(engine::qwen4::Engine::load_batch_with(path, ctx, parallel, kv)?),
        };
        let spec = spec && e.can_draft();
        Ok(Self { name, ctx, e, vision, tok, tpl, arch, muse: muse_ids, eos, pad, image_start, image_end, bos, sampling, spec, dates: Vec::new(), imgs: Vec::new(), batch_images: vec![Vec::new(); parallel] })
    }

    /// Maps API reasoning-effort names to the value the model's chat template accepts.
    pub(crate) fn effort_name(&self, e: &str) -> Option<String> {
        effort_name(self.arch, e)
    }

    /// The prompt text, and whether it leaves the model thinking.
    fn render(&self, g: &Gen, date: Option<&str>) -> Result<(String, bool)> {
        let mut ctx = json!({"messages": g.messages, "add_generation_prompt": true});
        if let Some(d) = date {
            ctx["current_date"] = d.into();
        }
        if !self.bos.is_empty() {
            ctx["bos_token"] = self.bos.as_str().into();
        }
        if let Some(effort) = &g.effort {
            // Muse's template only accepts low/medium/high/xhigh; "off" is approximated by the lightest level.
            let effort = match (self.arch, effort.as_str()) {
                (Arch::Muse, "off") => "low",
                _ => effort.as_str(),
            };
            ctx["reasoning_effort"] = effort.into();
        }
        if !g.tools.is_empty() {
            ctx["tools"] = Value::from(g.tools.clone());
        }
        let text = self.tpl.render(ctx)?;
        let thinking = match self.arch {
            Arch::Qwen4 => text.ends_with("<think>"),
            Arch::Muse => true,
        };
        Ok((text, thinking))
    }

    /// Size only (for token counts): (nx, ny) merged tokens.
    fn img_grid(&self, b: &[u8]) -> Result<(usize, usize)> {
        let (w, h) = image::ImageReader::new(std::io::Cursor::new(b)).with_guessed_format()?.into_dimensions()?;
        let (w, h) = self.arch.target_size(w as usize, h as usize);
        let c = self.arch.cell();
        Ok((w / c, h / c))
    }

    /// Expands image placeholder tokens in a raw tokenized prompt to the model's per-image token sequence.
    fn expand(&self, raw: &[u32], sizes: &[(usize, usize)]) -> Result<(Vec<u32>, Vec<(usize, usize, usize, usize)>)> {
        let mut ids = Vec::with_capacity(raw.len());
        let mut placed = Vec::new(); // (first embedding slot, image index, nx, ny)
        for &t in raw {
            if t != self.pad {
                ids.push(t);
                continue;
            }
            let k = placed.len();
            let &(nx, ny) = sizes.get(k).ok_or_else(|| anyhow!("more image placeholders than images"))?;
            if let (Some(start_tok), Some(end_tok)) = (self.image_start, self.image_end) {
                ids.push(start_tok);
                placed.push((ids.len(), k, nx, ny));
                ids.extend(std::iter::repeat_n(self.pad, nx * ny));
                ids.push(end_tok);
            } else {
                placed.push((ids.len(), k, nx, ny));
                ids.extend(std::iter::repeat_n(self.pad, nx * ny));
            }
        }
        ensure!(placed.len() == sizes.len(), "{} images but {} placeholders", sizes.len(), placed.len());
        Ok((ids, placed))
    }

    /// The prompt's token count (images by their size alone).
    pub fn count(&self, g: &Gen) -> Result<usize> {
        let sizes = g.images.iter().map(|b| self.img_grid(b)).collect::<Result<Vec<_>>>()?;
        let (text, _) = self.render(g, None)?;
        let raw = self.tok.encode(&text, true);
        Ok(self.expand(&raw, &sizes)?.0.len())
    }

    fn prompt(&self, g: &Gen, sizes: &[(usize, usize)], date: Option<&str>) -> Result<(Vec<u32>, Vec<(usize, usize, usize, usize)>, bool)> {
        let (text, thinking) = self.render(g, date)?;
        let raw = self.tok.encode(&text, true);
        let (ids, placed) = self.expand(&raw, sizes)?;
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(ids.len() < self.ctx, "{TOO_LONG}: {} tokens exceeds the available context size ({} tokens)", ids.len(), self.ctx);
        ensure!(self.vision.is_some() || sizes.is_empty(), "no vision encoder (mmproj) loaded");
        Ok((ids, placed, thinking))
    }

    /// Runs a request; `out` gets the events and returns false to stop (the client is gone).
    pub fn generate(&mut self, g: &Gen, out: &mut dyn FnMut(Ev) -> bool) -> Result<Done> {
        let t0 = Instant::now();
        let imgs = g.images.iter().map(|b| load_img(b, self.arch)).collect::<Result<Vec<_>>>()?;
        let sizes: Vec<_> = imgs.iter().map(|img| (img.w / self.arch.cell(), img.h / self.arch.cell())).collect();
        let (ids, placed, thinking, from) = if let Engine::Muse(_) = &self.e {
            let today = text::strftime_now("%Y-%m-%d");
            if self.dates.last() != Some(&today) {
                self.dates.push(today);
                self.dates.drain(..self.dates.len().saturating_sub(3));
            }
            let mut best = None;
            for d in self.dates.iter().rev() {
                let (ids, placed, thinking) = self.prompt(g, &sizes, Some(d))?;
                let keys: Vec<_> = placed.iter().map(|p| (p.0, imgs[p.1].key)).collect();
                let Engine::Muse(e) = &self.e else { unreachable!() };
                let n = e.reusable(&ids, &keys);
                if best.as_ref().is_none_or(|b: &(usize, _, _, _, _)| n > b.0) {
                    best = Some((n, ids, placed, thinking, keys));
                }
            }
            let (_, ids, placed, thinking, keys) = best.unwrap();
            let Engine::Muse(e) = &mut self.e else { unreachable!() };
            let from = e.resume(&ids, &keys)?;
            (ids, placed, thinking, from)
        } else {
            let (ids, placed, thinking) = self.prompt(g, &sizes, None)?;
            // prompt cache: continue the engine's tokens, or restore the snapshot taken one token before the last
            // prompt's end, or start over; images in the reused part must be the same
            let have = self.e.tokens();
            let mut common = have.iter().zip(&ids).take_while(|(a, b)| a == b).count();
            for &(s, key) in &self.imgs {
                if s < common && !placed.iter().any(|&(ps, k, _, _)| ps == s && imgs[k].key == key) {
                    common = common.min(s);
                }
            }
            let from = if common == have.len() && common < ids.len() {
                common
            } else if let Some(p) = self.e.saved().filter(|&p| p <= common && p < ids.len()) {
                self.e.restore()?;
                p
            } else {
                self.e.reset()?;
                0
            };
            (ids, placed, thinking, from)
        };
        self.imgs.retain(|&(s, _)| s < from);
        for &(s, k, nx, ny) in placed.iter().filter(|p| p.0 >= from) {
            let im = &imgs[k];
            let (enx, eny, emb) = self.e.encode_image(self.vision.as_ref().unwrap(), &im.rgb, im.w, im.h)?;
            ensure!((enx, eny) == (nx, ny), "image grid");
            self.e.add_image(im.key, s, nx, ny, emb)?;
            self.imgs.push((s, im.key));
        }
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
                if !alive && self.arch == Arch::Muse {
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
        if self.spec && self.arch == Arch::Qwen4 {
            // step does not write the MTP row of the token it runs: the draft block's row for the last prompt
            // token (it would read stale memory there, which can hang the GPU)
            self.e.draft_history(&ids[n - 1..])?;
        }
        let logits = self.e.prefill(&ids[n - 1..])?;
        let mut lookahead = (self.spec && self.arch == Arch::Qwen4 && g.sampling.temp <= 0.0).then(|| Lookahead::new(&ids));
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        if !out(Ev::Start { prompt: n, cached: from }) {
            return Ok(Done { finish: Finish::Stop, prompt: n, cached: from, generated: 0, prompt_ms, gen_ms: 0.0 });
        }

        let t1 = Instant::now();
        let s = g.sampling;
        let mut rng = initial_seed(s);
        let vocab = logits.len();
        let mut p = Parser::new(thinking, g.stop.clone(), g.tools.clone(), self.muse);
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
                    None if !p.alive => break 'run Finish::Stop,
                    None => {}
                }
                if generated >= max || self.e.room() == 0 {
                    p.end(out);
                    break 'run Finish::Length;
                }
            }
            let x = *next.last().unwrap();
            next = if let Some(lookup) = &mut lookahead {
                lookup.step(self.e.qwen4_mut(), &next, max - generated + 1)?
            } else if !self.spec || self.e.room() < 2 {
                let logits = self.e.verify_view(&[x])?;
                vec![sample(logits, &s, &mut rng)]
            } else if let Engine::Muse(e) = &mut self.e {
                let (next, offered) = block_step(e, x, max - generated, &s, &self.eos, &mut rng)?;
                proposals += offered;
                accepted += next.len() - 1;
                next
            } else {
                let start_draft = profile_decode.then(Instant::now);
                self.e.draft(&next)?;
                let proposal = Distribution::for_draft(self.e.qwen4_mut(), &s);
                let d = proposal.draw(&mut rng);
                if let Some(start) = start_draft { draft_time += start.elapsed(); }
                let start_verify = profile_decode.then(Instant::now);
                let logits = self.e.verify_view(&[x, d])?;
                if let Some(start) = start_verify { verify_time += start.elapsed(); }
                let target = Distribution::new(&logits[..vocab], &s, true);
                proposals += 1;
                let offered = proposal.probability(d);
                let wanted = target.probability(d);
                let draw = uniform(&mut rng);
                if wanted >= offered || draw * offered < wanted {
                    accepted += 1;
                    vec![d, Distribution::new(&logits[vocab..], &s, true).draw(&mut rng)]
                } else {
                    self.e.rewind(1);
                    vec![target.residual(&proposal).draw(&mut rng)]
                }
            };
        };
        if profile_decode {
            let kernels = self.e.profile(false)?;
            eprintln!("  decode profile: {accepted}/{proposals} sampled drafts accepted, expert cache {:.1}% hits, draft {:.2} ms and verify {:.2} ms per round, final verify GPU ms {:?}",
                100.0 * self.e.cache_hit_rate(), draft_time.as_secs_f64() * 1000.0 / proposals.max(1) as f64,
                verify_time.as_secs_f64() * 1000.0 / proposals.max(1) as f64, &kernels);
        }
        Ok(Done { finish, prompt: n, cached: from, generated, prompt_ms, gen_ms: t1.elapsed().as_secs_f64() * 1e3 })
    }

    pub fn admit(&mut self, g: Gen, free: &[usize]) -> Result<(usize, BatchGen)> {
        let started = Instant::now();
        let sizes = g.images.iter().map(|bytes| self.img_grid(bytes)).collect::<Result<Vec<_>>>()?;
        let keys: Vec<_> = g.images.iter().map(|bytes| image_key(bytes)).collect();
        let (ids, placed, thinking) = self.prompt(&g, &sizes, None)?;
        let reusable = |sequence: usize| {
            let have = self.e.sequence_history(sequence);
            let mut common = have.iter().zip(&ids).take_while(|(a, b)| a == b).count();
            for &(pos, key) in &self.batch_images[sequence] {
                if pos < common && !placed.iter().any(|&(start, image, _, _)| start == pos && keys[image] == key) {
                    common = pos;
                }
            }
            for &(pos, image, _, _) in &placed {
                if pos < common && !self.batch_images[sequence].contains(&(pos, keys[image])) {
                    common = pos;
                }
            }
            if common == have.len() && common < ids.len() {
                (common, false)
            } else if let Some(at) = self.e.saved_sequence(sequence).filter(|&at| at <= common && at < ids.len()) {
                (at, true)
            } else {
                (0, false)
            }
        };
        let (slot, (cached, restore)) = free.iter().map(|&slot| (slot, reusable(slot)))
            .max_by_key(|&(_, (cached, _))| cached).expect("admission needs a free slot");
        if restore {
            self.e.restore_sequence(slot)?;
            self.batch_images[slot].retain(|&(pos, _)| pos < cached);
        } else if cached == 0 {
            self.reset_batch_slot(slot)?;
        }
        let mut images: Vec<_> = placed.into_iter().zip(g.images).filter_map(|((pos, index, nx, ny), bytes)| {
            let key = keys[index];
            (pos >= cached && !self.batch_images[slot].contains(&(pos, key)))
                .then_some((pos, nx, ny, bytes))
        }).collect();
        images.reverse();
        Ok((slot, BatchGen {
            ids, images, text_only: sizes.is_empty(), cached, started, decoding: None, next: None, generated: 0,
            parser: Parser::new(thinking, g.stop, g.tools, self.muse),
            sampling: g.sampling, rng: initial_seed(g.sampling), max: g.max_tokens.unwrap_or(usize::MAX),
        }))
    }

    /// Process at most one prompt chunk so active requests can decode between chunks.
    pub fn prefill_batch_chunk(&mut self, slot: usize, g: &mut BatchGen, decoding: bool, limit: usize) -> Result<()> {
        let pos = self.e.sequence_history(slot).len();
        if let Some((start, nx, ny, bytes)) = g.images.last().filter(|entry| entry.0 == pos) {
            self.e.release_serving_scratch()?;
            let image = load_img(bytes, self.arch)?;
            let (enx, eny, emb) = self.e.encode_image(self.vision.as_ref().unwrap(), &image.rgb, image.w, image.h)?;
            ensure!((*nx, *ny) == (enx, eny), "image grid");
            self.e.add_sequence_image(slot, *start, *nx, *ny, emb)?;
            self.batch_images[slot].push((*start, image.key));
            g.images.pop();
            return Ok(());
        }
        let chunk = if decoding { self.e.chunk().min(256) } else { self.e.chunk() };
        let end = (pos + chunk).min(limit).min(g.ids.len() - 1).min(g.images.last().map_or(usize::MAX, |image| image.0));
        // While no client is decoding, use GPU prefill time to fault in the next PLE rows.
        let next = if decoding {
            &[]
        } else {
            &g.ids[end..(end + chunk).min(g.ids.len() - 1)]
        };
        self.e.prefill_serving(slot, &g.ids[pos..end], next)
    }

    pub fn prefix_len(&self, slot: usize) -> usize {
        self.e.sequence_history(slot).len()
    }

    pub fn shared_prompt(&self, target: usize, dst: &BatchGen, source: usize, src: &BatchGen) -> Option<usize> {
        if !dst.text_only || !src.text_only || src.decoding.is_some() {
            return None;
        }
        let at = dst.ids[..dst.ids.len() - 1].iter().zip(&src.ids[..src.ids.len() - 1])
            .take_while(|(a, b)| a == b).count();
        (at >= self.prefix_len(target) + self.e.chunk() && at >= self.prefix_len(source)).then_some(at)
    }

    pub fn fork_prompt(&mut self, source: usize, target: usize, dst: &mut BatchGen) -> Result<()> {
        dst.cached = self.e.fork_sequence(source, target)?;
        self.batch_images[target].clear();
        Ok(())
    }

    pub fn release_prefill_scratch(&mut self) -> Result<()> {
        self.e.release_serving_scratch()
    }

    pub fn save_prompt(&mut self, slot: usize, g: &BatchGen) -> Result<()> {
        if g.decoding.is_none() && self.e.sequence_history(slot).len() >= self.e.chunk() {
            self.e.save_sequence(slot)?;
        }
        Ok(())
    }

    pub fn reset_batch_slot(&mut self, slot: usize) -> Result<()> {
        self.e.reset_sequence(slot)?;
        self.batch_images[slot].clear();
        Ok(())
    }

    pub fn needs_prefill(&self, slot: usize, g: &BatchGen) -> bool {
        g.decoding.is_none() && (!g.images.is_empty() || self.e.sequence_history(slot).len() < g.ids.len() - 1)
    }

    pub fn decode_batch(&mut self, tokens: &[(usize, u32)]) -> Result<Vec<Vec<f32>>> {
        self.e.step_active(tokens)
    }

    pub fn accept_batch(&self, slot: usize, g: &mut BatchGen, token: u32, out: &mut dyn FnMut(Ev) -> bool) -> Option<Done> {
        let n = g.ids.len();
        if g.decoding.is_none() {
            g.decoding = Some(Instant::now());
            if !out(Ev::Start { prompt: n, cached: g.cached }) {
                return Some(g.done(Finish::Stop));
            }
        }
        g.generated += 1;
        let finish = if self.eos.contains(&token) {
            Some(g.parser.end(out).unwrap_or(Finish::Stop))
        } else if let Some(finish) = g.parser.push(&self.tok, token, out) {
            Some(finish)
        } else if !g.parser.alive {
            Some(Finish::Stop)
        } else if g.generated >= g.max || self.e.sequence_history(slot).len() >= self.ctx {
            g.parser.end(out);
            Some(Finish::Length)
        } else {
            g.next = Some(token);
            None
        };
        finish.map(|finish| g.done(finish))
    }

}

pub struct BatchGen {
    ids: Vec<u32>,
    images: Vec<(usize, usize, usize, Vec<u8>)>,
    text_only: bool,
    cached: usize,
    started: Instant,
    decoding: Option<Instant>,
    next: Option<u32>,
    generated: usize,
    parser: Parser,
    sampling: Sampling,
    rng: u64,
    max: usize,
}

impl BatchGen {
    pub fn token(&self) -> u32 {
        self.next.unwrap_or_else(|| *self.ids.last().unwrap())
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        sample_with_candidates(logits, &self.sampling, &mut self.rng, true)
    }

    fn done(&self, finish: Finish) -> Done {
        let decoding = self.decoding.expect("started decoding");
        Done {
            finish, prompt: self.ids.len(), cached: self.cached, generated: self.generated,
            prompt_ms: decoding.duration_since(self.started).as_secs_f64() * 1e3,
            gen_ms: decoding.elapsed().as_secs_f64() * 1e3,
        }
    }
}

/// A round of Muse's block drafts: runs `x` and up to 15 drafts, and returns the accepted ones with the token after
/// them, at most `limit` tokens in all, and how many drafts were offered.
fn block_step(e: &mut engine::muse::Engine, x: u32, limit: usize, s: &Sampling, eos: &[u32], rng: &mut u64) -> Result<(Vec<u32>, usize)> {
    // greedy: distributions of one token
    let s = &if s.temp <= 0.0 { Sampling { temp: 1.0, top_k: 1, ..*s } } else { *s };
    e.draft(x)?;
    let n = engine::muse::NT.min(e.room()).min(limit);
    let (mut run, mut proposals) = (vec![x], Vec::new());
    while run.len() < n {
        let (ids, scores) = e.draft_scores(proposals.len(), *run.last().unwrap());
        let q = Distribution::of_candidates(&ids, &scores, s);
        run.push(q.draw(rng));
        proposals.push(q);
    }
    e.verify(&run)?;
    let mut next = Vec::new();
    for (i, q) in proposals.iter().enumerate() {
        let target = Distribution::new(e.row(i), s, true);
        let d = run[i + 1];
        let (offered, wanted) = (q.probability(d), target.probability(d));
        let ok = wanted >= offered || uniform(rng) * offered < wanted;
        next.push(if ok { d } else { target.residual(q).draw(rng) });
        if !ok || eos.contains(&d) {
            e.rewind(n - 1 - i);
            return Ok((next, n - 1));
        }
    }
    next.push(Distribution::new(e.row(n - 1), s, true).draw(rng));
    Ok((next, n - 1))
}

fn initial_seed(sampling: Sampling) -> u64 {
    sampling.seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos() as u64)) | 1
}

/// llama.cpp's default chain for the samplers we take: top-k, top-p, min-p, then temperature.
fn sample(l: &[f32], s: &Sampling, rng: &mut u64) -> u32 {
    sample_with_candidates(l, s, rng, false)
}

fn select_candidates(logits: &[f32], k: usize) -> Vec<u32> {
    let mut indices: Vec<u32> = (0..logits.len() as u32).collect();
    let compare = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
    indices.select_nth_unstable_by(k - 1, compare);
    indices.truncate(k);
    indices.sort_by(compare);
    indices
}

// f32::total_cmp expressed as an unsigned integer key (including signed zeros and NaNs).
fn logit_rank(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 { !bits } else { bits ^ 0x8000_0000 }
}

type LogitHeap = std::collections::BinaryHeap<std::cmp::Reverse<(u32, u32)>>;

#[inline]
fn add_candidate(top: &mut LogitHeap, threshold: &mut u32, tied: &mut bool, value: u32, i: u32) {
    if value > *threshold {
        *top.peek_mut().unwrap() = std::cmp::Reverse((value, i));
        let next = top.peek().unwrap().0.0;
        *tied = next == *threshold;
        *threshold = next;
    } else if value == *threshold {
        *tied = true;
    }
}

/// SIMD only rejects lanes strictly below a snapshot of the threshold. The heap threshold can only
/// increase, so processing the selected lanes in vocabulary order gives the same ties and ordering.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn scan_candidates_avx2(logits: &[f32], k: usize, top: &mut LogitHeap, threshold: &mut u32, tied: &mut bool) {
    use std::arch::x86_64::*;
    let mut chunks = logits[k..].chunks_exact(8);
    for (j, chunk) in chunks.by_ref().enumerate() {
        // SAFETY: each chunk contains exactly 8 f32 values, and the load does not require alignment.
        let x = unsafe { _mm256_loadu_ps(chunk.as_ptr()) };
        let b = _mm256_castps_si256(x);
        let sign = _mm256_srli_epi32::<1>(_mm256_srai_epi32::<31>(b));
        let rank = _mm256_xor_si256(b, sign); // signed form of logit_rank
        let th = _mm256_set1_epi32((*threshold ^ 0x8000_0000) as i32);
        let lt = _mm256_cmpgt_epi32(th, rank);
        let mut in_range = !_mm256_movemask_ps(_mm256_castsi256_ps(lt)) as u32 & 0xff;
        while in_range != 0 {
            let bit = in_range.trailing_zeros() as usize;
            in_range &= in_range - 1;
            add_candidate(top, threshold, tied, logit_rank(chunk[bit]), (k + 8 * j + bit) as u32);
        }
    }
    let remainder = chunks.remainder();
    for (i, &value) in remainder.iter().enumerate() {
        add_candidate(top, threshold, tied, logit_rank(value), (logits.len() - remainder.len() + i) as u32);
    }
}

/// The usual small top-k can reject most of the vocabulary against one retained threshold.
/// Return None whenever ties could affect a seeded sample.
fn distinct_heap_candidates(logits: &[f32], k: usize) -> Option<Vec<u32>> {
    use std::cmp::Reverse;
    let mut top = LogitHeap::from(logits[..k].iter().enumerate()
        .map(|(i, &value)| Reverse((logit_rank(value), i as u32))).collect::<Vec<_>>());
    let mut threshold = top.peek().unwrap().0.0;
    let mut tied = false;
    #[cfg(target_arch = "x86_64")]
    let vectorized = if logits.len() >= 4096 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature check above guards the AVX2 implementation.
        unsafe { scan_candidates_avx2(logits, k, &mut top, &mut threshold, &mut tied) };
        true
    } else { false };
    #[cfg(not(target_arch = "x86_64"))]
    let vectorized = false;
    if !vectorized {
        for (i, &value) in logits.iter().enumerate().skip(k) {
            add_candidate(&mut top, &mut threshold, &mut tied, logit_rank(value), i as u32);
        }
    }
    let ranked = top.into_sorted_vec();
    if tied || ranked.windows(2).any(|p| p[0].0.0 == p[1].0.0) {
        None
    } else {
        Some(ranked.into_iter().map(|Reverse((_, i))| i).collect())
    }
}

fn heap_candidates(logits: &[f32], k: usize) -> Vec<u32> {
    distinct_heap_candidates(logits, k).unwrap_or_else(|| select_candidates(logits, k))
}

fn sample_with_candidates(l: &[f32], s: &Sampling, rng: &mut u64, batched: bool) -> u32 {
    if s.temp <= 0.0 {
        return l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    }
    Distribution::new(l, s, batched).draw(rng)
}

struct Distribution {
    tokens: Vec<u32>,
    weights: Vec<f32>,
    total: f32,
}

impl Distribution {
    fn new(l: &[f32], s: &Sampling, batched: bool) -> Self {
        let k = if s.top_k == 0 { MAX_CANDIDATES } else { s.top_k.min(MAX_CANDIDATES) }.min(l.len());
        let ix = if batched && k <= 64 && l.len() >= 4096 { heap_candidates(l, k) } else { select_candidates(l, k) };
        Self::from_ranked(l, s, &ix, |i| i)
    }

    fn for_draft(e: &engine::qwen4::Engine, s: &Sampling) -> Self {
        let (scores, tokens) = e.draft_scores();
        let Some(tokens) = tokens else { return Self::new(&scores, s, true) };
        Self::with_draft_ids(&scores, tokens, e.vocab, s)
    }

    /// From the scores of a few candidates alone.
    fn of_candidates(ids: &[u32], scores: &[f32], s: &Sampling) -> Self {
        let mut ix: Vec<u32> = (0..ids.len() as u32).collect();
        ix.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
        ix.truncate(if s.top_k == 0 { ids.len() } else { s.top_k });
        Self::from_ranked(scores, s, &ix, |i| ids[i as usize])
    }

    fn with_draft_ids(scores: &[f32], tokens: &[u32], vocab: usize, s: &Sampling) -> Self {
        let k = s.top_k;
        // If there are ties or any omitted (-inf) entry could win, let the original selector see the
        // full vocabulary in its original order. This also handles other top-k settings unchanged.
        if (1..=64).contains(&k) && k <= scores.len()
            && let Some(ix) = distinct_heap_candidates(scores, k)
            && logit_rank(scores[ix[k - 1] as usize]) > logit_rank(f32::NEG_INFINITY)
        {
            return Self::from_ranked(scores, s, &ix, |i| tokens[i as usize]);
        }
        let mut dense = vec![f32::NEG_INFINITY; vocab];
        for (&token, &score) in tokens.iter().zip(scores) {
            dense[token as usize] = score;
        }
        Self::new(&dense, s, true)
    }

    fn from_ranked(l: &[f32], s: &Sampling, ix: &[u32], token: impl Fn(u32) -> u32) -> Self {
        let m = l[ix[0] as usize];
        let p: Vec<f32> = ix.iter().map(|&i| (l[i as usize] - m).exp()).collect();
        let z: f32 = p.iter().sum();
        let mut keep = ix.len();
        let mut cum = 0.0;
        for (i, q) in p.iter().enumerate() {
            cum += q / z;
            if cum >= s.top_p {
                keep = i + 1;
                break;
            }
        }
        keep = keep.min(p.iter().take_while(|&&q| q >= s.min_p * p[0]).count().max(1));
        let weights: Vec<f32> = ix[..keep].iter().map(|&i| ((l[i as usize] - m) / s.temp).exp()).collect();
        let total = weights.iter().sum();
        Self { tokens: ix[..keep].iter().copied().map(token).collect(), weights, total }
    }

    fn probability(&self, token: u32) -> f32 {
        self.tokens.iter().position(|&id| id == token)
            .map_or(0.0, |index| self.weights[index] / self.total)
    }

    // After rejection, the residual restores the target probability mass that neither
    // distribution could assign to an accepted proposal.
    fn residual(&self, proposal: &Self) -> Self {
        let weights: Vec<_> = self.tokens.iter().zip(&self.weights).map(|(&token, &weight)| {
            (weight / self.total - proposal.probability(token)).max(0.0)
        }).collect();
        let total = weights.iter().sum();
        Self { tokens: self.tokens.clone(), weights, total }
    }

    fn draw(&self, rng: &mut u64) -> u32 {
        let u = uniform(rng) * self.total;
        let mut cumulative = 0.0;
        for (&token, &weight) in self.tokens.iter().zip(&self.weights) {
            cumulative += weight;
            if u < cumulative {
                return token;
            }
        }
        *self.tokens.last().unwrap()
    }
}

fn uniform(rng: &mut u64) -> f32 {
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    (rng.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / (1u64 << 24) as f32
}

#[derive(PartialEq)]
enum Mode {
    Think,
    Text,
    Tool,
}

/// Token stream -> events: reasoning until `</think>`, then text, with `<tool_call>` blocks parsed whole. Stop
/// strings cut the text (held back by their length so a stop string is never sent).
struct Parser {
    mode: Mode,
    bytes: Vec<u8>,
    held: String,
    tool: String,
    /// whether the current think / text segment has had a non-whitespace character yet
    started: bool,
    tools_called: bool,
    stop: Vec<String>,
    tools: Vec<Value>,
    alive: bool,
    muse: Option<MuseParser>,
}

impl Parser {
    fn new(thinking: bool, stop: Vec<String>, tools: Vec<Value>, muse: Option<MuseTokens>) -> Self {
        let mode = if thinking { Mode::Think } else { Mode::Text };
        let muse = muse.map(|ids| MuseParser {
            ids,
            mode: MuseMode::Header { after_start: false },
            hdr: Vec::new(),
            bytes: Vec::new(),
            held: String::new(),
            tool: Vec::new(),
            tools_called: false,
            stop: stop.clone(),
            tools: tools.clone(),
        });
        Self { mode, bytes: Vec::new(), held: String::new(), tool: String::new(), started: false, tools_called: false, stop, tools, alive: true, muse }
    }

    fn push(&mut self, tok: &text::Tokenizer, t: u32, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        if self.muse.is_some() {
            return self.push_muse(tok, t, out);
        }
        match t {
            THINK_END if self.mode == Mode::Think => {
                self.flush(out);
                self.mode = Mode::Text;
                self.started = false;
            }
            TOOL if self.mode != Mode::Tool => {
                self.flush(out);
                self.mode = Mode::Tool;
                self.tool.clear();
            }
            TOOL_END if self.mode == Mode::Tool => {
                if let Some((name, args)) = parse_tool(&self.tool, &self.tools) {
                    self.tools_called = true;
                    self.alive &= out(Ev::Tool { name, args });
                }
                self.mode = Mode::Text;
            }
            THINK | THINK_END | TOOL | TOOL_END => {}
            _ if tok.is_special(t) => {}
            _ => {
                self.bytes.extend(tok.token_bytes(t));
                let n = match std::str::from_utf8(&self.bytes) {
                    Ok(s) => s.len(),
                    Err(e) if e.error_len().is_none() => e.valid_up_to(),
                    Err(_) => self.bytes.len(),
                };
                let s = String::from_utf8_lossy(&self.bytes[..n]).into_owned();
                self.bytes.drain(..n);
                return self.text(s, out);
            }
        }
        None
    }

    fn text(&mut self, s: String, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        if self.mode == Mode::Tool {
            self.tool += &s;
            return None;
        }
        let s = if self.started { s } else { s.trim_start().to_string() };
        if s.is_empty() {
            return None;
        }
        self.started = true;
        self.held += &s;
        if let Some((i, st)) = self.stop.iter().filter_map(|st| self.held.find(st.as_str()).map(|i| (i, st))).min_by_key(|x| x.0) {
            let st = st.clone();
            self.held.truncate(i);
            self.flush(out);
            return Some(Finish::StopSeq(st));
        }
        let keep = self.stop.iter().map(|s| s.len().saturating_sub(1)).max().unwrap_or(0);
        let mut cut = self.held.len().saturating_sub(keep);
        while !self.held.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut > 0 {
            let rest = self.held.split_off(cut);
            let s = std::mem::replace(&mut self.held, rest);
            self.emit(s, out);
        }
        None
    }

    fn emit(&mut self, s: String, out: &mut dyn FnMut(Ev) -> bool) {
        if s.is_empty() {
            return;
        }
        let ev = if self.mode == Mode::Think { Ev::Think(s) } else { Ev::Text(s) };
        self.alive &= out(ev);
    }

    fn flush(&mut self, out: &mut dyn FnMut(Ev) -> bool) {
        let s = std::mem::take(&mut self.held);
        let s = if self.mode == Mode::Think { s.trim_end().to_string() } else { s };
        self.emit(s, out);
    }

    /// End of output: flushes; Some(Tools) when tools were called.
    fn end(&mut self, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        if let Some(m) = &mut self.muse {
            m.end(&mut self.alive, out);
            return m.tools_called.then_some(Finish::Tools);
        }
        self.flush(out);
        self.tools_called.then_some(Finish::Tools)
    }

    fn push_muse(&mut self, tok: &text::Tokenizer, t: u32, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        let alive = &mut self.alive;
        self.muse.as_mut().unwrap().push(tok, t, alive, out)
    }
}

#[derive(PartialEq)]
enum MuseMode {
    Between,
    Header { after_start: bool },
    Think,
    Text,
    Tool(String),
}

/// Muse Glimmer message stream parser:
/// `<|start|>assistant to=self<|message|>...<|eom|>` (reasoning),
/// `to=commentary`/`to=user` (text), `to=<tool><|message|><atem:function_calls>...` (one call per message).
struct MuseParser {
    ids: MuseTokens,
    mode: MuseMode,
    hdr: Vec<u8>,
    bytes: Vec<u8>,
    held: String,
    tool: Vec<u8>,
    tools_called: bool,
    stop: Vec<String>,
    tools: Vec<Value>,
}

impl MuseParser {
    fn emit(&mut self, s: String, alive: &mut bool, out: &mut dyn FnMut(Ev) -> bool) {
        if s.is_empty() {
            return;
        }
        let ev = match self.mode {
            MuseMode::Think => Ev::Think(s),
            _ => Ev::Text(s),
        };
        *alive &= out(ev);
    }

    fn flush_content(&mut self, alive: &mut bool, out: &mut dyn FnMut(Ev) -> bool) {
        match self.mode {
            MuseMode::Think | MuseMode::Text => {
                let s = std::mem::take(&mut self.held);
                self.emit(s, alive, out);
            }
            MuseMode::Tool(_) => self.finish_tool(alive, out),
            MuseMode::Header { .. } | MuseMode::Between => {
                let raw = std::mem::take(&mut self.hdr);
                if !raw.is_empty() {
                    let s = String::from_utf8_lossy(&raw).trim_start().to_string();
                    self.mode = MuseMode::Text;
                    self.emit(s, alive, out);
                }
            }
        }
    }

    fn finish_tool(&mut self, alive: &mut bool, out: &mut dyn FnMut(Ev) -> bool) {
        let body = String::from_utf8_lossy(&self.tool).into_owned();
        self.tool.clear();
        let recipient = match &self.mode {
            MuseMode::Tool(n) => n.clone(),
            _ => String::new(),
        };
        if let Some((name, args)) = parse_atem(&body, &recipient, &self.tools) {
            self.tools_called = true;
            *alive &= out(Ev::Tool { name, args });
        } else if !body.trim().is_empty() {
            // Malformed tool markup: keep it as visible text rather than dropping it.
            self.emit(body, alive, out);
        }
    }

    fn push_content_text(&mut self, s: String, alive: &mut bool, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        if s.is_empty() {
            return None;
        }
        self.held += &s;
        if let Some((i, st)) = self.stop.iter().filter_map(|st| self.held.find(st.as_str()).map(|i| (i, st))).min_by_key(|x| x.0) {
            let st = st.clone();
            self.held.truncate(i);
            self.flush_content(alive, out);
            return Some(Finish::StopSeq(st));
        }
        let keep = self.stop.iter().map(|s| s.len().saturating_sub(1)).max().unwrap_or(0);
        let mut cut = self.held.len().saturating_sub(keep);
        while !self.held.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut > 0 {
            let rest = self.held.split_off(cut);
            let s = std::mem::replace(&mut self.held, rest);
            self.emit(s, alive, out);
        }
        None
    }

    fn push(&mut self, tok: &text::Tokenizer, t: u32, alive: &mut bool, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        let bytes = tok.token_bytes(t);
        let special = tok.is_special(t);
        self.push_raw(t, &bytes, special, alive, out)
    }

    /// Processes one token given its id, bytes and whether the tokenizer calls it special.
    fn push_raw(&mut self, t: u32, bytes: &[u8], special: bool, alive: &mut bool, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        let ids = self.ids;
        if t == ids.start {
            match self.mode {
                MuseMode::Between | MuseMode::Header { .. } => {
                    self.mode = MuseMode::Header { after_start: true };
                    self.hdr.clear();
                }
                MuseMode::Think | MuseMode::Text | MuseMode::Tool(_) => self.raw_content(bytes),
            }
            return self.drain_content_bytes(alive, out);
        }
        if t == ids.message {
            if matches!(self.mode, MuseMode::Header { .. } | MuseMode::Between) {
                let after_start = matches!(self.mode, MuseMode::Header { after_start: true });
                let raw = String::from_utf8_lossy(&self.hdr).into_owned();
                self.hdr.clear();
                if let Some(recipient) = parse_muse_header(&raw, after_start) {
                    self.bytes.clear();
                    self.held.clear();
                    self.tool.clear();
                    self.mode = match recipient.as_str() {
                        "self" => MuseMode::Think,
                        "user" | "commentary" => MuseMode::Text,
                        _ => MuseMode::Tool(recipient),
                    };
                } else {
                    self.mode = MuseMode::Text;
                    if !raw.is_empty() {
                        if let Some(f) = self.push_content_text(raw.trim_start().to_string(), alive, out) {
                            return Some(f);
                        }
                    }
                }
            } else {
                self.raw_content(bytes);
                return self.drain_content_bytes(alive, out);
            }
            return None;
        }
        if t == ids.eom || t == ids.eot {
            self.flush_content(alive, out);
            if t == ids.eot {
                return Some(Finish::Stop);
            }
            self.mode = MuseMode::Between;
            self.hdr.clear();
            self.bytes.clear();
            return None;
        }
        if special {
            return None;
        }
        match &mut self.mode {
            MuseMode::Between => {
                self.mode = MuseMode::Header { after_start: true };
                self.hdr.extend(bytes);
                None
            }
            MuseMode::Header { .. } => {
                self.hdr.extend(bytes);
                None
            }
            MuseMode::Tool(_) => {
                self.tool.extend(bytes);
                None
            }
            MuseMode::Think | MuseMode::Text => {
                self.bytes.extend(bytes);
                self.drain_content_bytes(alive, out)
            }
        }
    }

    fn raw_content(&mut self, bytes: &[u8]) {
        // A special token seen inside message content is literal content.
        match self.mode {
            MuseMode::Tool(_) => self.tool.extend_from_slice(bytes),
            _ => self.bytes.extend_from_slice(bytes),
        }
    }

    fn drain_content_bytes(&mut self, alive: &mut bool, out: &mut dyn FnMut(Ev) -> bool) -> Option<Finish> {
        if !matches!(self.mode, MuseMode::Think | MuseMode::Text) {
            return None;
        }
        let n = match std::str::from_utf8(&self.bytes) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.bytes.len(),
        };
        if n == 0 {
            return None;
        }
        let s = String::from_utf8_lossy(&self.bytes[..n]).into_owned();
        self.bytes.drain(..n);
        self.push_content_text(s, alive, out)
    }

    fn end(&mut self, alive: &mut bool, out: &mut dyn FnMut(Ev) -> bool) {
        self.drain_content_bytes(alive, out);
        self.flush_content(alive, out);
    }
}

fn parse_muse_header(raw: &str, after_start: bool) -> Option<String> {
    let s = raw.trim_start();
    let s = if after_start { s.strip_prefix("assistant")?.trim_start() } else { s };
    let rec = s.strip_prefix(" to=").or_else(|| s.strip_prefix("to="))?;
    let rec = rec.trim();
    (!rec.is_empty()).then(|| rec.to_string())
}

/// `<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...</function>` -> (NAME, {P: VALUE}); values are JSON
/// unless the tool's schema says the parameter is a string.
fn parse_tool(s: &str, tools: &[Value]) -> Option<(String, Value)> {
    let s = s.trim().strip_prefix("<function=")?;
    let (name, mut rest) = s.split_once('>')?;
    let name = name.trim().to_string();
    let schema = tools.iter().find(|t| t["function"]["name"] == name.as_str()).map(|t| &t["function"]["parameters"]["properties"]);
    let mut args = serde_json::Map::new();
    while let Some(i) = rest.find("<parameter=") {
        let (p, after) = rest[i + 11..].split_once('>')?;
        let end = after.find("</parameter>").unwrap_or(after.len());
        let v = after[..end].strip_prefix('\n').unwrap_or(&after[..end]);
        let v = v.strip_suffix('\n').unwrap_or(v);
        let is_str = schema.map(|s| &s[p.trim()]["type"]).is_some_and(|t| t == "string");
        let val = if is_str { Value::from(v) } else { serde_json::from_str(v).unwrap_or_else(|_| Value::from(v)) };
        args.insert(p.trim().to_string(), val);
        rest = &after[(end + 12).min(after.len())..];
    }
    Some((name, Value::Object(args)))
}

/// `<atem:function_calls><atem:invoke name="NAME"><atem:parameter name="P">VALUE</atem:parameter>...</atem:invoke></atem:function_calls>`
/// -> (NAME, {P: VALUE}); values are JSON unless the tool's schema says the parameter is a string.
fn parse_atem(s: &str, fallback: &str, tools: &[Value]) -> Option<(String, Value)> {
    let invoke = s.find("<atem:invoke")? + "<atem:invoke".len();
    let rest = &s[invoke..];
    let tag_end = rest.find('>')?;
    let head = &rest[..tag_end];
    let name = head.find("name=\"").and_then(|i| head[i + 6..].split_once('"')).map(|(n, _)| n.to_string())
        .filter(|n| !n.is_empty()).unwrap_or_else(|| fallback.to_string());
    if name.is_empty() {
        return None;
    }
    let schema = tools.iter().find(|t| t["function"]["name"] == name.as_str()).map(|t| &t["function"]["parameters"]["properties"]);
    let mut args = serde_json::Map::new();
    let mut rest = &rest[tag_end + 1..];
    while let Some(i) = rest.find("<atem:parameter") {
        let tag = &rest[i..];
        let open_end = tag.find('>')?;
        let open = &tag[..open_end];
        let pstart = open.find("name=\"")? + 6;
        let (pname, _) = open[pstart..].split_once('"')?;
        let after = &tag[open_end + 1..];
        let end = after.find("</atem:parameter>")?;
        let v = &after[..end];
        let is_str = schema.map(|s| &s[pname.trim()]["type"]).is_some_and(|t| t == "string");
        let val = if is_str { Value::from(v) } else { serde_json::from_str(v.trim()).unwrap_or_else(|_| Value::from(v)) };
        args.insert(pname.trim().to_string(), val);
        rest = &after[end + "</atem:parameter>".len()..];
    }
    Some((name, Value::Object(args)))
}


#[cfg(test)]
mod tests {
    use super::{Distribution, Ev, Finish, MuseTokens, Parser, heap_candidates, parse_atem, select_candidates};
    use serde_json::{Value, json};

    const IDS: MuseTokens = MuseTokens { eom: 10, eot: 11, start: 12, message: 13 };

    fn new_parser(tools: Vec<Value>) -> Parser {
        Parser::new(true, Vec::new(), tools, Some(IDS))
    }
    fn ev_detail(ev: Ev) -> (String, String) {
        match ev {
            Ev::Start { .. } | Ev::Wait => ("start".into(), String::new()),
            Ev::Think(s) => ("think".into(), s),
            Ev::Text(s) => ("text".into(), s),
            Ev::Tool { name, args } => ("tool".into(), format!("{name}:{args}")),
        }
    }
    fn run(p: &mut Parser, evs: &mut Vec<(String, String)>, parts: &[&str]) -> Option<Finish> {
        for part in parts {
            let tok = match *part { "S" => Some(IDS.start), "M" => Some(IDS.message), "E" => Some(IDS.eom), "T" => Some(IDS.eot), _ => None };
            let bytes = if tok.is_some() { &b""[..] } else { part.as_bytes() };
            let special = tok.is_some();
            let t = tok.unwrap_or(99);
            let mut alive = true;
            let f = p.muse.as_mut().unwrap().push_raw(t, bytes, special, &mut alive, &mut |ev| {
                evs.push(ev_detail(ev));
                true
            });
            if f.is_some() {
                return f;
            }
        }
        None
    }
    fn finish(p: &mut Parser, evs: &mut Vec<(String, String)>) -> Option<Finish> {
        p.end(&mut |ev| {
            evs.push(ev_detail(ev));
            true
        })
    }

    #[test]
    fn effort_names_follow_each_chat_template() {
        use super::{Arch, effort_name};
        for (arch, input, want) in [
            (Arch::Qwen4, "medium", Some("high")),
            (Arch::Qwen4, "minimal", Some("low")),
            (Arch::Qwen4, "max", Some("xhigh")),
            (Arch::Qwen4, "off", Some("off")),
            (Arch::Muse, "medium", Some("medium")),
            (Arch::Muse, "low", Some("low")),
            (Arch::Muse, "xhigh", Some("xhigh")),
            (Arch::Muse, "none", Some("off")),
            (Arch::Muse, "bogus", None),
        ] {
            assert_eq!(effort_name(arch, input).as_deref(), want, "{arch:?} {input}");
        }
    }

    #[test]
    fn muse_plain_answer_and_reasoning() {
        let mut p = new_parser(Vec::new());
        let mut evs = Vec::new();
        assert!(run(&mut p, &mut evs, &[" to=user", "M", "Hello, world!"]).is_none());
        let fin = finish(&mut p, &mut evs);
        assert_eq!(fin, None);
        assert_eq!(evs, vec![("text".into(), "Hello, world!".into())]);

        let mut p = new_parser(Vec::new());
        let mut evs = Vec::new();
        assert!(run(&mut p, &mut evs, &[" to=self", "M", "think", "E", "S", "assistant to=user", "M", "Hi!"]).is_none());
        finish(&mut p, &mut evs);
        assert_eq!(evs, vec![("think".into(), "think".into()), ("text".into(), "Hi!".into())]);

        let mut p = new_parser(Vec::new());
        let mut evs = Vec::new();
        run(&mut p, &mut evs, &[" to=commentary", "M", "working"]);
        finish(&mut p, &mut evs);
        assert_eq!(evs, vec![("text".into(), "working".into())]);
    }

    #[test]
    fn muse_tool_calls_and_parallel_and_inform_then_act() {
        let tools = vec![json!({"type": "function", "function": {"name": "special_function",
            "parameters": {"type": "object", "properties": {"arg1": {"type": "number"}}}}}),
            json!({"type": "function", "function": {"name": "special_function_with_opt",
            "parameters": {"type": "object", "properties": {"arg1": {"type": "string"}, "arg2": {"type": "number"}}}}})];
        let call = "<atem:function_calls>\n<atem:invoke name=\"special_function\">\n<atem:parameter name=\"arg1\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let mut p = new_parser(tools.clone());
        let mut evs = Vec::new();
        assert!(run(&mut p, &mut evs, &[" to=special_function", "M", call]).is_none());
        let fin = finish(&mut p, &mut evs);
        assert_eq!(evs, vec![("tool".into(), "special_function:{\"arg1\":1}".into())]);
        assert_eq!(fin, Some(Finish::Tools));

        let call2 = "<atem:function_calls>\n<atem:invoke name=\"special_function_with_opt\">\n<atem:parameter name=\"arg1\">x</atem:parameter>\n<atem:parameter name=\"arg2\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let mut p = new_parser(tools.clone());
        let mut evs = Vec::new();
        let parts = [" to=special_function", "M", call, "E", "S", "assistant to=special_function_with_opt", "M", call2];
        assert!(run(&mut p, &mut evs, &parts).is_none());
        let fin = finish(&mut p, &mut evs);
        assert_eq!(evs, vec![
            ("tool".into(), "special_function:{\"arg1\":1}".into()),
            ("tool".into(), "special_function_with_opt:{\"arg1\":\"x\",\"arg2\":2}".into()),
        ]);
        assert_eq!(fin, Some(Finish::Tools));

        let mut p = new_parser(tools);
        let mut evs = Vec::new();
        run(&mut p, &mut evs, &[" to=user", "M", "Hello!", "E", "S", "assistant to=special_function", "M", call]);
        let fin = finish(&mut p, &mut evs);
        assert_eq!(evs[0], ("text".into(), "Hello!".into()));
        assert_eq!(evs[1].0, "tool");
        assert_eq!(fin, Some(Finish::Tools));
    }

    #[test]
    fn muse_markup_in_content_stays_content() {
        let tools = vec![json!({"type": "function", "function": {"name": "special_function",
            "parameters": {"type": "object", "properties": {"arg1": {"type": "number"}}}}})];
        let call = "<atem:function_calls>\n<atem:invoke name=\"special_function\">\n<atem:parameter name=\"arg1\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let mut p = new_parser(tools.clone());
        let mut evs = Vec::new();
        run(&mut p, &mut evs, &[" to=user", "M", "You invoke it like this:\n", call]);
        let fin = finish(&mut p, &mut evs);
        assert!(evs.iter().all(|(k, _)| k == "text"));
        let text: String = evs.iter().map(|(_, v)| v.as_str()).collect();
        assert_eq!(text, format!("You invoke it like this:\n{call}"));
        assert_eq!(fin, None);

        let mut p = new_parser(tools);
        let mut evs = Vec::new();
        run(&mut p, &mut evs, &[" to=self", "M", &format!("I could use {call} here"), "E", "S", "assistant to=user", "M", "Hello!"]);
        finish(&mut p, &mut evs);
        let think: String = evs.iter().filter(|(k, _)| k == "think").map(|(_, v)| v.as_str()).collect();
        let text: String = evs.iter().filter(|(k, _)| k == "text").map(|(_, v)| v.as_str()).collect();
        assert_eq!(think, format!("I could use {call} here"));
        assert_eq!(text, "Hello!");
    }

    #[test]
    fn muse_commentary_then_tool_and_required_tool_and_eot() {
        let tools = vec![json!({"type": "function", "function": {"name": "special_function",
            "parameters": {"type": "object", "properties": {"arg1": {"type": "number"}}}}})];
        let call = "<atem:function_calls>\n<atem:invoke name=\"special_function\">\n<atem:parameter name=\"arg1\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

        // Commentary announces the work, then the tool call follows without <|eot|>
        let mut p = new_parser(tools.clone());
        let mut evs = Vec::new();
        let parts = [" to=commentary", "M", "Let me look that up.", "E", "S", "assistant to=special_function", "M", call];
        assert!(run(&mut p, &mut evs, &parts).is_none());
        let fin = finish(&mut p, &mut evs);
        assert_eq!(evs, vec![
            ("text".into(), "Let me look that up.".into()),
            ("tool".into(), "special_function:{\"arg1\":1}".into()),
        ]);
        assert_eq!(fin, Some(Finish::Tools));

        // Reasoning followed by a required tool call
        let mut p = new_parser(tools.clone());
        let mut evs = Vec::new();
        let parts = [" to=self", "M", "I'm\nthinking", "E", "S", "assistant to=special_function", "M", call];
        assert!(run(&mut p, &mut evs, &parts).is_none());
        let fin = finish(&mut p, &mut evs);
        assert_eq!(evs, vec![
            ("think".into(), "I'm\nthinking".into()),
            ("tool".into(), "special_function:{\"arg1\":1}".into()),
        ]);
        assert_eq!(fin, Some(Finish::Tools));

        // A final answer ends at <|eot|>; structured JSON stays content
        let mut p = new_parser(Vec::new());
        let mut evs = Vec::new();
        let parts = [" to=user", "M", "{\"amount\": 123.45, \"date\": \"2025-12-03\"}", "T"];
        let fin = run(&mut p, &mut evs, &parts);
        assert_eq!(fin, Some(Finish::Stop));
        let text: String = evs.iter().filter(|(k, _)| k == "text").map(|(_, v)| v.as_str()).collect();
        assert_eq!(text, "{\"amount\": 123.45, \"date\": \"2025-12-03\"}");
    }

    #[test]
    fn muse_malformed_tool_markup_is_visible_text() {
        let tools = vec![json!({"type": "function", "function": {"name": "fn",
            "parameters": {"type": "object", "properties": {}}}})];
        let mut p = new_parser(tools);
        let mut evs = Vec::new();
        run(&mut p, &mut evs, &[" to=fn", "M", "not a valid call", "E", "S", "assistant to=user", "M", "Hi!"]);
        let fin = finish(&mut p, &mut evs);
        assert_eq!(fin, None);
        assert_eq!(evs, vec![
            ("text".into(), "not a valid call".into()),
            ("text".into(), "Hi!".into()),
        ]);
    }

    #[test]
    fn muse_header_split_across_tokens_and_parse_atem_args() {
        let tools = vec![json!({"type": "function", "function": {"name": "fn",
            "parameters": {"type": "object", "properties": {"s": {"type": "string"}, "n": {"type": "number"}, "obj": {"type": "object"}}}}})];
        let body = "<atem:function_calls><atem:invoke name=\"fn\"><atem:parameter name=\"s\"> hi there </atem:parameter><atem:parameter name=\"n\"> 42 </atem:parameter><atem:parameter name=\"obj\">{\"a\":1}</atem:parameter></atem:invoke></atem:function_calls>";
        let (name, args) = parse_atem(body, "fn", &tools).unwrap();
        assert_eq!(name, "fn");
        assert_eq!(args, json!({"s": " hi there ", "n": 42, "obj": {"a": 1}}));
        let mut p = new_parser(tools);
        let mut evs = Vec::new();
        run(&mut p, &mut evs, &[" to=us", "er", "M", "ok"]);
        finish(&mut p, &mut evs);
        assert_eq!(evs, vec![("text".into(), "ok".into())]);
    }

    #[test]
    fn speculative_acceptance_and_residual_recover_target_mass() {
        let target = Distribution { tokens: vec![5, 9, 12], weights: vec![3.0, 3.0, 2.0], total: 8.0 };
        let proposal = Distribution { tokens: vec![5, 9, 21], weights: vec![2.0, 4.0, 2.0], total: 8.0 };
        let residual = target.residual(&proposal);
        for token in [5, 9, 12, 21] {
            let accepted = target.probability(token).min(proposal.probability(token));
            assert_eq!(accepted + residual.total * residual.probability(token), target.probability(token));
        }
    }

    #[test]
    fn vectorized_scan_keeps_original_total_order() {
        let mut rng = 1234567;
        for tail in 0..16 {
            let mut vals = (0..4096 + tail).map(|_| super::uniform(&mut rng) * 20.0 - 11.0).collect::<Vec<_>>();
            vals[3..9].copy_from_slice(&[f32::NAN, -f32::NAN, -0.0, 0.0, f32::NEG_INFINITY, f32::INFINITY]);
            for k in [1, 2, 7, 20, 63, 64] {
                assert_eq!(heap_candidates(&vals, k), select_candidates(&vals, k));
            }
            vals[4090..].fill(4.5);
            assert_eq!(heap_candidates(&vals, 20), select_candidates(&vals, 20));
        }
    }

    #[test]
    fn packed_draft_ids_preserve_choices_and_weights() {
        let tokens = [19, 42, 6, 15, 100, 63, 31, 10];
        for scores in [[1.0, 2.5, 9.0, 10., 3.5, 2.6, 2.2, 0.3],
                       [1.0, 1.0, 9.0, 10., 3.5, 2.6, 2.2, f32::NEG_INFINITY]] {
            let mut dense = vec![f32::NEG_INFINITY; 128];
            for (&token, &score) in tokens.iter().zip(&scores) { dense[token as usize] = score; }
            for top_k in 0..=9 {
                let s = super::Sampling { temp: 1.0, top_k, top_p: 0.95, min_p: 0.0, seed: None };
                let actual = Distribution::with_draft_ids(&scores, &tokens, dense.len(), &s);
                let expected = Distribution::new(&dense, &s, true);
                assert_eq!(actual.tokens, expected.tokens);
                assert_eq!(actual.weights, expected.weights);
                assert_eq!(actual.total, expected.total);
            }
        }
    }

    #[test]
    fn packed_draft_matches_dense_on_large_shuffled_vocabulary() {
        let vocab = 248320;
        let tokens: Vec<_> = (0..32768u32).map(|i| (i * 7919) % vocab as u32).collect();
        let mut rng = 0xbadc0ffee;
        let mut scores: Vec<_> = tokens.iter().map(|_| super::uniform(&mut rng) * 5.0 - 2.5).collect();
        for tied in [false, true] {
            if tied {
                scores[4095..4120].fill(7.0);
            }
            let mut dense = vec![f32::NEG_INFINITY; vocab];
            for (&token, &score) in tokens.iter().zip(&scores) {
                dense[token as usize] = score;
            }
            for top_k in [1, 20, 64, 65, 0] {
                let s = super::Sampling { temp: 0.8, top_k, top_p: 0.95, min_p: 0.01, seed: Some(19) };
                let actual = Distribution::with_draft_ids(&scores, &tokens, vocab, &s);
                let expected = Distribution::new(&dense, &s, true);
                assert_eq!(actual.tokens, expected.tokens);
                assert_eq!(actual.weights, expected.weights);
                assert_eq!(actual.total, expected.total);
                let (mut a, mut b) = (19, 19);
                for _ in 0..40 {
                    assert_eq!(actual.draw(&mut a), expected.draw(&mut b));
                }
            }
        }
    }

    #[test]
    fn batch_selection_keeps_seeded_order_even_with_ties() {
        let mixed = [f32::NEG_INFINITY, -2.0, -0.0, 0.0, 7.0, 3.0, 7.0, -1.0, 4.0, 5.0];
        for scores in [&mixed[..], &[0.0, -1.0, -2.0, 0.0, 9.0, -0.0][..]] {
            for k in 1..=scores.len() {
                assert_eq!(heap_candidates(scores, k), select_candidates(scores, k));
            }
        }
    }
}
