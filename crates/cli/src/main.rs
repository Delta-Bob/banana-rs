//! `banana`: Inkling 2 Mini or Qwen4 on one RX 9070. For now only `run` (greedy).
//! A model path ending in `.gguf` selects Qwen4 (llama.cpp GGUF, first part of a split file); anything else is an
//! Inkling HF checkpoint directory.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "banana", about = "Inkling 2 Mini / Qwen4 inference engine")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate from one prompt.
    Run {
        /// The prompt (a user message, or raw text with --raw).
        #[arg(short, long, required_unless_present = "file")]
        prompt: Option<String>,
        /// Read the prompt from a file.
        #[arg(short, long, conflicts_with = "prompt")]
        file: Option<PathBuf>,
        /// Model: the Inkling HF checkpoint directory, or a Qwen4 .gguf file.
        #[arg(short, long, default_value = "models/Inkling-2-Mini")]
        model: PathBuf,
        /// Maximum tokens to generate.
        #[arg(short = 'n', long, default_value_t = 256)]
        n_predict: usize,
        /// Use the prompt as raw text instead of a chat message.
        #[arg(long)]
        raw: bool,
        /// Reasoning effort. Inkling: a number in [0, 0.99] or none/minimal/low/medium/high/xhigh/max (default
        /// 0.9). Qwen4: off/low/high/xhigh (default high).
        #[arg(long)]
        reasoning_effort: Option<String>,
        /// System prompt.
        #[arg(long)]
        system: Option<String>,
        /// Print special tokens instead of section markers.
        #[arg(long)]
        special: bool,
        /// Qwen4: decode one token at a time, without MTP speculative decoding.
        #[arg(long)]
        no_spec: bool,
        /// Context size (GPU KV cache).
        #[arg(short = 'c', long, default_value_t = 8192)]
        ctx_size: usize,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Run { prompt, file, model, n_predict, raw, reasoning_effort, system, special, no_spec, ctx_size } => {
            let opts = Opts { n_predict, raw, effort: reasoning_effort, system, special, no_spec, ctx_size };
            let prompt = match file {
                Some(f) => std::fs::read_to_string(f)?,
                None => prompt.unwrap(),
            };
            run(prompt, model, opts)
        }
    }
}

struct Opts {
    n_predict: usize,
    raw: bool,
    effort: Option<String>,
    system: Option<String>,
    special: bool,
    no_spec: bool,
    ctx_size: usize,
}

/// Either engine, behind one greedy "tokens in, next tokens out" interface.
enum Backend {
    Gpu(Box<engine::Engine>),
    Qwen4Gpu(Box<engine::qwen4::Engine>, Spec),
}

/// MTP speculative decoding state: the MTP block's guess of the token after the last one fed (whose MTP row is
/// written), and how many guesses were checked and held.
#[derive(Default)]
struct Spec {
    on: bool,
    draft: Option<u32>,
    tried: usize,
    held: usize,
}

impl Backend {
    /// The prompt's next token.
    fn prefill(&mut self, ids: &[u32]) -> Result<u32> {
        let l = match self {
            Backend::Gpu(e) => e.prefill(ids)?,
            Backend::Qwen4Gpu(e, _) => e.prefill(ids)?,
        };
        Ok(argmax(&l) as u32)
    }

    /// Feeds x, the last token out, and returns the next ones: one, or two when the MTP draft held. Greedy
    /// output is the same either way: the token and the draft go through the trunk together (`verify`), and a
    /// wrong draft is rewound.
    fn next(&mut self, x: u32) -> Result<Vec<u32>> {
        let (e, sp) = match self {
            Backend::Gpu(e) => return Ok(vec![argmax(&e.step(x)?) as u32]),
            Backend::Qwen4Gpu(e, sp) => (e, sp),
        };
        if !sp.on || e.room() < 2 {
            return Ok(vec![argmax(&e.step(x)?) as u32]);
        }
        let d = match sp.draft {
            Some(d) => d,
            None => e.draft(&[x])?,
        };
        let l = e.verify(&[x, d])?;
        let (a, b) = l.split_at(l.len() / 2);
        let a = argmax(a) as u32;
        sp.tried += 1;
        Ok(if a == d {
            sp.held += 1;
            let b = argmax(b) as u32;
            sp.draft = Some(e.draft(&[d, b])?);
            vec![d, b]
        } else {
            e.rewind(1);
            sp.draft = Some(e.draft(&[a])?);
            vec![a]
        })
    }
}

fn run(prompt: String, model_dir: PathBuf, o: Opts) -> Result<()> {
    let Opts { n_predict, raw, effort, system, special, no_spec, ctx_size } = o;
    let qwen4 = model_dir.extension().is_some_and(|e| e == "gguf");
    let t0 = Instant::now();
    let (tok, tpl, mut be, eos) = if qwen4 {
        let g = model::gguf::Gguf::open(&model_dir)?;
        let tok = text::Tokenizer::from_gguf(&g)?;
        let tpl = text::ChatTemplate::from_source(g.str("tokenizer.chat_template")?)?;
        let eos = vec![tok.special("<|im_end|>"), tok.special("<|endoftext|>")];
        let e = engine::qwen4::Engine::load(&model_dir, ctx_size)?;
        let sp = Spec { on: !no_spec && e.has_mtp(), ..Default::default() };
        let be = Backend::Qwen4Gpu(Box::new(e), sp);
        (tok, tpl, be, eos)
    } else {
        let tok = text::Tokenizer::load(&model_dir)?;
        let tpl = text::ChatTemplate::load(&model_dir)?;
        let eos = vec![tok.special("<|content_model_end_sampling|>")];
        let be = Backend::Gpu(Box::new(engine::Engine::load(&model_dir, ctx_size)?));
        (tok, tpl, be, eos)
    };
    let text = if raw {
        prompt
    } else {
        let mut messages = Vec::new();
        if let Some(s) = system {
            messages.push(serde_json::json!({"role": "system", "content": s}));
        }
        messages.push(serde_json::json!({"role": "user", "content": prompt}));
        let effort = effort.or((!qwen4).then(|| "0.9".to_string()));
        let effort: Option<serde_json::Value> = effort.map(|e| e.parse::<f64>().map(Into::into).unwrap_or(e.into()));
        let mut ctx = serde_json::json!({"messages": messages, "reasoning_effort": effort});
        if qwen4 {
            ctx["add_generation_prompt"] = true.into();
        }
        tpl.render(ctx)?
    };
    let ids = tok.encode(&text, !raw);
    eprintln!("[loaded in {:.1}s, prompt {} tokens]", t0.elapsed().as_secs_f32(), ids.len());

    let t0 = Instant::now();
    let mut next = vec![be.prefill(&ids)?];
    let prefill = t0.elapsed();
    if let Backend::Qwen4Gpu(e, _) = &be {
        for (k, ms, c) in e.profile(true)?.iter().take(16) {
            eprintln!("  prefill {k:20} {ms:8.2} ms  x{c}");
        }
    }
    let t0 = Instant::now();
    let mut out = Utf8Stream::default();
    let mut n = 0;
    let stdout = std::io::stdout();
    'out: loop {
        let mut lock = stdout.lock();
        for &t in &next {
            n += 1;
            if eos.contains(&Some(t)) {
                break 'out;
            }
            if tok.is_special(t) && !special {
                out.flush(&mut lock)?;
                write!(lock, "{}", marker(&tok.decode(&[t])))?;
            } else {
                out.push(&tok.token_bytes(t), &mut lock)?;
            }
            if n == n_predict {
                break 'out;
            }
        }
        lock.flush()?;
        next = be.next(*next.last().unwrap())?;
    }
    out.flush(&mut stdout.lock())?;
    println!();
    let gen_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "[prefill {:.1} tok/s, generation {:.2} tok/s, {n} tokens]",
        ids.len() as f64 / prefill.as_secs_f64(),
        n as f64 / gen_s
    );
    if let Backend::Qwen4Gpu(e, sp) = &be {
        if sp.tried > 0 {
            eprintln!("[MTP drafts held {}/{} ({:.1}%)]", sp.held, sp.tried, 100.0 * sp.held as f64 / sp.tried as f64);
        }
        eprintln!("[expert cache hit rate {:.1}%]", 100.0 * e.cache_hit_rate());
        for (k, ms, c) in e.profile(false)?.iter().take(16) {
            eprintln!("  {k:14} {ms:7.3} ms  x{c}");
        }
    }
    Ok(())
}

/// How special tokens show in plain output.
fn marker(s: &str) -> &'static str {
    match s {
        "<|content_thinking|>" => "\n[thinking]\n",
        "<|content_text|>" => "\n[answer]\n",
        "<|end_message|>" => "\n",
        "<think>" => "\n[thinking]\n",
        "</think>" => "\n[answer]\n",
        _ => "",
    }
}

fn argmax(x: &[f32]) -> usize {
    x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

/// Writes token bytes as soon as they form complete UTF-8 characters.
#[derive(Default)]
struct Utf8Stream {
    buf: Vec<u8>,
}

impl Utf8Stream {
    fn push(&mut self, b: &[u8], w: &mut impl Write) -> std::io::Result<()> {
        self.buf.extend_from_slice(b);
        let valid = match std::str::from_utf8(&self.buf) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.buf.len(), // invalid bytes: emit them lossily
        };
        w.write_all(String::from_utf8_lossy(&self.buf[..valid]).as_bytes())?;
        self.buf.drain(..valid);
        Ok(())
    }

    fn flush(&mut self, w: &mut impl Write) -> std::io::Result<()> {
        w.write_all(String::from_utf8_lossy(&self.buf).as_bytes())?;
        self.buf.clear();
        Ok(())
    }
}
