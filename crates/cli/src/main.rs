//! `banana`: Inkling 2 Mini or Qwen4 on one RX 9070. For now only `run` (greedy), on the GPU or the CPU reference.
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
        /// Use the slow float32 CPU reference instead of the GPU.
        #[arg(long)]
        cpu: bool,
        /// Context size (GPU KV cache).
        #[arg(short = 'c', long, default_value_t = 8192)]
        ctx_size: usize,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Run { prompt, file, model, n_predict, raw, reasoning_effort, system, special, cpu, ctx_size } => {
            let opts = Opts { n_predict, raw, effort: reasoning_effort, system, special, cpu, ctx_size };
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
    cpu: bool,
    ctx_size: usize,
}

/// The CPU reference or the GPU engine, behind one "prompt in, logits out" interface.
enum Backend {
    Cpu(Box<cpu_ref::Model>, cpu_ref::State),
    Gpu(Box<engine::Engine>),
    Qwen4Cpu(Box<cpu_ref::qwen4::Model>, cpu_ref::qwen4::State),
    Qwen4Gpu(Box<engine::qwen4::Engine>),
}

impl Backend {
    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        match self {
            Backend::Cpu(m, st) => Ok(m.forward(st, ids, &[ids.len() - 1], None).pop().unwrap()),
            Backend::Gpu(e) => e.prefill(ids),
            Backend::Qwen4Cpu(m, st) => Ok(m.forward(st, ids, &[ids.len() - 1]).pop().unwrap()),
            Backend::Qwen4Gpu(e) => e.prefill(ids),
        }
    }
    fn step(&mut self, t: u32) -> Result<Vec<f32>> {
        match self {
            Backend::Cpu(m, st) => Ok(m.forward(st, &[t], &[0], None).pop().unwrap()),
            Backend::Gpu(e) => e.step(t),
            Backend::Qwen4Cpu(m, st) => Ok(m.forward(st, &[t], &[0]).pop().unwrap()),
            Backend::Qwen4Gpu(e) => e.step(t),
        }
    }
}

fn run(prompt: String, model_dir: PathBuf, o: Opts) -> Result<()> {
    let Opts { n_predict, raw, effort, system, special, cpu, ctx_size } = o;
    let qwen4 = model_dir.extension().is_some_and(|e| e == "gguf");
    let t0 = Instant::now();
    let (tok, tpl, mut be, eos) = if qwen4 {
        let g = model::gguf::Gguf::open(&model_dir)?;
        let tok = text::Tokenizer::from_gguf(&g)?;
        let tpl = text::ChatTemplate::from_source(g.str("tokenizer.chat_template")?)?;
        let eos = vec![tok.special("<|im_end|>"), tok.special("<|endoftext|>")];
        let be = if cpu {
            let m = cpu_ref::qwen4::Model::new(model::qwen4::Weights::load(&model_dir)?);
            let st = m.new_state();
            Backend::Qwen4Cpu(Box::new(m), st)
        } else {
            Backend::Qwen4Gpu(Box::new(engine::qwen4::Engine::load(&model_dir, ctx_size)?))
        };
        (tok, tpl, be, eos)
    } else {
        let tok = text::Tokenizer::load(&model_dir)?;
        let tpl = text::ChatTemplate::load(&model_dir)?;
        let eos = vec![tok.special("<|content_model_end_sampling|>")];
        let be = if cpu {
            let m = cpu_ref::Model::new(model::Weights::load(&model_dir)?);
            let st = m.new_state();
            Backend::Cpu(Box::new(m), st)
        } else {
            Backend::Gpu(Box::new(engine::Engine::load(&model_dir, ctx_size)?))
        };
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
    let mut logits = be.prefill(&ids)?;
    let prefill = t0.elapsed();
    if let Backend::Qwen4Gpu(e) = &be {
        for (k, ms, c) in e.profile(true)?.iter().take(16) {
            eprintln!("  prefill {k:20} {ms:8.2} ms  x{c}");
        }
    }
    let t0 = Instant::now();
    let mut out = Utf8Stream::default();
    let mut n = 0;
    let stdout = std::io::stdout();
    while n < n_predict {
        let next = argmax(&logits) as u32;
        n += 1;
        if eos.contains(&Some(next)) {
            break;
        }
        let mut lock = stdout.lock();
        if tok.is_special(next) && !special {
            out.flush(&mut lock)?;
            write!(lock, "{}", marker(&tok.decode(&[next])))?;
        } else {
            out.push(&tok.token_bytes(next), &mut lock)?;
        }
        lock.flush()?;
        logits = be.step(next)?;
    }
    out.flush(&mut stdout.lock())?;
    println!();
    let gen_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "[prefill {:.1} tok/s, generation {:.2} tok/s, {n} tokens]",
        ids.len() as f64 / prefill.as_secs_f64(),
        n as f64 / gen_s
    );
    if let Backend::Qwen4Gpu(e) = &be {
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
