//! Greedy engine benchmark at three prompt lengths with one shared context allocation.
//! Arguments: corpus file, KV format (q4r by default), and warmup tokens (64 by default).

#[path = "../repeats.rs"]
mod repeats;

use anyhow::{Result, ensure};
use engine::qwen4::{Engine, NT};
use repeats::Repeats;
use std::{env, time::Instant};

const CONTEXT: usize = 262_144;
const OUTPUT_TOKENS: usize = 400;

fn main() -> Result<()> {
    let path = env::var("QWEN4_GGUF")?;
    let corpus_path = env::args()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("pass a corpus file with at least 262k tokens"))?;
    let kv = env::args().nth(2).unwrap_or_else(|| "q4r".into());
    let warmup: usize = env::args()
        .nth(3)
        .map(|arg| arg.parse())
        .transpose()?
        .unwrap_or(64);
    ensure!(
        warmup < OUTPUT_TOKENS,
        "warmup must fit inside the reserved decode space"
    );
    let gguf = model::gguf::Gguf::open(&path)?;
    let tokenizer = text::Tokenizer::from_gguf(&gguf)?;
    let corpus_text = std::fs::read_to_string(corpus_path)?;
    let corpus = tokenizer.encode(&corpus_text, false);
    let instruction = tokenizer.encode(
        "\n\nContinue this engineering report with detailed implementation notes and code examples.\n\n",
        false,
    );
    drop(gguf);
    ensure!(
        corpus.len() >= CONTEXT - OUTPUT_TOKENS - instruction.len(),
        "the corpus is too short for the full-context case"
    );

    // the n-gram table in RAM: SSD stalls must not show in the rates
    engine::NGRAM_RAM.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut engine = Engine::load_with(&path, CONTEXT, true, &kv)?;
    ensure!(engine.has_mtp(), "MTP unavailable");
    let mut prefix = 0;
    let mut rates = Vec::new();
    for bucket in [8192, 131072, CONTEXT] {
        let context = bucket.min(CONTEXT - OUTPUT_TOKENS);
        if prefix > 0 {
            engine.restore()?;
        }
        let body = context - instruction.len();
        let mut prompt = corpus[..body].to_vec();
        prompt.extend_from_slice(&instruction);
        engine.prefill(&prompt[prefix..body])?;
        engine.save()?;
        prefix = body;
        if warmup > 0 {
            decode(&mut engine, &prompt, prefix, warmup)?;
            engine.restore()?;
        }
        let rate = decode(&mut engine, &prompt, prefix, OUTPUT_TOKENS)?;
        println!("{bucket} bucket, {context} prompt tokens, {kv}: {rate:.2} tok/s");
        rates.push(rate);
    }
    println!(
        "Equal-weight mean at {CONTEXT} allocated tokens ({warmup} warmup tokens per case): {:.2} tok/s",
        rates.iter().sum::<f64>() / rates.len() as f64
    );
    Ok(())
}

fn decode(engine: &mut Engine, prompt: &[u32], prefix: usize, output: usize) -> Result<f64> {
    let tail = prompt.len() - 1;
    engine.prefill(&prompt[prefix..tail])?;
    engine.draft_history(&prompt[tail..])?;
    let logits = engine.prefill(&prompt[tail..])?;
    let mut seen = Repeats::new(prompt);
    let first = logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap()
        .0;
    let mut next = vec![first as u32];
    let mut generated = 1;
    let start = Instant::now();
    while generated < output {
        // as the server's steps do
        seen.extend(&next);
        let most = (NT - 1).min(engine.room() - 1);
        let mut drafts = seen.copy(most);
        if drafts.len() == most {
            engine.draft_history(&next)?;
        } else {
            drafts = vec![engine.draft(&next)?];
            seen.follow(&mut drafts, most);
        }
        let best = engine.verify_top(&[&next[next.len() - 1..], &drafts].concat())?;
        let good = best.iter().zip(&drafts).take_while(|(a, b)| a == b).count();
        engine.rewind(drafts.len() - good);
        next = best[..good + 1].to_vec();
        generated += next.len();
    }
    Ok(output as f64 / start.elapsed().as_secs_f64())
}
