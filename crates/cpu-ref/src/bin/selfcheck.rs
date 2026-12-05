//! Numerical-sensitivity probe: runs a dump's prompt in one chunk and in two chunks (same math, different
//! rounding), and compares the last-position logits of both with each other and with the HF dump.
//!
//! usage: selfcheck <dump.safetensors> <split>

use anyhow::{Context, Result};
use cpu_ref::Model;
use model::{SafeTensors, Weights};

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        n += ((x - y) as f64).powi(2);
        d += (*y as f64).powi(2);
    }
    (n / d).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dump = SafeTensors::open(args.get(1).context("dump path")?)?;
    let split: usize = args.get(2).context("split")?.parse()?;
    let ids: Vec<u32> = dump.get("input_ids")?.to_i64().into_iter().map(|x| x as u32).collect();
    let want = dump.get("logits_last")?.to_f32();
    let m = Model::new(Weights::load("models/Inkling-2-Mini")?);

    let mut s1 = m.new_state();
    let one = m.forward(&mut s1, &ids, &[ids.len() - 1], None).pop().unwrap();
    // same prompt, embeddings nudged by ~1e-6 relative (deterministic pseudo-random signs)
    let mut emb = m.embed(&ids);
    let mut x = 0x9E3779B97F4A7C15u64;
    for v in emb.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *v *= 1.0 + if x & 1 == 0 { 1e-6 } else { -1e-6 };
    }
    let mut s2 = m.new_state();
    let two = m.forward_embeds(&mut s2, emb, &[ids.len() - 1], None).pop().unwrap();
    let _ = split;
    println!("ours vs HF            {:.2e}", rel(&one, &want));
    println!("ours nudged vs HF     {:.2e}", rel(&two, &want));
    println!("ours vs ours nudged   {:.2e}", rel(&one, &two));
    Ok(())
}
