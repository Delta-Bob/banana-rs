//! Compares the Qwen4 CPU reference with llama.cpp: reads a `llama perplexity --kl-divergence-base` logits
//! file (tokens included), runs each chunk from an empty state and reports perplexity, KL divergence
//! (llama.cpp's distribution as the base) and top-1 agreement over the scored second half of every chunk.
//!
//! Usage: qwen4-kl <model.gguf> <logits.bin> [max_chunks]

use std::time::Instant;

use anyhow::{Result, ensure};
use cpu_ref::qwen4::Model;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 3, "usage: qwen4-kl <model.gguf> <logits.bin> [max_chunks]");
    let b = std::fs::read(&a[2])?;
    ensure!(&b[..8] == b"_logits_", "not a llama.cpp logits file");
    let i32_at = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (n_ctx, n_vocab, n_chunk) = (i32_at(8) as usize, i32_at(12) as usize, i32_at(16) as usize);
    let tokens: Vec<u32> = (0..n_ctx * n_chunk).map(|i| i32_at(20 + 4 * i) as u32).collect();
    let mut off = 20 + 4 * n_ctx * n_chunk;
    let nv = 2 * n_vocab.div_ceil(2) + 4;
    let first = n_ctx / 2;
    let max_chunks = a.get(3).map_or(n_chunk, |s| s.parse().unwrap()).min(n_chunk);

    let t0 = Instant::now();
    let m = Model::new(model::qwen4::Weights::load(&a[1])?);
    eprintln!("loaded in {:.1}s; n_ctx {n_ctx}, {n_chunk} chunks", t0.elapsed().as_secs_f32());
    let (mut nll, mut nll_base, mut kl, mut agree, mut n) = (0f64, 0f64, 0f64, 0usize, 0usize);
    let mut kl_max = 0f64;
    for ch in 0..max_chunks {
        let toks = &tokens[ch * n_ctx..(ch + 1) * n_ctx];
        let rows: Vec<usize> = (first..n_ctx - 1).collect();
        let t0 = Instant::now();
        let mut st = m.new_state();
        let logits = m.forward(&mut st, toks, &rows);
        if std::env::var("KL_SELF").is_ok() {
            // our own f32 vs our own run with llama.cpp's activation rounding: the noise floor of this model
            cpu_ref::ops::EMULATE_GGML_ACT.store(true, std::sync::atomic::Ordering::Relaxed);
            let mut st = m.new_state();
            let em = m.forward(&mut st, toks, &rows);
            cpu_ref::ops::EMULATE_GGML_ACT.store(false, std::sync::atomic::Ordering::Relaxed);
            let lsm = |l: &[f32]| -> Vec<f64> {
                let mx = l.iter().copied().fold(f32::MIN, f32::max) as f64;
                let c: Vec<f64> = l.iter().map(|&x| (x as f64).max(mx - 16.0)).collect();
                let lse = mx + c.iter().map(|&x| (x - mx).exp()).sum::<f64>().ln();
                c.iter().map(|x| x - lse).collect()
            };
            let (mut s, mut ag) = (0f64, 0);
            for (a, b) in logits.iter().zip(&em) {
                let (la, lb) = (lsm(a), lsm(b));
                s += la.iter().zip(&lb).map(|(x, y)| x.exp() * (x - y)).sum::<f64>();
                let am = |v: &[f64]| v.iter().enumerate().fold((0, f64::MIN), |a, (i, &x)| if x > a.1 { (i, x) } else { a }).0;
                ag += (am(&la) == am(&lb)) as usize;
            }
            eprintln!("chunk {ch}: self KL f32 vs rounded {:.3e}, top-1 {:.2}%", s / rows.len() as f64, 100.0 * ag as f64 / rows.len() as f64);
        }
        for (r, lg) in rows.iter().zip(&logits) {
            let rec = &b[off..off + nv * 2];
            off += nv * 2;
            let scale = f32::from_le_bytes(rec[0..4].try_into().unwrap()) as f64;
            let min_lp = f32::from_le_bytes(rec[4..8].try_into().unwrap()) as f64;
            let base: Vec<f64> = rec[8..8 + 2 * n_vocab]
                .chunks_exact(2)
                .map(|c| scale * u16::from_le_bytes([c[0], c[1]]) as f64 + min_lp)
                .collect();
            let mx = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = mx + lg.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln();
            let next = toks[r + 1] as usize;
            nll -= lg[next] as f64 - lse;
            nll_base -= base[next];
            // llama.cpp stores logits clipped to [max - 16, max]: compare against ours clipped the same way
            let clip: Vec<f64> = lg.iter().map(|&x| (x as f64).max(mx - 16.0)).collect();
            let lse_c = mx + clip.iter().map(|&x| (x - mx).exp()).sum::<f64>().ln();
            let k: f64 = base.iter().zip(&clip).map(|(&lb, &l)| lb.exp() * (lb - (l - lse_c))).sum();
            kl += k;
            kl_max = kl_max.max(k);
            let am = |it: &mut dyn Iterator<Item = f64>| it.enumerate().fold((0, f64::MIN), |a, (i, v)| if v > a.1 { (i, v) } else { a }).0;
            agree += (am(&mut lg.iter().map(|&x| x as f64)) == am(&mut base.iter().copied())) as usize;
            n += 1;
        }
        eprintln!(
            "chunk {ch}: {:.1}s  ppl ours {:.4} llama.cpp {:.4}  mean KL {:.3e} (max {:.3e})  top-1 {:.2}%",
            t0.elapsed().as_secs_f32(),
            (nll / n as f64).exp(),
            (nll_base / n as f64).exp(),
            kl / n as f64,
            kl_max,
            100.0 * agree as f64 / n as f64
        );
    }
    Ok(())
}
