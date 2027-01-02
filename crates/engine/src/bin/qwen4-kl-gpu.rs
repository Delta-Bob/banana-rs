//! Qwen4 on the GPU vs llama.cpp: reads a `llama perplexity --kl-divergence-base` logits file (tokens included).
//! Per chunk, prefills its first P tokens in one go (batched prefill; P = 3rd argument, default n_ctx / 2, the
//! first scored position) and decodes the rest a token at a time; reports perplexity, KL divergence (llama.cpp's
//! distribution as the base) and top-1 agreement over the scored second half, split at position 2051, where QSA
//! starts selecting blocks.
//!
//! Usage: qwen4-kl-gpu <model.gguf> <logits.bin> [P]

use anyhow::{Result, ensure};

#[derive(Default)]
struct Acc {
    nll: f64,
    nll_base: f64,
    kl: f64,
    kl_max: f64,
    agree: usize,
    n: usize,
}

impl Acc {
    fn report(&self, what: &str) {
        let n = self.n.max(1) as f64;
        eprintln!(
            "{what}: {} positions  ppl ours {:.4} llama.cpp {:.4}  mean KL {:.3e} (max {:.3e})  top-1 {:.2}%",
            self.n,
            (self.nll / n).exp(),
            (self.nll_base / n).exp(),
            self.kl / n,
            self.kl_max,
            100.0 * self.agree as f64 / n
        );
    }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 3, "usage: qwen4-kl-gpu <model.gguf> <logits.bin> [prefill tokens]");
    let b = std::fs::read(&a[2])?;
    ensure!(&b[..8] == b"_logits_", "not a llama.cpp logits file");
    let i32_at = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (n_ctx, n_vocab, n_chunk) = (i32_at(8) as usize, i32_at(12) as usize, i32_at(16) as usize);
    let tokens: Vec<u32> = (0..n_ctx * n_chunk).map(|i| i32_at(20 + 4 * i) as u32).collect();
    let mut off = 20 + 4 * n_ctx * n_chunk;
    let nv = 2 * n_vocab.div_ceil(2) + 4;
    let first = n_ctx / 2;
    let p: usize = a.get(3).map_or(first, |s| s.parse().unwrap()).clamp(1, n_ctx - 1);
    let mut e = engine::qwen4::Engine::load_with(&a[1], n_ctx, true, &std::env::var("QWEN4_KV").unwrap_or_else(|_| "q4r".into()))?;
    let (mut dense, mut qsa) = (Acc::default(), Acc::default());
    for ch in 0..n_chunk {
        let toks = &tokens[ch * n_ctx..(ch + 1) * n_ctx];
        e.reset()?;
        let t0 = std::time::Instant::now();
        let mut lg = e.prefill(&toks[..p])?;
        eprintln!("chunk {ch}: prefill {p} tokens in {:.2}s", t0.elapsed().as_secs_f64());
        // logits row r predicts token r + 1; the file has rows first .. n_ctx - 1
        for r in first..n_ctx - 1 {
            let rec = &b[off..off + nv * 2];
            off += nv * 2;
            if r + 1 < p {
                continue;
            }
            if r + 1 > p {
                lg = e.step(toks[r])?;
            }
            let scale = f32::from_le_bytes(rec[0..4].try_into().unwrap()) as f64;
            let min_lp = f32::from_le_bytes(rec[4..8].try_into().unwrap()) as f64;
            let base: Vec<f64> = rec[8..8 + 2 * n_vocab].chunks_exact(2).map(|c| scale * u16::from_le_bytes([c[0], c[1]]) as f64 + min_lp).collect();
            let mx = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = mx + lg.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln();
            // llama.cpp stores logits clipped to [max - 16, max]: compare against ours clipped the same way
            let clip: Vec<f64> = lg.iter().map(|&x| (x as f64).max(mx - 16.0)).collect();
            let lse_c = mx + clip.iter().map(|&x| (x - mx).exp()).sum::<f64>().ln();
            let k: f64 = base.iter().zip(&clip).map(|(&lb, &l)| lb.exp() * (lb - (l - lse_c))).sum();
            let am = |it: &mut dyn Iterator<Item = f64>| it.enumerate().fold((0, f64::MIN), |a, (i, v)| if v > a.1 { (i, v) } else { a }).0;
            let acc = if r < 2051 { &mut dense } else { &mut qsa };
            let next = toks[r + 1] as usize;
            acc.nll -= lg[next] as f64 - lse;
            acc.nll_base -= base[next];
            acc.kl += k;
            acc.kl_max = acc.kl_max.max(k);
            acc.agree += (am(&mut lg.iter().map(|&x| x as f64)) == am(&mut base.iter().copied())) as usize;
            acc.n += 1;
        }
        dense.report(&format!("chunk {ch} positions < 2051"));
        qsa.report(&format!("chunk {ch} positions >= 2051 (QSA)"));
    }
    Ok(())
}
