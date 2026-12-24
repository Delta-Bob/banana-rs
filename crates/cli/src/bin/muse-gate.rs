//! Muse quality gate for kernel changes: every position of a real-text prefill is scored at 262k context, q4r KV.
//!
//!   muse-gate dump|cmp <muse.gguf> <corpus.txt> <tokens> <file> [decode steps = 0]
//!     dump writes each position's true-token and top 32 log-probabilities; cmp reports KL(file || now), top-1
//!     agreement and the paired NLL difference. The last `decode steps` tokens are teacher-forced one by one.
//!     MUSE_ABLATE: a direction to remove, as --ablate.
//!     MUSE_KV: another KV format.

use anyhow::{Result, ensure};

const TOP: usize = 32;
const REC: usize = 1 + 2 * TOP; // f32 true-token logp, then (u32 id, f32 logp)

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 6, "usage: muse-gate dump|cmp <muse.gguf> <corpus.txt> <tokens> <file> [decode steps]");
    let g = model::gguf::Gguf::open(&a[2])?;
    let corpus = text::Tokenizer::from_gguf(&g)?.encode(&std::fs::read_to_string(&a[3])?, false);
    drop(g);
    let n: usize = a[4].parse()?;
    let steps: usize = a.get(6).map_or(Ok(0), |s| s.parse())?;
    ensure!(n < corpus.len(), "corpus has {} tokens", corpus.len());
    let old: Vec<u32> = if a[1] == "cmp" {
        std::fs::read(&a[5])?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
    } else {
        Vec::new()
    };
    if let Some(f) = std::env::var_os("MUSE_ABLATE") {
        engine::set_ablation(Some(std::fs::read(f)?));
    }
    let mut e = engine::muse::Engine::load_with(&a[2], 262_144, None, &std::env::var("MUSE_KV").unwrap_or("q4r".into()))?;
    e.all_rows = true;
    let mut out: Vec<u32> = Vec::new();
    let (mut kl, mut klmax, mut agree, mut nll, mut d) = (0f64, 0f64, 0usize, 0f64, Vec::new());
    let mut score = |r: usize, x: &[f32]| {
        let m = x.iter().cloned().fold(f32::MIN, f32::max);
        let lse = m as f64 + x.iter().map(|&v| ((v - m) as f64).exp()).sum::<f64>().ln();
        let lp = |i: usize| x[i] as f64 - lse;
        let t = corpus[r + 1] as usize;
        nll -= lp(t);
        if old.is_empty() {
            let mut idx: Vec<usize> = (0..x.len()).collect();
            idx.select_nth_unstable_by(TOP, |&p, &q| x[q].total_cmp(&x[p]));
            idx.truncate(TOP);
            idx.sort_by(|&p, &q| x[q].total_cmp(&x[p]));
            out.push((lp(t) as f32).to_bits());
            out.extend(idx.iter().flat_map(|&i| [i as u32, (lp(i) as f32).to_bits()]));
            return;
        }
        let b = &old[r * REC..(r + 1) * REC];
        d.push(f32::from_bits(b[0]) as f64 - lp(t));
        // the reference's mass outside its top tokens counts as one bucket
        let (mut k, mut pr, mut pn) = (0.0, 0.0, 0.0);
        for j in 0..TOP {
            let (i, lr) = (b[1 + 2 * j] as usize, f32::from_bits(b[2 + 2 * j]) as f64);
            k += lr.exp() * (lr - lp(i));
            pr += lr.exp();
            pn += lp(i).exp();
        }
        let (rr, rn) = ((1.0 - pr).max(1e-9), (1.0 - pn).max(1e-9));
        k += rr * (rr.ln() - rn.ln());
        kl += k;
        klmax = klmax.max(k);
        agree += (x[b[1] as usize] == m) as usize;
    };
    let mut pos = 0;
    while pos < n - steps {
        let t = e.chunk.min(n - steps - pos);
        e.prefill(&corpus[pos..pos + t])?;
        for i in 0..t {
            let j = i % engine::muse::NT;
            if j == 0 {
                e.chunk_logits(i, engine::muse::NT.min(t - i))?;
            }
            score(pos + i, e.row(j));
        }
        pos += t;
    }
    for r in pos..n {
        score(r, &e.step(corpus[r])?);
    }
    let nf = n as f64;
    if old.is_empty() {
        std::fs::write(&a[5], out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        println!("{n} positions, ppl {:.4}", (nll / nf).exp());
    } else {
        let m = d.iter().sum::<f64>() / nf;
        let se = (d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (nf - 1.0) / nf).sqrt();
        println!(
            "{n} positions, ppl {:.4} (ref {:.4}), nll diff {m:+.5} +- {se:.5}, KL mean {:.3e} max {klmax:.3e}, top-1 {:.2}%",
            (nll / nf).exp(), (nll / nf - m).exp(), kl / nf, 100.0 * agree as f64 / nf
        );
    }
    Ok(())
}
