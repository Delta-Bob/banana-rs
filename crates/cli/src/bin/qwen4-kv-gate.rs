//! Qwen4 and NemoChonk KV format gate: q4r KV (or the QWEN4_KV formats in KV_GATE, comma-separated) against f16 KV, at 262k
//! context (or KV_GATE_CTX).
//!
//!   qwen4-kv-gate kl <model.gguf> <corpus.txt> <len,len,..> [scored tokens = 128]
//!     Per length: prefill len - scored corpus tokens, then teacher-force the scored ones. Mean and max
//!     KL(f16 || q4r), top-1 agreement, and the perplexity of the true tokens under each.
//!   qwen4-kv-gate needle <model.gguf> <corpus.txt> <len,len,..>
//!     A pass phrase hidden at 10/50/90% depth of a len-token haystack; the greedy continuation of a question
//!     after it must contain the phrase. Both formats.
//!   qwen4-kv-gate speed <model.gguf> <corpus.txt> <len,len,..>
//!     Per format (KV_GATE only, no f16) and length: prefill len corpus tokens, then 256 greedy plain-decode steps; both speeds.
//!   qwen4-kv-gate dump|cmp <model.gguf> <corpus.txt> <len> <file> [scored = 256]
//!     Decode exactness gate for kernel changes (KV format: the first in KV_GATE, q4r without): prefill len - scored tokens, teacher-force the scored ones;
//!     dump writes the true token's and the top 32 log-probabilities to file; cmp reports KL(file || now), top-1
//!     agreement, both perplexities and the paired per-token NLL difference (mean, standard error, t).
//! KV_GATE_RAM=1 keeps the n-gram table in RAM (as --ngram-ram).

use anyhow::{Result, ensure};

/// The context loaded: 262144, or KV_GATE_CTX
fn ctx() -> usize {
    std::env::var("KV_GATE_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(262144)
}

fn lsm(x: &[f32]) -> Vec<f64> {
    let m = x.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let lse = m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
    x.iter().map(|&v| v as f64 - lse).collect()
}

fn argmax(x: &[f32]) -> usize {
    x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

enum Engine {
    Qwen4(engine::qwen4::Engine),
    NemoChonk(engine::nemochonk::Engine),
}

impl Engine {
    fn reset(&mut self) -> Result<()> {
        match self { Self::Qwen4(e) => e.reset(), Self::NemoChonk(e) => e.reset() }
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        match self { Self::Qwen4(e) => e.prefill(tokens), Self::NemoChonk(e) => e.prefill(tokens) }
    }
    fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        match self { Self::Qwen4(e) => e.step(token), Self::NemoChonk(e) => e.step(token) }
    }
    fn profile(&self, prefill: bool) -> Result<Vec<(String, f64, usize)>> {
        match self { Self::Qwen4(e) => e.profile(prefill), Self::NemoChonk(e) => e.profile() }
    }
}

fn load(model: &str, kv: &str) -> Result<Engine> {
    if model::gguf::Gguf::open(model)?.str("general.architecture")? == "nemochonk" {
        return Ok(Engine::NemoChonk(engine::nemochonk::Engine::load_with(model, ctx(), kv, None)?));
    }
    engine::NGRAM_RAM.store(std::env::var_os("KV_GATE_RAM").is_some(), std::sync::atomic::Ordering::Relaxed);
    Ok(Engine::Qwen4(engine::qwen4::Engine::load_with(model, ctx(), std::env::var_os("KV_GATE_MTP").is_some(), kv)?))
}

/// BANANA_PROFILE=1: GPU ms per kernel of the last prefill chunk or decode step (read before the next submission
/// reuses the timestamps)
fn show_profile(e: &Engine, what: &str, prefill: bool) -> Result<()> {
    let p = e.profile(prefill)?;
    if !p.is_empty() {
        eprintln!("  {what}: {:.2} ms", p.iter().map(|x| x.1).sum::<f64>());
        p.iter().take(24).for_each(|(k, ms, n)| eprintln!("    {ms:8.3} ms  {n:4}x  {k}"));
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 5, "usage: qwen4-kv-gate kl|needle <model.gguf> <corpus> <lens> [scored]");
    let g = model::gguf::Gguf::open(&a[2])?;
    let tok = text::Tokenizer::from_gguf(&g)?;
    drop(g);
    let corpus = tok.encode(&std::fs::read_to_string(&a[3])?, false);
    let lens: Vec<usize> = a[4].split(',').map(|s| s.parse()).collect::<Result<_, _>>()?;
    let kvs: Vec<String> = ["f16".to_string()].into_iter().chain(std::env::var("KV_GATE").unwrap_or("q4r".into()).split(',').map(String::from)).collect();
    ensure!(lens.iter().all(|&l| l <= corpus.len().min(ctx() - 64)), "corpus has {} tokens", corpus.len());
    if a[1] == "dump" || a[1] == "cmp" {
        // per scored position: the true token's log-prob, then the top 32 (id, log-prob) of the run
        const TOP: usize = 32;
        let rec = 4 + 8 * TOP;
        let (len, scored): (usize, usize) = (lens[0], a.get(6).map_or(Ok(256), |s| s.parse())?);
        let mut e = load(&a[2], &kvs[1])?;
        let p = len - scored;
        let mut lg = e.prefill(&corpus[..p])?;
        let old = if a[1] == "cmp" { std::fs::read(&a[5])? } else { Vec::new() };
        let f = |b: &[u8], i: usize| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        let u = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        let (mut out, mut d, mut kl, mut klmax, mut agree, mut nll) = (Vec::new(), Vec::new(), 0.0f64, 0.0f64, 0, 0.0);
        for r in p..len {
            if r > p {
                lg = e.step(corpus[r - 1])?;
            }
            let l = lsm(&lg);
            let t = corpus[r] as usize;
            nll -= l[t];
            if old.is_empty() {
                let mut idx: Vec<usize> = (0..l.len()).collect();
                idx.select_nth_unstable_by(TOP, |&x, &y| l[y].total_cmp(&l[x]));
                idx.truncate(TOP);
                idx.sort_by(|&x, &y| l[y].total_cmp(&l[x]));
                out.extend((l[t] as f32).to_le_bytes());
                for &i in &idx {
                    out.extend((i as u32).to_le_bytes());
                    out.extend((l[i] as f32).to_le_bytes());
                }
            } else {
                let b = &old[(r - p) * rec..(r - p + 1) * rec];
                d.push(-l[t] + f(b, 0) as f64); // nll now - nll ref
                // KL(ref || now) over the reference's top tokens (the rest of its mass counted as one bucket)
                let (mut k, mut pr, mut pn) = (0.0, 0.0, 0.0);
                for j in 0..TOP {
                    let (i, lr) = (u(b, 1 + 2 * j) as usize, f(b, 2 + 2 * j) as f64);
                    k += lr.exp() * (lr - l[i]);
                    pr += lr.exp();
                    pn += l[i].exp();
                }
                let (rr, rn) = ((1.0 - pr).max(1e-12), (1.0 - pn).max(1e-12));
                k += rr * (rr.ln() - rn.ln());
                kl += k;
                klmax = klmax.max(k);
                agree += (argmax(&lg) == u(b, 1) as usize) as usize;
            }
        }
        let n = scored as f64;
        if old.is_empty() {
            std::fs::write(&a[5], out)?;
            eprintln!("ppl {:.4}", (nll / n).exp());
        } else {
            let m = d.iter().sum::<f64>() / n;
            let se = (d.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0) / n).sqrt();
            eprintln!(
                "ppl {:.4} (ref {:.4}), nll diff {m:+.5} +- {se:.5} (t {:+.2}), KL mean {:.3e} max {:.3e}, top-1 {agree}/{scored}",
                (nll / n).exp(),
                ((nll - m * n) / n).exp(),
                m / se.max(1e-12),
                kl / n,
                klmax
            );
        }
    } else if a[1] == "speed" {
        for kv in &kvs[1..] {
            let mut e = match load(&a[2], kv) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("{kv}: {err}");
                    continue;
                }
            };
            for &len in &lens {
                e.reset()?;
                let t0 = std::time::Instant::now();
                let mut lg = e.prefill(&corpus[..len - 256])?;
                let pre = t0.elapsed().as_secs_f64();
                show_profile(&e, "last prefill chunk", true)?;
                let t1 = std::time::Instant::now();
                for _ in 0..256 {
                    lg = e.step(argmax(&lg) as u32)?;
                }
                let dec = t1.elapsed().as_secs_f64();
                show_profile(&e, "last decode step", false)?;
                eprintln!("{kv} len {len}: prefill {:.0} tok/s ({pre:.0} s), decode {:.1} tok/s", (len - 256) as f64 / pre, 256.0 / dec);
            }
        }
    } else if a[1] == "kl" {
        let scored: usize = a.get(5).map_or(Ok(128), |s| s.parse())?;
        // f16 first: keep its log-probabilities per length
        let mut base: Vec<Vec<Vec<f32>>> = Vec::new();
        for kv in &kvs {
            let kv = kv.as_str();
            let mut e = load(&a[2], kv)?;
            for (li, &len) in lens.iter().enumerate() {
                e.reset()?;
                let p = len - scored;
                let t0 = std::time::Instant::now();
                let mut lg = e.prefill(&corpus[..p])?;
                let pre = t0.elapsed().as_secs_f64();
                let (mut nll, mut kl, mut klmax, mut agree, mut nll_b) = (0.0, 0.0f64, 0.0f64, 0, 0.0);
                let mut rows = Vec::new();
                for r in p..len {
                    if r > p {
                        lg = e.step(corpus[r - 1])?;
                    }
                    let l = lsm(&lg);
                    nll -= l[corpus[r] as usize];
                    if kv == "f16" {
                        rows.push(l.iter().map(|&v| v as f32).collect::<Vec<f32>>());
                    } else {
                        let b = &base[li][r - p];
                        let k: f64 = b.iter().zip(&l).map(|(&x, &y)| (x as f64).exp() * (x as f64 - y)).sum();
                        kl += k;
                        klmax = klmax.max(k);
                        nll_b -= b[corpus[r] as usize] as f64;
                        agree += (argmax(&lg) == b.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0) as usize;
                    }
                }
                let n = scored as f64;
                if kv == "f16" {
                    eprintln!("len {len} f16: prefill {pre:.0}s, ppl {:.4}", (nll / n).exp());
                    base.push(rows);
                } else {
                    eprintln!(
                        "len {len} {kv}: prefill {pre:.0}s, ppl {:.4} (f16 {:.4}), KL mean {:.3e} max {:.3e}, top-1 {}/{scored}",
                        (nll / n).exp(),
                        (nll_b / n).exp(),
                        kl / n,
                        klmax,
                        agree
                    );
                }
            }
        }
    } else {
        let phrase = "The pass phrase is BLUE-OTTER-4127.";
        let ask = tok.encode("\n\nQuestion: what is the pass phrase mentioned above? Answer: The pass phrase is", false);
        let needle = tok.encode(&format!("\n{phrase}\n"), false);
        for kv in &kvs {
            let mut e = load(&a[2], kv)?;
            for &len in &lens {
                for depth in [0.1, 0.5, 0.9] {
                    let hay = len - needle.len() - ask.len();
                    let at = (hay as f64 * depth) as usize;
                    let mut t: Vec<u32> = corpus[..at].to_vec();
                    t.extend(&needle);
                    t.extend(&corpus[at..hay]);
                    t.extend(&ask);
                    e.reset()?;
                    let mut lg = e.prefill(&t)?;
                    let mut out = Vec::new();
                    for _ in 0..10 {
                        let n = argmax(&lg) as u32;
                        out.push(n);
                        lg = e.step(n)?;
                    }
                    let s = tok.decode(&out);
                    eprintln!("{kv} len {len} depth {depth}: {} {:?}", if s.contains("BLUE-OTTER-4127") { "PASS" } else { "FAIL" }, s);
                }
            }
        }
    }
    Ok(())
}
