//! KV format quality gate (M12): simulated low-bit KV (engine `set_kvq`) against the fp8 cache.
//!
//!   kv-gate kl <corpus.txt> <len,len,..> <mode;mode;..> [scored tokens = 128]
//!     Per length: prefill `len` corpus tokens, then teacher-force the next ones. Per mode: mean and max
//!     KL(fp8 || mode), top-1 agreement with fp8, and the mean NLL of the true tokens.
//!   kv-gate needle <corpus.txt> <len,len,..> <mode;mode;..>
//!     A pass phrase hidden at 10/50/90% depth of a `len`-token haystack; greedy answer must contain it.
//!
//! Modes: fp8, or kbits,vbits[,norot] (see engine::parse_kvq). Model: Inkling 2 Mini in the Hugging Face cache, or BANANA_MODEL.

use anyhow::{Context, Result, ensure};

fn lsm(x: &[f32]) -> Vec<f64> {
    let m = x.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let lse = m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
    x.iter().map(|&v| v as f64 - lse).collect()
}

fn argmax(x: &[f32]) -> usize {
    x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 5, "usage: kv-gate kl|needle <corpus> <lens> <modes> [scored]");
    let dir = match std::env::var_os("BANANA_MODEL") {
        Some(d) => std::path::PathBuf::from(d),
        None => model::hf::inkling().context("Inkling 2 Mini not in the Hugging Face cache: set BANANA_MODEL")?,
    };
    let tok = text::Tokenizer::load(&dir)?;
    let corpus = std::fs::read_to_string(&a[2])?;
    let lens: Vec<usize> = a[3].split(',').map(|s| s.parse()).collect::<Result<_, _>>()?;
    let modes: Vec<&str> = a[4].split(';').collect();
    let scored: usize = a.get(5).map_or(Ok(128), |s| s.parse())?;
    let ids = tok.encode(&corpus, false);
    let max = *lens.iter().max().unwrap();
    ensure!(ids.len() >= max + scored, "corpus has {} tokens, need {}", ids.len(), max + scored);
    let mut e = engine::Engine::load(&dir, max + scored + 256)?;

    if a[1] == "kl" {
        for &len in &lens {
            let mut base: Vec<Vec<f64>> = Vec::new();
            for &m in &modes {
                e.set_kvq(m)?;
                e.reset()?;
                let t0 = std::time::Instant::now();
                let mut l = e.prefill(&ids[..len])?;
                let mut lp = Vec::with_capacity(scored);
                for i in 0..scored {
                    lp.push(lsm(&l));
                    if i + 1 < scored {
                        l = e.step(ids[len + i])?;
                    }
                }
                let nll = (0..scored).map(|i| -lp[i][ids[len + i] as usize]).sum::<f64>() / scored as f64;
                if base.is_empty() {
                    println!("len {len:6} {m:12} nll {nll:.4}   (baseline, {:.0}s)", t0.elapsed().as_secs_f32());
                    base = lp;
                    continue;
                }
                let kls: Vec<f64> = base.iter().zip(&lp).map(|(p, q)| p.iter().zip(q).map(|(a, b)| a.exp() * (a - b)).sum()).collect();
                let top1 = base.iter().zip(&lp).filter(|(p, q)| {
                    let am = |x: &[f64]| x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                    am(p) == am(q)
                }).count();
                println!(
                    "len {len:6} {m:12} nll {nll:.4}   KL mean {:.2e} max {:.2e}   top-1 {top1}/{scored}",
                    kls.iter().sum::<f64>() / scored as f64,
                    kls.iter().cloned().fold(0.0, f64::max)
                );
            }
        }
    } else {
        let tpl = text::ChatTemplate::load(&dir)?;
        let eos = tok.special("<|content_model_end_sampling|>");
        let needle = "\n\nThe secret pass phrase is \"amber-falcon-7319\". Remember it.\n\n";
        let question = "\n\nWhat is the secret pass phrase hidden in the text above? Reply with the pass phrase only.";
        for &len in &lens {
            for depth in [0.1, 0.5, 0.9] {
                let hay = tok.decode(&ids[..len - 300]);
                let at = hay.floor_char_boundary((hay.len() as f64 * depth) as usize);
                let at = hay[..at].rfind('\n').unwrap_or(at);
                let msg = format!("{}{needle}{}{question}", &hay[..at], &hay[at..]);
                let msgs = serde_json::json!([{"role": "user", "content": msg}]);
                let p = tok.encode(&tpl.render(serde_json::json!({"messages": msgs, "reasoning_effort": "none"}))?, true);
                for &m in &modes {
                    e.set_kvq(m)?;
                    e.reset()?;
                    let mut l = e.prefill(&p).context("prefill")?;
                    let mut out = Vec::new();
                    for _ in 0..24 {
                        let t = argmax(&l) as u32;
                        if Some(t) == eos {
                            break;
                        }
                        out.push(t);
                        l = e.step(t)?;
                    }
                    let ans = tok.decode(&out);
                    let ok = ans.contains("amber-falcon-7319");
                    println!("len {:6} depth {depth:.1} {m:12} {} {:?}", p.len(), if ok { "PASS" } else { "FAIL" }, ans.trim());
                }
            }
        }
    }
    Ok(())
}
