//! GPU decode against an M0 dump: feeds the prompt token by token, compares every layer run's output and the
//! logits at the last prompt token, then the greedy continuation.
//!
//! usage: gpu-golden <dump.safetensors> [model dir] [--prefill]

use std::time::Instant;

use anyhow::{Context, Result};
use model::SafeTensors;

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        n += ((x - y) as f64).powi(2);
        d += (*y as f64).powi(2);
    }
    (n / d).sqrt()
}

/// KL(p || q) of the softmaxes of two logit vectors, in nats.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let lse = |x: &[f32]| {
        let m = x.iter().cloned().fold(f32::MIN, f32::max) as f64;
        m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p), lse(q));
    p.iter().zip(q).map(|(&a, &b)| (a as f64 - lp).exp() * ((a as f64 - lp) - (b as f64 - lq))).sum()
}

fn argmax(x: &[f32]) -> u32 {
    x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().collect();
    let prefill = args.iter().any(|a| a == "--prefill");
    args.retain(|a| a != "--prefill");
    let dump = SafeTensors::open(args.get(1).context("usage: gpu-golden <dump> [model dir]")?)?;
    let dir = match args.get(2) {
        Some(d) => std::path::PathBuf::from(d),
        None => model::hf::inkling().context("Inkling 2 Mini not in the Hugging Face cache: pass a model dir")?,
    };
    let ids: Vec<u32> = dump.get("input_ids")?.to_i64().into_iter().map(|x| x as u32).collect();
    let keep: Vec<i64> = dump.get("positions")?.to_i64();
    let last_row = keep.iter().position(|&p| p as usize == ids.len() - 1).context("last position not kept")?;
    let d = 2304;

    let t0 = Instant::now();
    let mut e = engine::Engine::load(dir, 4096)?;
    println!("loaded in {:.1}s", t0.elapsed().as_secs_f32());

    let t0 = Instant::now();
    let mut logits = Vec::new();
    if prefill {
        // SPLIT=a,b,..: prefill up to each split point in turn, then decode the rest after STEP_FROM (tests only)
        let mut at = 0;
        let splits: Vec<usize> = std::env::var("SPLIT").ok().map(|v| v.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or_default();
        let stop = std::env::var("STEP_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(ids.len());
        for &sp in splits.iter().chain([stop].iter()) {
            if sp > at { logits = e.prefill(&ids[at..sp])?; at = sp; }
        }
        for &t in &ids[at..] { logits = e.step(t)?; }
    } else {
        for &t in &ids {
            logits = e.step(t)?;
        }
    }
    println!("prompt: {} tokens in {:.2}s", ids.len(), t0.elapsed().as_secs_f32());
    let mut worst = 0f64;
    for run in 0..e.n_runs {
        let want = dump.get(&format!("visit_out.{run}"))?.to_f32();
        let r = rel(&e.run_output(run), &want[last_row * d..(last_row + 1) * d]);
        worst = worst.max(r);
        if run < 2 || run + 2 >= e.n_runs || r > 1e-4 {
            println!("  run {run:2}: rel {r:.2e}");
        }
    }
    let want = dump.get("logits_last")?.to_f32();
    println!(
        "  logits: rel {:.2e}, KL {:.2e}, top-1 {}   (worst run {worst:.2e})",
        rel(&logits, &want),
        kl(&want, &logits),
        if argmax(&logits) == argmax(&want) { "same" } else { "DIFFERENT" }
    );
    if prefill {
        let prof = e.profile(true)?;
        if !prof.is_empty() {
            println!("prefill GPU time (last chunk): {:.2} ms", prof.iter().map(|p| p.1).sum::<f64>());
            for (k, ms, n) in prof {
                println!("  {k:<20} {ms:7.2} ms  {n:5} dispatches");
            }
        }
    }

    if dump.contains("greedy") {
        let want: Vec<u32> = dump.get("greedy")?.to_i64().into_iter().map(|x| x as u32).collect();
        let t0 = Instant::now();
        let gap = |l: &[f32], t: u32| l.iter().enumerate().filter(|&(i, _)| i != t as usize).map(|(_, v)| l[t as usize] - v).fold(f32::INFINITY, f32::min);
        let mut got = vec![argmax(&logits)];
        let mut gaps = vec![gap(&logits, got[0])];
        while got.len() < want.len() {
            let l = e.step(*got.last().unwrap())?;
            got.push(argmax(&l));
            gaps.push(gap(&l, *got.last().unwrap()));
        }
        let dt = t0.elapsed().as_secs_f64();
        let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
        if same < want.len() {
            println!("  diverged at step {same}: our top-2 gap there {:.3} logits", gaps[same]);
        }
        println!("greedy: {same}/{} match, {:.1} tok/s, expert cache hits {:.0}%", want.len(), (want.len() - 1) as f64 / dt, 100.0 * e.cache_hit_rate());
        let prof = e.profile(false)?;
        if !prof.is_empty() {
            println!("GPU time per token: {:.2} ms", prof.iter().map(|p| p.1).sum::<f64>());
            for (k, ms, n) in prof {
                println!("  {k:<20} {ms:7.2} ms  {n:5} dispatches");
            }
        }
    }
    Ok(())
}
