//! Compares the CPU reference against an M0 dump from the HF model.
//!
//! usage: golden <dump.safetensors> [--model DIR] [--greedy N]

use std::time::Instant;

use anyhow::{Context, Result};
use cpu_ref::{Model, Trace};
use model::{SafeTensors, Weights};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dump_path = args.get(1).context("usage: golden <dump.safetensors> [--model DIR] [--greedy N]")?;
    let mut model_dir = "models/Inkling-2-Mini".to_string();
    let mut greedy_max: Option<usize> = None;
    let verbose = std::env::var_os("GOLDEN_VERBOSE").is_some();
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model_dir = args[i + 1].clone(),
            "--greedy" => greedy_max = Some(args[i + 1].parse()?),
            a => anyhow::bail!("unknown argument {a}"),
        }
        i += 2;
    }

    let dump = SafeTensors::open(dump_path)?;
    let ids: Vec<u32> = dump.get("input_ids")?.to_i64().into_iter().map(|x| x as u32).collect();
    let keep: Vec<usize> = dump.get("positions")?.to_i64().into_iter().map(|x| x as usize).collect();

    let t0 = Instant::now();
    let m = Model::new(Weights::load(&model_dir)?);
    let cfg = m.cfg();
    let d = cfg.hidden_size;
    println!("loaded in {:.1}s; prompt {} tokens, {} kept positions", t0.elapsed().as_secs_f32(), ids.len(), keep.len());

    let mut st = m.new_state();
    let mut tr = Trace::new(keep.clone());
    let t0 = Instant::now();
    let rows: Vec<usize> = (0..keep.len()).map(|i| keep[i]).collect();
    let logits = m.forward(&mut st, &ids, &rows, Some(&mut tr));
    println!("prefill {:.1}s", t0.elapsed().as_secs_f32());

    let mut worst = 0f32;
    let mut report = |name: &str, ours: &[f32], theirs: &[f32]| {
        let (rel, maxabs) = compare(ours, theirs);
        worst = worst.max(rel);
        println!("  {name:<16} rel {rel:.2e}  max|Δ| {maxabs:.2e}");
    };
    report("embed", &tr.embed, &dump.get("embed")?.to_f32());
    let mut route_mismatch = 0usize;
    let k = cfg.num_experts_per_tok;
    for v in 0..cfg.num_runs() {
        report(&format!("visit_out.{v}"), &tr.visit_out[v], &dump.get(&format!("visit_out.{v}"))?.to_f32());
        let theirs = dump.get(&format!("router_idx.{v}"))?.to_i64();
        let ref_logits = dump.get(&format!("router_logits.{v}"))?.to_f32();
        let bias = &m.w.layers[cfg.run_schedule()[v].0].router_bias;
        let ne = cfg.n_routed_experts;
        for (row, (a, b)) in tr.router_idx[v].chunks(k).zip(theirs.chunks(k)).enumerate() {
            let mut a: Vec<i64> = a.iter().map(|&x| x as i64).collect();
            let mut b = b.to_vec();
            a.sort();
            b.sort();
            let n = a.iter().filter(|x| !b.contains(x)).count();
            if n > 0 && verbose {
                // selection margin in the reference: gap between the 8th and 9th biased score
                let mut sc: Vec<f32> = (0..ne)
                    .map(|e| 1.0 / (1.0 + (-ref_logits[row * ne + e]).exp()) + bias[e])
                    .collect();
                sc.sort_by(|x, y| y.total_cmp(x));
                println!("    visit {v} pos {}: {n} differ, ref margin {:.2e}", keep[row], sc[k - 1] - sc[k]);
            }
            route_mismatch += n;
        }
    }
    report("final_hidden", &tr.final_hidden, &dump.get("final_hidden")?.to_f32());
    let last = logits.last().unwrap();
    report("logits_last", last, &dump.get("logits_last")?.to_f32());
    println!("  routing: {route_mismatch} expert choices differ (of {})", keep.len() * k * cfg.num_runs());

    // top-1 agreement at every kept position
    let top_idx = dump.get("logits_topk_idx")?.to_i64();
    let ntop = dump.get("logits_topk_idx")?.shape[1];
    let agree = logits.iter().enumerate().filter(|(i, l)| argmax(l) as i64 == top_idx[i * ntop]).count();
    println!("  top-1 agreement at kept positions: {agree}/{}", logits.len());

    if dump.contains("greedy") {
        let want: Vec<u32> = dump.get("greedy")?.to_i64().into_iter().map(|x| x as u32).collect();
        let n = greedy_max.unwrap_or(want.len()).min(want.len());
        let t0 = Instant::now();
        let mut got = Vec::new();
        let mut next = argmax(last) as u32;
        for i in 0..n {
            got.push(next);
            if i + 1 < n {
                next = argmax(&m.forward(&mut st, &[next], &[0], None)[0]) as u32;
            }
        }
        let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
        println!(
            "greedy: {same}/{n} tokens match ({:.2}s/token)\n  ours   {:?}\n  theirs {:?}",
            t0.elapsed().as_secs_f32() / n.max(1) as f32,
            got,
            &want[..n]
        );
    }
    let _ = d;
    println!("worst relative error {worst:.2e}");
    Ok(())
}

fn compare(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len(), "length mismatch");
    let mut num = 0f64;
    let mut den = 0f64;
    let mut maxabs = 0f32;
    for (x, y) in a.iter().zip(b) {
        let dlt = (x - y) as f64;
        num += dlt * dlt;
        den += (*y as f64) * (*y as f64);
        maxabs = maxabs.max((x - y).abs());
    }
    (((num / den.max(1e-30)).sqrt()) as f32, maxabs)
}

fn argmax(x: &[f32]) -> usize {
    x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}
